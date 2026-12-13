"""Run statistical source, gas and restart checks on resident Warp endpoints."""

import numpy as np
import pytest

from particula.dynamics.nucleation.nucleation_strategies import (
    ActivationNucleationStrategy,
    KineticNucleationStrategy,
)
from particula.dynamics.nucleation.tests.statistical_source_test import (
    _assert_one_member_added,
    _diluted_point_source,
    _scarce_case,
)

wp = pytest.importorskip("warp")
pytestmark = pytest.mark.warp
from particula.gpu.statistical_source import WarpStatisticalSource  # noqa: E402


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    """Select real CUDA when available and also exercise Warp CPU."""
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    return request.param


@pytest.mark.parametrize(
    "law", [ActivationNucleationStrategy, KineticNucleationStrategy]
)
def test_resident_fractional_birth_then_emission_and_restart(device, law):
    """Check actual mapped gas debit and restart after two kinds of source."""
    process, aerosol, _ = _scarce_case(law)
    reference, control, _ = _scarce_case(law)
    reference.execute(control, 1)
    carrier = WarpStatisticalSource(aerosol.particles, device=device)
    ledger = carrier.nucleate(process, aerosol.gas, aerosol.environment, 1)
    result = carrier.to_cpu()
    np.testing.assert_allclose(ledger.number, [0.375], rtol=2e-15)
    np.testing.assert_allclose(
        aerosol.gas.concentration,
        control.gas.concentration,
        rtol=2e-14,
        atol=1e-42,
    )
    np.testing.assert_allclose(
        result.species_mass_inventory,
        control.particles.species_mass_inventory,
        rtol=2e-15,
        atol=0,
    )
    np.testing.assert_array_equal(result.boxes[0].role, [2])
    np.testing.assert_allclose(result.charge_inventory, [-0.75])
    carrier.emit(0.25, [2e-19, 3e-20, 1e-19], charge=-1)
    saved = carrier.checkpoint_state()
    resumed = WarpStatisticalSource.from_checkpoint_state(saved, device=device)
    for owner in (carrier, resumed):
        owner.emit(0.5, [2e-19, 3e-20, 1e-19], charge=-1)
    left, right = carrier.checkpoint_state(), resumed.checkpoint_state()
    for key in left:
        np.testing.assert_array_equal(left[key], right[key])
    np.testing.assert_allclose(
        resumed.to_cpu().water_mass_inventory, [0.75e-19], rtol=2e-15, atol=0
    )


def test_split_source_fills_matching_then_vacant_slots(device):
    """Every warp must advance the same remaining demand after each deposit."""
    _, aerosol, _ = _scarce_case(capacity=4, buffer=0)
    owner = WarpStatisticalSource(aerosol.particles, device=device)
    mass = [1e-19, 0, 0]
    owner.emit(2, mass, charge=1, maximum_slot_weight=1)
    np.testing.assert_array_equal(
        owner.checkpoint_state()["count"][0, :2], [1, 1]
    )
    owner.emit(0.5, mass, charge=1, maximum_slot_weight=1)
    owner.emit(1.5, mass, charge=1, maximum_slot_weight=1)
    np.testing.assert_array_equal(
        owner.checkpoint_state()["count"][0, :4], [1] * 4
    )
    np.testing.assert_array_equal(owner.to_cpu().charge_inventory, [4])


def test_source_overflow_preserves_resident_state_and_gas(device):
    """A capped parcel cannot publish vapor removal without admitting its point."""
    proc, aerosol, _ = _scarce_case(capacity=1, buffer=0)
    owner = WarpStatisticalSource(aerosol.particles, device=device)
    owner.emit(1, [1e-19, 0, 0], charge=1)
    previous = owner.checkpoint_state()
    gas = aerosol.gas.concentration.copy()
    with pytest.raises(OverflowError, match="capacity"):
        owner.nucleate(proc, aerosol.gas, aerosol.environment, 1)
    for key, value in owner.checkpoint_state().items():
        np.testing.assert_array_equal(value, previous[key])
    np.testing.assert_array_equal(aerosol.gas.concentration, gas)
    corrupt = dict(previous, count=previous["count"].copy())
    corrupt["count"][0, 0] = 0
    with pytest.raises(ValueError, match="slots"):
        owner.validate_checkpoint_state(corrupt)


def test_unrepresentable_point_never_commits(device):
    """Reject overflowing shape moments before publishing an emission on-device."""
    _, aerosol, _ = _scarce_case()
    owner = WarpStatisticalSource(aerosol.particles, device=device)
    previous = owner.checkpoint_state()
    with pytest.raises(ValueError, match="mass-diameter"):
        owner.emit(1e-100, [1e280, 0, 0])
    for key, value in owner.checkpoint_state().items():
        np.testing.assert_array_equal(value, previous[key])


@pytest.mark.parametrize("native_first", [True, False])
def test_source_handoff_refills_only_slot(device, native_first):
    """Native and Warp must exactly match the same point mass and its gas debit."""
    from particula.util.constants import AVOGADRO_NUMBER

    process, aerosol, _ = _scarce_case(capacity=1, buffer=0)
    aerosol.gas.molar_mass[:] = 0.1
    event_mass = np.array([2.0, 1.0]) / AVOGADRO_NUMBER * 0.1
    stock = np.array([[100.0, 0.75]]) * event_mass
    for native in (native_first, not native_first):
        aerosol.gas.concentration[:] = stock
        if native:
            process.execute(aerosol, 1)
        else:
            owner = WarpStatisticalSource(aerosol.particles, device=device)
            owner.nucleate(process, aerosol.gas, aerosol.environment, 1)
            aerosol.particles = owner.to_cpu()
        assert aerosol.gas.concentration[0, 1] == 0.0
    assert aerosol.particles.population[0, 0] == 0.75
    packet = aerosol.particles.boxes[0].packet
    np.testing.assert_array_equal(
        packet["node_mass"][0, 1, :2], event_mass[::-1]
    )


def test_direct_statistical_source_rejects_custom_law_atomically(device):
    """Custom CPU rates require an explicit translation before device use."""

    class NoFormation(ActivationNucleationStrategy):
        """An activation experiment that suppresses all formation."""

        def potential_rate(self, **_forcing):
            """Return zero formation even with a positive precursor."""
            return 0.0

    process, aerosol, _ = _scarce_case(NoFormation)
    gas_before = aerosol.gas.concentration.copy()
    process.execute(aerosol, 1)
    np.testing.assert_array_equal(aerosol.particles.population, 0.0)
    np.testing.assert_array_equal(aerosol.gas.concentration, gas_before)
    owner = WarpStatisticalSource(aerosol.particles, device=device)
    saved = owner.checkpoint_state()
    with pytest.raises(ValueError, match="built-in activation or kinetic"):
        owner.nucleate(process, aerosol.gas, aerosol.environment, 1)
    np.testing.assert_array_equal(aerosol.gas.concentration, gas_before)
    for field, actual in owner.checkpoint_state().items():
        np.testing.assert_array_equal(actual, saved[field])


def test_source_checkpoint_does_not_alias_live_or_restored_state(device):
    """Changing exported slot arrays must leave both owners independent."""
    _, aerosol, _ = _scarce_case()
    original = WarpStatisticalSource(aerosol.particles, device=device)
    original.emit(0.5, [2e-19, 3e-20, 1e-19], charge=-1)
    checkpoint = original.checkpoint_state()
    resumed = WarpStatisticalSource.from_checkpoint_state(
        checkpoint, device=device
    )
    expected = {
        name: checkpoint[name].copy() for name in ("count", "mass", "charge")
    }
    for name in expected:
        checkpoint[name].fill(0)
    for owner in (original, resumed):
        observed = owner.checkpoint_state()
        for name, values in expected.items():
            np.testing.assert_array_equal(observed[name], values)


def test_download_preserves_exact_refill_after_expected_dilution(device):
    """A native handoff retains the member admitted to a diluted device point."""
    before, member_mass = _diluted_point_source()
    owner = WarpStatisticalSource(before, device=device)
    ledger = owner.emit(1, member_mass, charge=1)
    from particula.gpu.statistical_particles import (
        from_warp_statistical_particles,
        to_warp_statistical_particles,
    )

    resident = to_warp_statistical_particles(owner.to_cpu(), device=device)
    assert (
        resident.reduce_inventory()["number"][0] - before.population[0, 0] == 1
    )
    _assert_one_member_added(
        before, from_warp_statistical_particles(resident), ledger
    )


def test_device_source_never_publishes_subnormal_slot(device):
    """A subnormal source row fails before a device checkpoint can contain it."""
    _, aerosol, _ = _scarce_case(capacity=1, buffer=0)
    owner = WarpStatisticalSource(aerosol.particles, device=device)
    saved = owner.checkpoint_state()
    with pytest.raises(OverflowError, match="capacity"):
        owner.emit(np.finfo(float).tiny / 2, [1.0, 0.0, 0.0])
    for name, value in saved.items():
        np.testing.assert_array_equal(owner.checkpoint_state()[name], value)
    owner.emit(np.finfo(float).tiny, [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(
        owner.to_cpu().population, [[np.finfo(float).tiny]]
    )
