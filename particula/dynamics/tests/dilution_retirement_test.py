"""Resolved dilution must leave reusable slots at the float64 endpoint."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula import FieldSpec
from particula.dynamics import Dilution, DilutionStrategy
from particula.dynamics.tests.native_dilution_test import (
    snapshots,
    tracer_state,
)
from particula.dynamics.tests.native_nucleation_test import fixture, runnable
from particula.dynamics.tests.native_runnable_test import state
from particula.execution.cpu_simulation import CPUSimulation
from particula.particles import get_slot_diagnostics
from particula.util.constants import AVOGADRO_NUMBER


@pytest.fixture(params=["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def device(request):
    """Exercise Warp CPU and available CUDA separately."""
    wp = pytest.importorskip("warp")
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param


def _endpoint(kind):
    aerosol = state(1.0, kind)
    # Multiplication by exp(-1) rounds one unit to zero and three to one.
    unit = np.finfo(float).smallest_subnormal
    aerosol.particles.population[:] = [[unit, 3 * unit]]
    if kind == "particle_resolved":
        # Pre-existing inconsistent storage must not be silently repaired.
        p = aerosol.particles
        p.population = np.array([[unit, 3 * unit, 0]])
        p.masses = p.masses[:, [0, 1, 0]].copy()
        p.charge = np.array([[1.0, -2.0, 7.0]])
    return aerosol


def _check_endpoint(particles, kind):
    expected = _endpoint(kind).particles
    expected.population[0, :2] = [0, np.finfo(float).smallest_subnormal]
    if kind == "particle_resolved":
        expected.masses[0, 0] = 0
        expected.charge[0, 0] = 0
    assert_array_equal(particles.population, expected.population)
    assert_array_equal(particles.masses, expected.masses)
    assert_array_equal(particles.charge, expected.charge)


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize(
    "kind", ["particle_resolved", "discrete", "continuous_pdf"]
)
def test_native_endpoint(kind, direct):
    """Preserve even the smallest survivor and all fixed-grid properties."""
    aerosol = _endpoint(kind)
    strategy = DilutionStrategy(1.0)
    step = strategy.step if direct else Dilution(strategy).execute
    step(aerosol, 1.0)
    _check_endpoint(aerosol.particles, kind)


@pytest.mark.parametrize("direct", [True, False])
def test_native_retirement_respects_protected_arrays(direct):
    """Only actual retirement requires a mass write, before any publication."""
    aerosol = state()
    aerosol.particles.masses.flags.writeable = False
    strategy = DilutionStrategy(1.0)
    step = strategy.step if direct else Dilution(strategy).execute
    step(aerosol, 1.0)
    before = snapshots(aerosol)
    with pytest.raises(ValueError, match="masses must be writable"):
        step(aerosol, 1000.0)
    for array, values in before:
        assert_array_equal(array, values)


@pytest.mark.warp
@pytest.mark.parametrize("kind", ["particle_resolved", "discrete"])
def test_direct_warp_endpoint(device, kind):
    """The direct kernel uses the stored count, independent of the grid."""
    from particula.gpu import (
        from_warp_particle_data,
        to_warp_gas_data,
        to_warp_particle_data,
    )
    from particula.gpu.kernels import dilution_step_gpu

    initial = _endpoint(kind)
    particles = to_warp_particle_data(initial.particles, device=device)
    gas = to_warp_gas_data(initial.gas, device=device)
    dilution_step_gpu(particles, gas, 1.0, 1.0)
    _check_endpoint(from_warp_particle_data(particles), kind)


@pytest.mark.warp
def test_warp_retirement_rejects_charge_alias(device):
    """A charge write cannot overwrite a shared material density."""
    from particula.gpu import to_warp_gas_data, to_warp_particle_data
    from particula.gpu.kernels import dilution_step_gpu

    initial = state()
    particles = to_warp_particle_data(initial.particles, device=device)
    gas = to_warp_gas_data(initial.gas, device=device)
    particles.charge = particles.density.reshape((1, 2))
    with pytest.raises(ValueError, match="overlap"):
        dilution_step_gpu(particles, gas, 1000.0, 1.0)
    assert_array_equal(particles.density.numpy(), initial.particles.density)
    assert_array_equal(
        particles.population.numpy(), initial.particles.population
    )


@pytest.mark.parametrize("direct", [True, False])
def test_retirement_write_failure_restores_budget(direct, monkeypatch):
    """Roll back the whole step even after writing the individual charge."""
    aerosol = tracer_state()
    before = snapshots(aerosol)
    copyto = np.copyto

    def fail_charge(target, values):
        copyto(target, values)
        if target is aerosol.particles.charge:
            raise RuntimeError("charge write failed")

    monkeypatch.setattr(np, "copyto", fail_charge)
    strategy = DilutionStrategy(1000.0)
    step = strategy.step if direct else Dilution(strategy).execute
    with pytest.raises(RuntimeError, match="charge write failed"):
        step(aerosol, 1.0)
    for array, values in before:
        assert_array_equal(array, values)


def test_cpu_checkpoint_after_complete_loss():
    """Resume zero demand, then supply precursor to the detached CPU state."""
    initial, config = fixture(volume=1.0, capacity=1)
    initial.particles.charge[:] = 2
    gas = initial.gas.concentration.copy()
    initial.gas.concentration[:] = 0
    source = runnable(initial, config, prescribed_saturation=True)
    cycle = source | Dilution(DilutionStrategy(100.0))
    owner = CPUSimulation(initial, cycle, time_step=1.0)
    for _ in range(8):
        owner.step(8.0)
    resumed = CPUSimulation.resume(owner.checkpoint(), cycle)
    resumed.step(9.0)
    result = resumed.snapshot()
    assert_array_equal(get_slot_diagnostics(result.particles)[2], [1])
    result.gas.concentration[:] = gas
    source.execute(result, 1.0)
    assert_array_equal(get_slot_diagnostics(result.particles)[1], [1])


@pytest.mark.warp
@pytest.mark.parametrize("refill", [False, True])
def test_prepared_retirement_restart(device, refill, tmp_path):
    """A full box empties at step eight and admits zero or two new events."""
    from particula.execution.checkpoint_io import (
        load_checkpoint,
        save_checkpoint,
    )
    from particula.execution.tests.prepared_test import nucleation_case

    initial, source = nucleation_case()
    particles = initial.particles
    particles.masses[:] = particles.masses[:, :1]
    particles.population[:] = 1
    particles.charge[:] = 2
    initial.fields.add(
        FieldSpec(
            "lab.tag",
            ("box", "particle"),
            "fg",
            initial_value=3,
            particle_policy="additive",
        ),
        np.array([[1.0, 2.0, 3.0, 4.0]]),
    )
    gas = initial.gas.concentration.copy()
    initial.gas.concentration[:] = 0
    cycle = source | Dilution(DilutionStrategy(100.0))
    path = tmp_path / "retired.restart"
    with cycle.prepare(initial, device=device, time_step=1.0) as sim:
        for _ in range(8):
            sim.step()
            sim.synchronize()
        empty = sim.snapshot()
        save_checkpoint(sim.checkpoint(), path)
        sim.step()
        sim.synchronize()
    assert_array_equal(empty.particles.population, 0)
    assert_array_equal(empty.particles.masses, 0)
    assert_array_equal(empty.particles.charge, 0)
    assert_array_equal(empty.fields["lab.tag"], 0)
    assert_array_equal(
        empty.fields.inventory_changes("lab.tag")["removal"], [10]
    )

    with cycle.resume(load_checkpoint(path), device=device) as resumed:
        if refill:
            resumed.update_gas(gas)
        resumed.step()
        result = resumed.snapshot()
    born = 2 if refill else 0
    p = result.particles
    assert_allclose(p.population[:, :born], np.exp(-100), rtol=1e-14, atol=0)
    assert_array_equal(p.population[:, born:], 0)
    assert_array_equal(p.charge, 0)
    assert_allclose(
        p.masses[:, :born, :2], 0.2 / AVOGADRO_NUMBER, rtol=1e-14, atol=0
    )
    assert_array_equal(p.masses[:, :, 2], 0)
    assert_array_equal(p.masses[:, born:], 0)
    assert_array_equal(result.fields["lab.tag"][:, :born], 3)
    assert_array_equal(result.fields["lab.tag"][:, born:], 0)
    ledger = result.fields.inventory_changes("lab.tag")
    assert_array_equal(ledger["source"], [3 * born])
    assert_array_equal(ledger["removal"], [10 + 3 * born])
