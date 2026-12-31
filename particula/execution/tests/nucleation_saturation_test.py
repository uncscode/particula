"""Saturation gates must see the gas present at the source operation."""

from dataclasses import replace

import numpy as np
import pytest

from particula.dynamics import (
    CondensationIsothermal,
    Dilution,
    DilutionStrategy,
    MassCondensation,
)
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.dynamics.nucleation.nucleation_strategies import ClosedInterval
from particula.dynamics.tests.native_nucleation_test import fixture, runnable
from particula.execution.cpu_simulation import CPUSimulation
from particula.gas import ConstantVaporPressureStrategy
from particula.particles import (
    ActivityIdealMolar,
    StatisticalParticleData,
    SurfaceStrategyVolume,
)
from particula.util.constants import AVOGADRO_NUMBER, GAS_CONSTANT


def _case(statistical, *, transfer=False, prescribed=False, gated=True):
    """Set S(A)=2 with 64 A and 128 B molecules/m³ in permuted gas order."""
    state, config = fixture(capacity=16)
    gas, particles = state.gas, state.particles
    gas.concentration[0, 1:3] = (
        gas.molar_mass[1:3] * [128, 64] / AVOGADRO_NUMBER
    )
    particles.masses[0, 0] = [0, 4e-18, 0]
    particles.density[:] = 1000
    if transfer:
        particles.population[0, 0] = 5e10 * particles.volume[0]
    state.environment.saturation_ratio[0, 2] = 2
    if statistical:
        state.particles = StatisticalParticleData.from_resolved(
            particles,
            species=("A", "B"),
            water_index=2,
            capacity=16,
            buffer_capacity=8,
        )
    source = runnable(state, config, prescribed_saturation=prescribed)
    strategy = source.source_config.strategy
    source.source_config = replace(
        source.source_config,
        strategy=replace(
            strategy,
            coefficient=0.25,
            validity_domain=replace(
                strategy.validity_domain,
                saturation=ClosedInterval(1.8, 3.0) if gated else None,
            ),
        ),
    )
    source.commit_config = replace(
        source.commit_config, maximum_slot_weight=1.0, source_charge=0.0
    )
    vapor = 32 * GAS_CONSTANT * 298.15 / AVOGADRO_NUMBER
    growth = MassCondensation(
        CondensationIsothermal(
            molar_mass=gas.molar_mass.copy(),
            activity_strategy=ActivityIdealMolar(np.array([0.2, 0.1, 0.018])),
            surface_strategy=SurfaceStrategyVolume(density=particles.density),
            vapor_pressure_strategy=[
                ConstantVaporPressureStrategy(p) for p in (1, 1, vapor, 1)
            ],
            species_map=CondensationSpeciesMap(
                tuple(gas.name), ((2, 0),) if transfer else ()
            ),
        )
    )
    return state, source, growth


@pytest.fixture(
    params=[
        "sequence",
        "native",
        pytest.param("cpu", marks=pytest.mark.warp),
        pytest.param("cuda:0", marks=(pytest.mark.warp, pytest.mark.cuda)),
    ]
)
def backend(request):
    """Exercise plain cycles, CPU ownership and both prepared devices."""
    if request.param in ("cpu", "cuda:0"):
        wp = pytest.importorskip("warp")
        if request.param != "cpu" and not wp.is_cuda_available():
            pytest.skip("CUDA unavailable")
    return request.param


def _run(backend, state, sequence, steps=1):
    if backend == "sequence":
        return sequence.execute(state, steps, sub_steps=steps)
    if backend == "native":
        owner = CPUSimulation(state, sequence, time_step=1)
        for _ in range(steps):
            owner.step(steps)
        return owner.snapshot()
    with sequence.prepare(state, device=backend, time_step=1) as owner:
        owner.run(steps)
        return owner.snapshot()


def _molecules(state):
    gas = state.gas
    return gas.concentration[0, 1:3] * AVOGADRO_NUMBER / gas.molar_mass[1:3]


@pytest.mark.parametrize("statistical", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_condensation_gate(backend, statistical, reverse):
    """Only a source preceding uptake can consume B, including next cycle."""
    state, source, growth = _case(statistical, transfer=True)
    sequence = source | growth if reverse else growth | source
    result = _run(backend, state, sequence, steps=2)
    b, a = _molecules(result)
    assert a / 32 < 1.8
    np.testing.assert_allclose(b, 96 if reverse else 128, rtol=1e-12, atol=0)
    np.testing.assert_allclose(
        result.environment.saturation_ratio[0, 2], a / 32, rtol=1e-12, atol=0
    )


@pytest.mark.parametrize("statistical", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_dilution_gate(backend, statistical, reverse):
    """Dilution by four closes the gate for all subsequent source calls."""
    state, source, provider = _case(statistical)
    dilution = Dilution(DilutionStrategy(np.log(4)))
    sequence = source | dilution if reverse else dilution | source
    with pytest.raises(ValueError, match="thermodynamic refresh provider"):
        _run(backend, state, sequence)
    np.testing.assert_allclose(_molecules(state), [128, 64], rtol=1e-12, atol=0)
    result = _run(backend, state, provider | sequence, steps=2)
    np.testing.assert_allclose(
        result.particles.population.sum(),
        (6 if reverse else 2) / 16,
        rtol=1e-12,
        atol=0,
    )
    expected = np.array([96, 48] if reverse else [128, 64]) / 16
    np.testing.assert_allclose(_molecules(result), expected, rtol=1e-12, atol=0)
    np.testing.assert_allclose(
        result.environment.saturation_ratio[0, 2],
        expected[1] / 32,
        rtol=1e-12,
        atol=0,
    )


@pytest.mark.parametrize("statistical", [False, True])
@pytest.mark.parametrize("prescribed", [False, True])
def test_prescribed_or_ungated(backend, statistical, prescribed):
    """Explicit forcing and ungated sources still produce four births/m³."""
    state, source, _ = _case(
        statistical, prescribed=prescribed, gated=prescribed
    )
    result = _run(
        backend, state, Dilution(DilutionStrategy(np.log(4))) | source
    )
    np.testing.assert_allclose(_molecules(result), [24, 12], rtol=1e-12, atol=0)
    assert result.environment.saturation_ratio[0, 2] == 2
    # Two initial members attenuate to 0.5. Four births/m³ add one member.
    np.testing.assert_allclose(
        result.particles.population.sum(), 1.5, rtol=1e-12, atol=0
    )


@pytest.mark.parametrize("statistical", [False, True])
def test_derived_gate_ignores_old_upper_bound(backend, statistical):
    """The stored value is outside the domain but the current ratio is two."""
    state, source, provider = _case(statistical)
    state.environment.saturation_ratio[0, 2] = 9
    result = _run(backend, state, source | provider, steps=2)
    # The first pulse removes 16 A/m³. Its own debit closes the next gate.
    np.testing.assert_allclose(_molecules(result), [96, 48], rtol=1e-12, atol=0)
    np.testing.assert_allclose(
        result.environment.saturation_ratio[0, 2], 1.5, rtol=1e-12, atol=0
    )


@pytest.mark.parametrize("statistical", [False, True])
def test_standalone_and_repeating_source(backend, statistical):
    """A managed source cannot assume a fixed ratio after its own gas debit."""
    state, source, _ = _case(statistical)
    if backend != "sequence":
        with pytest.raises(ValueError, match="thermodynamic refresh provider"):
            _run(backend, state, source)
        return
    state.environment.saturation_ratio[0, 2] = 0.5
    source.execute(state, 1)
    np.testing.assert_allclose(_molecules(state), [128, 64], rtol=1e-12, atol=0)


@pytest.mark.parametrize("statistical", [False, True])
def test_native_rejected_gate_preserves_cycle(statistical):
    """A current value above the upper bound must still reject atomically."""
    state, source, provider = _case(statistical)
    state.gas.concentration[:, 2] *= 2
    owner = CPUSimulation(state, source | provider, time_step=1)
    with pytest.raises(ValueError, match="saturation outside validity domain"):
        owner.step(1)
    assert owner.time == 0
    np.testing.assert_array_equal(
        owner.snapshot().gas.concentration, state.gas.concentration
    )


def test_statistical_forcing_follows_provider():
    """Between cycles a gas update refreshes S and a conflicting update fails."""
    state, source, provider = _case(True)
    owner = CPUSimulation(state, source | provider, time_step=1)
    owner.update_statistical_forcing(concentration=state.gas.concentration / 4)
    with pytest.raises(ValueError, match="owns derived"):
        owner.update_statistical_forcing(saturation_ratio=2)
    np.testing.assert_allclose(
        owner.snapshot().environment.saturation_ratio[0, 2],
        0.5,
        rtol=1e-12,
        atol=0,
    )
    owner.step(1)
    np.testing.assert_allclose(
        _molecules(owner.snapshot()), [32, 16], rtol=1e-12, atol=0
    )


def test_multibox_native_refresh():
    """Use each box's current gas and temperature and retain unrelated lanes."""
    from particula.dynamics.tests.multibox_runnable_test import batch

    single, source, provider = _case(False)
    state = batch(single)
    source.commit_config = replace(
        source.commit_config,
        requested_scale=np.ones(2),
        minimum_scale=np.ones(2),
        minimum_volume=np.full(2, 0.001),
    )
    stored = state.environment.saturation_ratio
    (provider | source).execute(state, 1)
    assert stored is state.environment.saturation_ratio
    np.testing.assert_array_equal(stored[:, [0, 1, 3]], 1)
    np.testing.assert_allclose(
        stored[:, 2], [1.5, 310 / 298.15], rtol=1e-12, atol=0
    )
    np.testing.assert_array_equal(
        state.particles.population.sum(axis=1), [6, 2]
    )


def test_native_checkpoint_binds_gate_policy():
    """A prescribed gate and a derived one cannot resume one another."""
    state, source, provider = _case(False, prescribed=True)
    sequence = provider | source
    owner = CPUSimulation(state, sequence, time_step=1)
    owner.step(1)
    saved = owner.checkpoint()
    assert owner.snapshot().environment.saturation_ratio[0, 2] == 2
    source.prescribed_saturation = False
    with pytest.raises(ValueError, match="differs from checkpoint"):
        CPUSimulation.resume(saved, sequence)


@pytest.mark.parametrize("statistical", [False, True])
@pytest.mark.warp
def test_conflicting_prepared_forcing(statistical):
    """Prepared condensation derives every ratio and cannot honor a fixed one."""
    pytest.importorskip("warp")
    state, source, provider = _case(statistical, prescribed=True)
    with pytest.raises(ValueError, match="prescribed and derived"):
        (provider | source).prepare(state, device="cpu", time_step=1)


@pytest.mark.parametrize("statistical", [False, True])
def test_native_ratio_storage_is_protected(statistical):
    """Reject an aliased ratio destination before overwriting gas."""
    state, source, provider = _case(statistical)
    state.environment.saturation_ratio = state.gas.concentration
    before = state.gas.concentration.copy()
    with pytest.raises(ValueError, match="alias"):
        (source | provider).execute(state, 1)
    np.testing.assert_array_equal(state.gas.concentration, before)


@pytest.mark.warp
@pytest.mark.parametrize("statistical", [False, True])
def test_prepared_restart_after_debit(statistical):
    """The second cycle must see the first pulse's depletion after restart."""
    pytest.importorskip("warp")
    state, source, provider = _case(statistical)
    sequence = source | provider
    with sequence.prepare(state, device="cpu", time_step=1) as owner:
        owner.step()
        saved = owner.checkpoint()
    with sequence.resume(saved) as resumed:
        resumed.step()
        result = resumed.snapshot()
    np.testing.assert_allclose(_molecules(result), [96, 48], rtol=1e-12, atol=0)
