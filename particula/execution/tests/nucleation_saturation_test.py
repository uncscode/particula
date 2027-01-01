"""Saturation gates must see the gas present at the source operation."""

from contextvars import copy_context
from dataclasses import replace
from fractions import Fraction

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
from particula.execution.cpu_restart import (
    load_cpu_checkpoint,
    save_cpu_checkpoint,
)
from particula.execution.cpu_simulation import CPUSimulation
from particula.execution.statistical_coupling import StatisticalCoupling
from particula.extension_fields import FieldSpec
from particula.gas import ConstantVaporPressureStrategy, WaterBuckStrategy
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


def _set_precursor_domain(source, lower, upper):
    config = source.source_config
    domain = replace(
        config.strategy.validity_domain,
        precursor_number_concentration=ClosedInterval(lower, upper),
    )
    source.source_config = replace(
        config, strategy=replace(config.strategy, validity_domain=domain)
    )


def _assert_statistical_restart(owner, saved):
    actual = owner.checkpoint()
    assert actual.time == saved.time
    assert actual.completed_steps == saved.completed_steps
    assert actual.rng == saved.rng
    for (name, data), (key, expected) in zip(
        actual.state[1], saved.state[1], strict=True
    ):
        assert name == key
        np.testing.assert_array_equal(data, expected)
    np.testing.assert_array_equal(
        actual.state[2].concentration, saved.state[2].concentration
    )
    np.testing.assert_array_equal(
        actual.state[3].saturation_ratio, saved.state[3].saturation_ratio
    )


@pytest.mark.parametrize("lower", [3.9e16, 4.5e16])
@pytest.mark.parametrize("direct", [False, True])
def test_statistical_restart_subclass(lower, direct):
    """Subclasses can inspect the real coupling before forwarding it."""
    state, source, _ = _case(True, gated=False)
    _set_precursor_domain(source, lower, 3e17)
    state.gas.concentration[0, 1:3] = (
        state.gas.molar_mass[1:3] * [9e17, 1.12e17] / AVOGADRO_NUMBER
    )
    source.commit_config = replace(
        source.commit_config, maximum_slot_weight=1e20
    )
    sequence = Dilution(DilutionStrategy(np.log(2))) | source
    owner = CPUSimulation(state, sequence, time_step=1)
    owner.step(1)
    saved = owner.checkpoint()

    nested = False

    class Meta(type):
        def __call__(cls, *args, **kwargs):
            obj = super().__call__(*args, **kwargs)
            obj.ready = True
            return obj

    class Derived(CPUSimulation, metaclass=Meta):
        if direct:

            def __new__(cls, *args, **kwargs):
                return object.__new__(cls)

        def __init__(self, aerosol, process, *, statistical_coupling, **kwargs):
            nonlocal nested
            assert statistical_coupling.ions is None
            assert type(statistical_coupling) is StatisticalCoupling
            if lower == 4.5e16 and not nested:
                # Even a fresh owner of the same class gets initial checks.
                nested = True
                with pytest.raises(
                    ValueError, match="precursor_number_concentration"
                ):
                    Derived(
                        aerosol,
                        process,
                        statistical_coupling=statistical_coupling,
                        **kwargs,
                    )
            super().__init__(
                aerosol,
                process,
                statistical_coupling=statistical_coupling,
                **kwargs,
            )

    restored = Derived.resume(saved, sequence)
    assert type(restored) is Derived
    assert restored.ready
    assert nested == (lower == 4.5e16)
    _assert_statistical_restart(restored, saved)


@pytest.mark.parametrize("lower", [22, 26])
def test_statistical_restart_inherited_initializer(lower):
    """A cooperative mixin builds a fresh owner at the saved 24 A/m³."""
    state, source, _ = _case(True, gated=False)
    _set_precursor_domain(source, lower, 100)
    sequence = Dilution(DilutionStrategy(np.log(2))) | source
    owner = CPUSimulation(state, sequence, time_step=1)
    owner.step(1)
    saved = owner.checkpoint()
    nested = False

    class Mixin:
        def __init__(self, *args, **kwargs):
            nonlocal nested
            if not nested:
                nested = True
                if lower > 24:
                    with pytest.raises(
                        ValueError, match="precursor_number_concentration"
                    ):
                        type(self)(*args, **kwargs)
                else:
                    assert type(self)(*args, **kwargs).completed_steps == 0
            super().__init__(*args, **kwargs)

    original = Mixin.__init__

    class Derived(Mixin, CPUSimulation):
        pass

    class Child(Derived):
        pass

    _assert_statistical_restart(Child.resume(saved, sequence), saved)
    assert nested
    assert Mixin.__init__ is original
    assert Child.__init__ is Derived.__init__


def test_statistical_restart_missing_base_initializer():
    """Returning without base initialization must not leave a restart claim."""
    state, source, _ = _case(True, gated=False)
    _set_precursor_domain(source, 26, 100)
    sequence = Dilution(DilutionStrategy(np.log(2))) | source
    owner = CPUSimulation(state, sequence, time_step=1)
    owner.step(1)
    captured = []

    class SkipSuper(CPUSimulation):
        def __init__(self, *args, **kwargs):
            captured.append((self, args, kwargs))

    with pytest.raises(ValueError, match=r"requires CPUSimulation\.__init__"):
        SkipSuper.resume(owner.checkpoint(), sequence)
    instance, args, kwargs = captured[0]
    assert "_restart_inputs" not in vars(instance)
    with pytest.raises(ValueError, match="precursor_number_concentration"):
        CPUSimulation.__init__(instance, *args, **kwargs)


def test_statistical_restart_copied_context():
    """An unrelated state or copied context cannot claim the restart."""
    state, source, _ = _case(True, gated=False)
    _set_precursor_domain(source, 26, 100)
    sequence = Dilution(DilutionStrategy(np.log(2))) | source
    owner = CPUSimulation(state, sequence, time_step=1)
    owner.step(1)
    saved = owner.checkpoint()

    class Meta(type):
        def __call__(cls, *args, **kwargs):
            construct = super().__call__
            fresh = construct(state, sequence, **kwargs)
            assert fresh.completed_steps == 0
            with pytest.raises(
                ValueError, match="precursor_number_concentration"
            ):
                copy_context().run(construct, *args, **kwargs)
            return construct(*args, **kwargs)

    class Derived(CPUSimulation, metaclass=Meta):
        def __new__(cls, *args, **kwargs):
            return super().__new__(cls)

    _assert_statistical_restart(Derived.resume(saved, sequence), saved)


def test_statistical_restart_duplicate_constructor():
    """An ambiguous factory cannot retain a usable owner on failure."""
    state, source, _ = _case(True, gated=False)
    _set_precursor_domain(source, 26, 100)
    sequence = Dilution(DilutionStrategy(np.log(2))) | source
    owner = CPUSimulation(state, sequence, time_step=1)
    owner.step(1)
    saved = owner.checkpoint()
    discarded = []

    class Meta(type):
        def __call__(cls, *args, **kwargs):
            construct = super().__call__
            discarded.append(construct(*args, **kwargs))
            return construct(*args, **kwargs)

    class Derived(CPUSimulation, metaclass=Meta):
        pass

    with pytest.raises(ValueError, match="precursor_number_concentration"):
        Derived.resume(saved, sequence)
    assert len(discarded) == 1
    assert not hasattr(discarded[0], "_state")
    _assert_statistical_restart(CPUSimulation.resume(saved, sequence), saved)


@pytest.mark.parametrize("mode", ["unmapped", "other", "disabled", "skipped"])
def test_statistical_restart_requires_precursor_writer(mode):
    """A vapor-pressure provider alone cannot change the saved precursor."""
    state, source, provider = _case(True, gated=False)
    _set_precursor_domain(source, 50, 100)
    strategy = provider.condensation_strategy
    if mode == "other":
        strategy.species_map = CondensationSpeciesMap(
            tuple(state.gas.name), ((1, 1),)
        )
    elif mode != "unmapped":
        strategy.species_map = CondensationSpeciesMap(
            tuple(state.gas.name), ((2, 0),)
        )
        if mode == "disabled":
            strategy.update_gases = False
        else:
            strategy.skip_partitioning_indices = [2]
    sequence = provider | source
    owner = CPUSimulation(state, sequence, time_step=1)
    owner.step(1)
    np.testing.assert_allclose(
        _molecules(owner.snapshot())[1], 48, rtol=1e-12, atol=0
    )
    with pytest.raises(ValueError, match="precursor_number_concentration"):
        CPUSimulation.resume(owner.checkpoint(), sequence)


def _evaporation_case():
    """Configure mapped evaporation followed by a gated source of particles."""
    state, source, growth = _case(False, transfer=True)
    gas, particles = state.gas, state.particles
    gas.concentration[0, 1:3] = (
        gas.molar_mass[1:3] * [9e17, 5e16] / AVOGADRO_NUMBER
    )
    volume = particles.volume[0]
    particles.masses[0, 0] = [64 * 0.2 / AVOGADRO_NUMBER, 0, 0]
    particles.population[0, 0] = 1.5e17 * volume / 64
    state.particles = StatisticalParticleData.from_resolved(
        particles,
        species=("A", "B"),
        water_index=2,
        capacity=16,
        buffer_capacity=8,
    )
    growth.condensation_strategy.vapor_pressure_strategy[2] = (
        ConstantVaporPressureStrategy(
            1e17 * GAS_CONSTANT * 298.15 / AVOGADRO_NUMBER
        )
    )
    source.commit_config = replace(
        source.commit_config, maximum_slot_weight=1e20
    )
    source.source_config = replace(
        source.source_config,
        strategy=replace(source.source_config.strategy, coefficient=0.8),
    )
    _set_precursor_domain(source, 4.5e16, 3e17)
    return state, source, growth, volume


def test_statistical_restart_after_evaporation(tmp_path):
    """Each second evaporation restores A before the source consumes it."""
    state, source, growth, volume = _evaporation_case()
    sequence = growth | source
    owner = CPUSimulation(state, sequence, time_step=1)
    owner.step(1)
    saved = owner.checkpoint()
    boundary = owner.snapshot()
    np.testing.assert_allclose(
        _molecules(boundary), [5.8e17, 4e16], rtol=1e-12, atol=0
    )
    with pytest.raises(ValueError, match="precursor_number_concentration"):
        CPUSimulation(boundary, sequence, time_step=1, time=1)
    with pytest.raises(ValueError, match="precursor_number_concentration"):
        source.rate(boundary)
    with pytest.raises(ValueError, match="precursor_number_concentration"):
        CPUSimulation.resume(replace(saved, completed_steps=0), sequence)

    # Probe the next evaluation on a detached snapshot with the known S=2.
    growth.execute(boundary, 1)
    np.testing.assert_allclose(
        _molecules(boundary), [5.8e17, 2e17], rtol=1e-12, atol=0
    )
    boundary.environment.saturation_ratio[0, 2] = 2
    np.testing.assert_allclose(
        source.rate(boundary), [1.6e17], rtol=1e-12, atol=0
    )

    # Each pulse forms 0.8 * 2e17 particles/m³ and consumes two B and one A.
    owner.step(2)
    result = owner.snapshot()
    np.testing.assert_allclose(
        _molecules(result), [2.6e17, 4e16], rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(
        result.particles.population.sum(),
        2 * 1.6e17 * volume,
        rtol=1e-12,
        atol=0,
    )
    np.testing.assert_allclose(
        result.particles.species_mass_inventory[0],
        np.array([1.6e17 * 0.2, 6.4e17 * 0.1]) * volume / AVOGADRO_NUMBER,
        rtol=1e-12,
        atol=0,
    )
    path = tmp_path / "source.pcr"
    save_cpu_checkpoint(saved, path)
    for checkpoint in (saved, load_cpu_checkpoint(path)):
        resumed = CPUSimulation.resume(checkpoint, sequence)
        _assert_statistical_restart(resumed, saved)
        resumed.step(2)
        _assert_statistical_restart(resumed, owner.checkpoint())


def test_statistical_restart_rejects_invalid_source_atomically():
    """Dilution leaves 32 A/m³ at the first source and only 12 at the next."""
    state, source, _ = _case(True, gated=False)
    _set_precursor_domain(source, 26, 100)
    sequence = Dilution(DilutionStrategy(np.log(2))) | source
    owner = CPUSimulation(state, sequence, time_step=1)
    owner.step(1)
    saved = owner.checkpoint()
    np.testing.assert_allclose(
        _molecules(owner.snapshot()), [48, 24], rtol=1e-12, atol=0
    )
    resumed = CPUSimulation.resume(saved, sequence)
    with pytest.raises(ValueError, match="precursor_number_concentration"):
        resumed.update_statistical_forcing(
            concentration=state.gas.concentration / 4
        )
    _assert_statistical_restart(resumed, saved)
    for simulation in (owner, resumed):
        with pytest.raises(ValueError, match="precursor_number_concentration"):
            simulation.step(2)
        _assert_statistical_restart(simulation, saved)

    source.commit_config = replace(source.commit_config, source_charge=0.5)
    with pytest.raises(ValueError, match="charge"):
        CPUSimulation.resume(saved, sequence)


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


@pytest.mark.parametrize("statistical", [False, True])
def test_sequence_zero_duration_skips_stale_gate(statistical):
    """A zero-duration sequence neither evaluates nor publishes its gate."""
    state, source, provider = _case(statistical)
    stored = state.environment.saturation_ratio
    stored[:, 2] = 9
    before = state.gas.concentration.copy()
    with pytest.raises(ValueError, match="saturation outside validity domain"):
        source.rate(state)
    assert (source | provider).execute(state, 0) is state
    np.testing.assert_array_equal(state.gas.concentration, before)
    assert state.environment.saturation_ratio is stored
    assert stored[0, 2] == 9
    assert state.particles.population.sum() == 2
    if statistical:
        with pytest.raises(
            ValueError, match="saturation outside validity domain"
        ):
            source.execute(state, 0)
        source.commit_config = replace(source.commit_config, source_charge=0.5)
        with pytest.raises(ValueError, match="charge"):
            (source | provider).execute(state, 0)


@pytest.mark.parametrize("boxes", [0, 2])
def test_statistical_refresh_validates_temperature_shape(boxes):
    """Check every forcing row before using it to refresh the caller's gas."""
    state, source, provider = _case(True)
    state.environment.temperature = np.full(boxes, 298.15)
    stored = state.environment.saturation_ratio
    stored[:, 2] = 9
    before = stored.copy()
    with pytest.raises(ValueError, match="shape|box count"):
        (source | provider).execute(state, 1)
    np.testing.assert_array_equal(stored, before)


@pytest.mark.parametrize("statistical", [False, True])
@pytest.mark.parametrize("dilute_first", [False, True])
def test_sequence_rejected_gate_preserves_leaf(statistical, dilute_first):
    """Roll back only the rejected source, keeping any earlier dilution."""
    state, source, provider = _case(statistical)
    gas = state.gas.concentration
    stored = state.environment.saturation_ratio
    before = stored.copy()
    factor = 2 if dilute_first else 1
    gas[:, 2] *= 2 * factor
    sequence = source | provider
    if dilute_first:
        sequence = Dilution(DilutionStrategy(np.log(factor))) | sequence
    with pytest.raises(ValueError, match="saturation outside validity domain"):
        sequence.execute(state, 1)
    assert state.gas.concentration is gas
    assert state.environment.saturation_ratio is stored
    np.testing.assert_array_equal(stored, before)
    np.testing.assert_allclose(_molecules(state), [128 / factor, 128])
    assert state.particles.population.sum() == pytest.approx(2 / factor)


@pytest.mark.parametrize("statistical", [False, True])
@pytest.mark.parametrize("dtype", [np.int64, np.float32])
def test_sequence_ratio_precision(statistical, dtype):
    """S=1.9 must clear the 1.8 threshold without truncation."""
    state, source, provider = _case(statistical)
    state.gas.concentration[:, 2] *= 0.95
    original = state.environment.saturation_ratio
    stored = original.astype(dtype)
    state.environment.saturation_ratio = stored
    before = state.gas.concentration.copy()
    with pytest.raises(ValueError, match="saturation_ratio.*float64"):
        (source | provider).execute(state, 1)
    assert state.environment.saturation_ratio is stored
    np.testing.assert_array_equal(stored, original)
    np.testing.assert_array_equal(state.gas.concentration, before)
    assert state.particles.population.sum() == 2
    state.environment.saturation_ratio = original
    (source | provider).execute(state, 1)
    assert state.environment.saturation_ratio is original
    assert state.particles.population.sum() == pytest.approx(5.8)


@pytest.mark.parametrize("statistical", [False, True])
def test_sequence_ratio_protects_registered_storage(statistical):
    """Reject a ratio writer backed by an extension field before refresh."""
    state, source, provider = _case(statistical)
    state.fields.add(FieldSpec("lab.marker", ("box", "gas_species"), "1"))
    marker = state.fields["lab.marker"]
    state.environment.saturation_ratio = marker
    with pytest.raises(ValueError, match="alias"):
        (source | provider).execute(state, 1)
    np.testing.assert_array_equal(marker, 0)
    np.testing.assert_allclose(_molecules(state), [128, 64])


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


def _cold_case(statistical, *, gated=True, lane=2):
    """Stress Buck underflow inside an artificial source temperature range."""
    state, source, provider = _case(statistical, gated=gated)
    strategy = source.source_config.strategy
    domain = replace(
        strategy.validity_domain,
        temperature=ClosedInterval(1.0, 320.0),
        saturation=ClosedInterval(0.0, 3.0) if gated else None,
    )
    source.source_config = replace(
        source.source_config, strategy=replace(strategy, validity_domain=domain)
    )
    provider.condensation_strategy.vapor_pressure_strategy[lane] = (
        WaterBuckStrategy()
    )
    return state, source | provider


@pytest.mark.parametrize("statistical", [False, True])
def test_nonfinite_precursor_ratio(backend, statistical):
    """Finite positive inputs can still overflow the derived ratio."""
    state, source, provider = _case(statistical)
    state.gas.concentration[:, 2] = 5
    provider.condensation_strategy.vapor_pressure_strategy[2] = (
        ConstantVaporPressureStrategy(1e-304)
    )
    with pytest.raises(
        ValueError, match="invalid derived precursor saturation"
    ):
        _run(backend, state, source | provider)


@pytest.mark.parametrize("statistical", [False, True])
def test_zero_precursor_pressure(backend, statistical):
    """Zero pure pressure cannot define S even when the gate admits S=0."""
    state, sequence = _cold_case(statistical)
    state.environment.temperature[:] = 1.5
    with pytest.raises(ValueError, match="positive vapor pressure"):
        _run(backend, state, sequence)


@pytest.mark.warp
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("statistical", [False, True])
def test_zero_pressure_after_forcing(device, statistical):
    """A cold update must stop queued source debits, including after restart."""
    wp = pytest.importorskip("warp")
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    state, sequence = _cold_case(statistical)
    with sequence.prepare(state, device=device, time_step=1) as owner:
        saved = owner.checkpoint()
    with sequence.resume(saved) as owner:
        if device == "cuda:0":
            owner.capture()
        owner.update_environment(temperature=1.5)
        owner.run(2)
        owner._wait()
        np.testing.assert_array_equal(
            owner._session.gas.concentration.numpy(), state.gas.concentration
        )
        with pytest.raises(ValueError, match="positive vapor pressure"):
            owner.synchronize()


@pytest.mark.parametrize("statistical", [False, True])
@pytest.mark.parametrize("gated,lane", [(False, 2), (True, 1)])
def test_zero_pressure_outside_gate(backend, statistical, gated, lane):
    """Only a derived precursor needs positive pure pressure."""
    state, sequence = _cold_case(statistical, gated=gated, lane=lane)
    state.environment.temperature[:] = 1.5
    result = _run(backend, state, sequence)
    np.testing.assert_allclose(_molecules(result), [96, 48], rtol=1e-12, atol=0)
    if backend in ("cpu", "cuda:0"):
        assert result.environment.saturation_ratio[0, lane] == 0.0


@pytest.mark.warp
@pytest.mark.parametrize(
    "backend",
    ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)],
    indirect=True,
)
@pytest.mark.parametrize("statistical", [False, True])
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize(
    "concentration,mass,pure",
    [
        (0.0, 0.03, np.finfo(float).smallest_subnormal),
        (1e-300, 0.03, np.finfo(float).smallest_subnormal),
        (1e304, 0.03, 1e300),
        (1e-300, 1e30, 1e-300),
        (1e-300, 1e22, 1e-300),
        (1e270, 1e30, 1e300),
    ],
)
def test_spectator_ratio_range(
    backend, statistical, gated, concentration, mass, pure
):
    """A representable spectator ratio must not prevent a source pulse."""
    state, source, provider = _case(statistical, gated=gated)
    strategy = provider.condensation_strategy
    state.gas.concentration[0, 3] = concentration
    state.gas.molar_mass[3] = strategy.molar_mass[3] = mass
    strategy.vapor_pressure_strategy[3] = ConstantVaporPressureStrategy(pure)
    result = _run(backend, state, source | provider)
    np.testing.assert_allclose(_molecules(result), [96, 48], rtol=1e-12, atol=0)
    assert result.gas.concentration[0, 3] == concentration
    # Scale c by pure pressure first to keep the reference finite.
    expected = (concentration / pure) * GAS_CONSTANT * 298.15 / mass
    np.testing.assert_allclose(
        result.environment.saturation_ratio[0, 3], expected, rtol=1e-12, atol=0
    )


@pytest.mark.warp
@pytest.mark.parametrize(
    "backend",
    ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)],
    indirect=True,
)
@pytest.mark.parametrize("statistical", [False, True])
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize(
    "concentration,mass,pure,overflow",
    [
        (1.2038447841393535e-15, 0.7, 2.3715e-320, False),
        # Scaling c and M together preserves the ratio even at tiny cRT.
        (
            1.2038447841393535e-15 * 2.0**-900,
            0.7 * 2.0**-900,
            2.3715e-320,
            False,
        ),
        (1.2038447841393537e-15, 0.7, 2.3715e-320, True),
        (1.7330348871672778e-16, 0.7, 3.414e-321, False),
        # Partial pressure alone rounds this overflow down to a finite value.
        (7.524029900870961e-19, 0.7, 1.5e-323, True),
        # Both regrouping cRT and multiplying M by pure give false passes.
        (5.2668209306096725e-18, 0.7, 1.04e-322, True),
        # The same rounding errors occur at and above the first normal pressure.
        (2.9044472792474508e-5, 0.018, np.finfo(float).tiny, False),
        (0.0011295072752628985, 0.7, 2.2250738585072034e-308, False),
        (0.0036776708955994068, 0.7, 7.244831042001352e-308, True),
        # Directly splitting pure * 2**1024 would overflow here.
        (5.076268686292877e304, 0.7, 0.9999999999999999, False),
    ],
)
def test_spectator_overflow_boundary(
    backend, statistical, gated, concentration, mass, pure, overflow
):
    """Distinguish intermediate rounding from genuine float64 overflow."""
    state, source, provider = _case(statistical, gated=gated)
    strategy = provider.condensation_strategy
    state.gas.concentration[0, 3] = concentration
    state.gas.molar_mass[3] = strategy.molar_mass[3] = mass
    strategy.vapor_pressure_strategy[3] = ConstantVaporPressureStrategy(pure)
    exact = (
        Fraction(concentration)
        * Fraction(GAS_CONSTANT)
        * Fraction(298.15)
        / Fraction(mass)
        / Fraction(pure)
    )
    if overflow:
        with pytest.raises(OverflowError):
            float(exact)
        with pytest.raises(ValueError, match="saturation.*finite"):
            _run(backend, state, source | provider)
        return
    result = _run(backend, state, source | provider)
    assert result.environment.saturation_ratio[0, 3] == float(exact)
    np.testing.assert_allclose(_molecules(result), [96, 48], rtol=1e-12, atol=0)


@pytest.mark.parametrize("statistical", [False, True])
def test_pressure_failure_keeps_gas_inputs(statistical):
    """A failed custom pressure law must not publish in-place edits."""

    class FailingPressure(ConstantVaporPressureStrategy):
        def partial_pressure(self, concentration, molar_mass, temperature):
            concentration *= 0.5
            molar_mass *= 2
            raise ValueError("invalid partial pressure")

    state, source, provider = _case(statistical)
    provider.condensation_strategy.vapor_pressure_strategy = FailingPressure(1)
    fields = (
        state.gas.concentration,
        state.gas.molar_mass,
        state.environment.saturation_ratio,
    )
    before = [field.copy() for field in fields]
    with pytest.raises(ValueError, match="invalid partial pressure"):
        (source | provider).execute(state, 1)
    for field, original in zip(fields, before, strict=True):
        np.testing.assert_array_equal(field, original)
    assert state.particles.population.sum() == 2


@pytest.mark.parametrize("initial", [1.5, 280.0])
def test_sequence_waits_for_second_precursor(initial):
    """B needs positive vapor pressure only after the warming operation."""
    from particula import BoxProcess
    from particula.dynamics import Nucleation

    class Warm(BoxProcess):
        def advance(self, aerosol, **kwargs):
            aerosol.environment.temperature[:] = 298.15

    class WarmPressure(ConstantVaporPressureStrategy):
        def pure_vapor_pressure(self, temperature):
            if temperature < 290:
                raise ValueError("outside warm law domain")
            return 1.0

    state, sequence = _cold_case(False, lane=1)
    state.environment.temperature[:] = initial
    first, provider = sequence._leaf_processes()
    laws = provider.condensation_strategy.vapor_pressure_strategy
    if initial == 280:
        laws[1] = WarmPressure(1.0)
    second = Nucleation(
        replace(first.source_config, precursor_index=1), first.commit_config
    )
    warm = Warm(name="warm", writes=("environment.temperature",))
    (first | warm | second | provider).execute(state, 1)
    np.testing.assert_allclose(_molecules(state), [48, 24], rtol=1e-12, atol=0)
    assert state.particles.population.sum() == pytest.approx(12)
    ratios = state.environment.saturation_ratio[0]
    pure = laws[1].pure_vapor_pressure(298.15)
    expected = 48 * GAS_CONSTANT * 298.15 / AVOGADRO_NUMBER / pure
    np.testing.assert_allclose(
        ratios[1:3], [expected, 0.75], rtol=1e-12, atol=0
    )


@pytest.mark.parametrize("backend", ["sequence", "native"])
@pytest.mark.parametrize("statistical", [False, True])
def test_second_precursor_after_dilution(backend, statistical):
    """A synthetic B ratio overflows before dilution but is valid at B's gate."""
    from particula.dynamics import Nucleation

    state, first, provider = _case(statistical)
    gas = state.gas
    gas.concentration[0, 1] = gas.molar_mass[1] * 1e9 / AVOGADRO_NUMBER
    provider.condensation_strategy.vapor_pressure_strategy[1] = (
        ConstantVaporPressureStrategy(1e-320)
    )
    strategy = first.source_config.strategy
    domain = replace(
        strategy.validity_domain, saturation=ClosedInterval(0, 1.5e308)
    )
    second = Nucleation(
        replace(
            first.source_config,
            precursor_index=1,
            strategy=replace(
                strategy, coefficient=1e-8, validity_domain=domain
            ),
        ),
        first.commit_config,
    )
    dilution = Dilution(DilutionStrategy(np.log(4)))
    result = _run(backend, state, first | dilution | second | provider)
    # A consumes 32 B and 16 A per m³, then B consumes two B and one A per event.
    available = (1e9 - 32) / 4
    events = available * 1e-8
    np.testing.assert_allclose(
        _molecules(result),
        [available - 2 * events, 12 - events],
        rtol=1e-12,
        atol=0,
    )
    ratios = result.environment.saturation_ratio[0]
    assert 1e308 < ratios[1] < 1.5e308
    assert ratios[2] == pytest.approx((12 - events) / 32)


@pytest.mark.parametrize("statistical", [False, True])
@pytest.mark.parametrize(
    "concentration,pure,expected",
    [
        (0.0, np.finfo(float).smallest_subnormal, 0.0),
        (
            2.1254900059825236e-23,
            1.4636106643555552e-19,
            np.nextafter(1.8, 0.0),
        ),
    ],
)
def test_gate_pressure_operation_order(
    backend, statistical, concentration, pure, expected
):
    """Compute partial pressure first, including one float below the gate."""
    state, source, provider = _case(statistical)
    state.gas.concentration[0, 2] = concentration
    provider.condensation_strategy.vapor_pressure_strategy[2] = (
        ConstantVaporPressureStrategy(pure)
    )
    before = state.gas.concentration.copy()
    result = _run(backend, state, source | provider)
    assert result.environment.saturation_ratio[0, 2] == expected
    np.testing.assert_array_equal(result.gas.concentration, before)
    assert result.particles.population.sum() == 2


@pytest.mark.parametrize("statistical", [False, True])
def test_gate_admits_exact_lower_bound(backend, statistical):
    """The adjacent case at exactly 1.8 still admits an integral pulse."""
    state, source, provider = _case(statistical)
    gas = state.gas
    partial = (
        gas.concentration[0, 2] * GAS_CONSTANT * 298.15 / gas.molar_mass[2]
    )
    pure = partial / 1.8
    assert partial / pure == 1.8
    provider.condensation_strategy.vapor_pressure_strategy[2] = (
        ConstantVaporPressureStrategy(pure)
    )
    result = _run(backend, state, source | provider)
    np.testing.assert_allclose(_molecules(result), [96, 48], rtol=1e-12, atol=0)
    assert result.particles.population.sum() == pytest.approx(6)
