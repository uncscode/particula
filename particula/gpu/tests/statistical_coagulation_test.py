"""Cross-check resident statistical coagulation against the native event law."""

import numpy as np
import pytest

from particula.dynamics import BrownianCoagulationStrategy, Coagulation
from particula.particles.tests.statistical_particle_data_test import (
    _build_test_aerosol,
    _fit_test_population,
    _make_singleton_fixture,
)

wp = pytest.importorskip("warp")
pytestmark = pytest.mark.warp

from particula.gpu.statistical_coagulation import (  # noqa: E402
    StatisticalCoagulationEventBudgetError,
    WarpStatisticalCoagulation,
)


@pytest.fixture(params=("cpu", "cuda:0"))
def device(request):
    """Run native comparisons on Warp CPU and physical CUDA when available."""
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    return request.param


def _population(count):
    """Build wet charged parents and one empty box with independent streams."""
    source = _make_singleton_fixture()
    source.population[0, :2] = count
    source.volume[0] = 2e-14
    return _fit_test_population(source, capacity=2, buffer_capacity=1)


@pytest.mark.parametrize("count", [(12, 8), (8.25, 5.75)])
@pytest.mark.parametrize("batch_size", [1, 4])
def test_multiple_generations_match_native_tickets(device, count, batch_size):
    """Compare per-member masses, charge groups, multiplicities and clocks."""
    particles = _population(count)
    reference = _build_test_aerosol(particles.copy())
    process = Coagulation(
        BrownianCoagulationStrategy("particle_resolved"),
        statistical_max_batch_size=batch_size,
    )
    carrier = WarpStatisticalCoagulation(
        particles,
        device=device,
        max_pair_evaluations=512,
        max_batch_size=batch_size,
    )
    environment = reference.environment
    for _ in range(8):
        process.execute(reference, time_step=0.5)
        carrier.step(environment.temperature, environment.pressure, 0.5)
        current = carrier.to_cpu()
        for original, observed in zip(
            reference.particles.boxes, current.boxes, strict=True
        ):
            np.testing.assert_array_equal(original.rng, observed.rng)
            assert original.clock == observed.clock
        np.testing.assert_allclose(
            current.species_mass_inventory,
            particles.species_mass_inventory,
            rtol=1e-13,
            atol=0,
        )
        np.testing.assert_allclose(
            current.charge_inventory, particles.charge_inventory, atol=1e-13
        )
        np.testing.assert_allclose(
            current.water_mass_inventory,
            particles.water_mass_inventory,
            rtol=1e-13,
            atol=0,
        )
        sizes = np.geomspace(1e-8, 1e-6, 75)
        fractions = np.linspace(0, 1, 21)
        expected = reference.particles.get_distributions(0, sizes, fractions)
        observed = current.get_distributions(0, sizes, fractions)
        for key, values in expected.items():
            np.testing.assert_allclose(
                observed[key], values, rtol=2e-13, atol=0, err_msg=key
            )
    assert sum(count) - current.population.sum() > 3.0
    assert current.boxes[1].rng[1] == 0


@pytest.mark.parametrize("batch_size", [1, 4])
def test_staged_failure_preserves_parent_and_restart(device, batch_size):
    """Check atomic rollback across boxes, budget errors and checkpoint checks."""
    particles = _population((12, 8))
    owner = WarpStatisticalCoagulation(
        particles,
        device=device,
        max_events=1,
        max_pair_evaluations=64,
        max_batch_size=batch_size,
    )
    initial = owner.checkpoint_state()
    for error, forces, duration in (
        (StatisticalCoagulationEventBudgetError, [290.0, 290.0], 10000.0),
        (ValueError, [290.0, -1.0], 1e-4),
    ):
        with pytest.raises(error):
            owner.step(forces, 1e5, duration)
        for key, value in owner.checkpoint_state().items():
            np.testing.assert_array_equal(value, initial[key])
    with pytest.raises(MemoryError):
        owner.validate_checkpoint_state(initial, max_workspace_bytes=32)
    invalid = dict(initial, count=initial["count"].copy())
    invalid["count"][0, 0] *= 0.5
    with pytest.raises(ValueError, match="lineage|inventory"):
        owner.validate_checkpoint_state(invalid)
    assert owner.total_propensity(290.0, 1e5)[1] == 0.0


def test_fractional_tail_and_device_limit(device):
    """A subunit parcel has no finite-population pair and spends no tickets."""
    particles = _population((0.25, 0.5))
    owner = WarpStatisticalCoagulation(
        particles, device=device, max_pair_evaluations=3
    )
    np.testing.assert_array_equal(owner.total_propensity(290.0, 1e5), 0)
    owner.step(290.0, 1e5, 1e6)
    np.testing.assert_array_equal(owner.last_events, 0)
    for original, after in zip(
        particles.boxes, owner.to_cpu().boxes, strict=True
    ):
        np.testing.assert_array_equal(original.rng, after.rng)
    with pytest.raises(OverflowError, match="pair budget"):
        WarpStatisticalCoagulation(
            particles, device=device, max_pair_evaluations=2
        )


def test_refined_flank_total_rate_and_daughter_shape(device):
    """Shared-group finite-count correction survives splitting and collisions."""
    from particula.dynamics.coagulation.statistical_coagulation import (
        StatisticalCoagulationLayout,
        _get_pair_race,
    )
    from particula.particles.tests.statistical_condensation_shape_test import (
        _one_flank,
    )

    particles = _one_flank()
    particles.volume[:] = 1.0e-14
    particles.boxes[0].weight[:] = 9.25
    process = Coagulation(
        BrownianCoagulationStrategy("particle_resolved"),
        statistical_flank_intervals=8,
        statistical_max_pair_evaluations=512,
    )
    carrier = WarpStatisticalCoagulation(
        particles,
        device=device,
        flank_intervals=8,
        max_pair_evaluations=512,
    )
    layout = StatisticalCoagulationLayout.from_particles(
        particles, flank_intervals=8
    )
    _, _, _, hazard = _get_pair_race(
        process.coagulation_strategy,
        layout.box_arrays(0),
        np.r_[particles.density, 1000.0],
        290.0,
        1e5,
        particles.volume[0],
        512,
    )
    np.testing.assert_allclose(
        carrier.total_propensity(290.0, 1e5), hazard.sum(), rtol=2e-12, atol=0
    )
    reference = _build_test_aerosol(particles.copy())
    process.execute(reference, 3.0)
    carrier.step(290.0, 1e5, 3.0)
    snapshot = carrier.to_cpu()
    assert carrier.last_events[0] >= 2
    np.testing.assert_array_equal(
        snapshot.boxes[0].rng, reference.particles.boxes[0].rng
    )
    sizes = np.geomspace(1e-8, 1e-5, 101)
    fractions = np.linspace(0, 1, 21)
    expected = reference.particles.get_distributions(0, sizes, fractions)
    for key, values in snapshot.get_distributions(0, sizes, fractions).items():
        np.testing.assert_allclose(
            values, expected[key], rtol=3e-13, atol=0, err_msg=key
        )


def test_unrepresentable_clock_counter_and_charge_preserve_state(device):
    """Extreme continuation values fail without committing an event or ticket."""
    tests = (
        ("clock", 1e20, ValueError),
        ("counter", np.iinfo(np.uint64).max, OverflowError),
        ("charge", np.iinfo(np.int64).max, OverflowError),
    )
    for field, value, failure in tests:
        particles = _population((2, 2))
        box = particles.boxes[0]
        if field == "clock":
            box.clock = value
        elif field == "counter":
            box.rng[1] = value
        else:
            box.packet["charge"][:] = value
        owner = WarpStatisticalCoagulation(
            particles, device=device, max_pair_evaluations=8
        )
        before = owner.checkpoint_state()
        with pytest.raises(failure, match=field):
            owner.step(290.0, 1e5, 3000.0)
        for key, original in before.items():
            np.testing.assert_array_equal(
                original, owner.checkpoint_state()[key]
            )


def test_single_unit_debit_cannot_round_to_two(device):
    """Rollback when a unit draw would subtract two represented particles."""
    large = float(2**53 + 2)
    particles = _population((large, large))
    reference = _build_test_aerosol(particles.copy())
    process = Coagulation(BrownianCoagulationStrategy("particle_resolved"))
    original_box = reference.particles.boxes[0]
    with pytest.raises(ValueError, match="cannot represent parent debit"):
        process.execute(reference, 1.0)
    assert reference.particles.boxes[0] is original_box
    owner = WarpStatisticalCoagulation(
        particles, device=device, max_pair_evaluations=32
    )
    before = owner.checkpoint_state()
    with pytest.raises(FloatingPointError, match="precision"):
        owner.step(290.0, 1e5, 1.0)
    for key, current in owner.checkpoint_state().items():
        np.testing.assert_array_equal(current, before[key])


@pytest.mark.parametrize("batch_size", [1, 4])
def test_all_native_encounters_drive_the_weighted_race(device, batch_size):
    """Exercise every additive mask through staged weighted daughter creation."""
    from dataclasses import replace

    from particula.dynamics import VanDerWaalsCoagulationStrategy
    from particula.dynamics.coagulation.statistical_coagulation import (
        StatisticalCoagulationLayout,
        _get_pair_race,
    )
    from particula.dynamics.coagulation.tests.statistical_kernel_test import (
        AIR_DENSITY,
        DISSIPATION,
        _strategies,
    )
    from particula.gpu.kernels._coagulation_config import (
        CoagulationMechanismConfig,
    )

    fit = _population((12, 8))
    # Neutral sulfate keeps every daughter within the dispersion fit domain.
    fit.boxes[0].packet["charge"][1] = 0
    owner = WarpStatisticalCoagulation(
        fit, device=device, max_pair_evaluations=210, max_batch_size=batch_size
    )
    direct = WarpStatisticalCoagulation(
        fit,
        device=device,
        max_pair_evaluations=210,
        max_batch_size=batch_size,
        algorithm_mode="reference",
    )
    layout = StatisticalCoagulationLayout.from_particles(fit)
    names = (
        "brownian",
        "charged_hard_sphere",
        "sedimentation_sp2016",
        "turbulent_shear_st1956",
        "van_der_waals",
    )
    components = [
        *_strategies(),
        VanDerWaalsCoagulationStrategy("particle_resolved", 7e-21, 1.0),
    ]
    expected = []
    for strategy in components:
        _, _, _, hazard = _get_pair_race(
            strategy,
            layout.box_arrays(0),
            np.r_[fit.density, 1000.0],
            290.0,
            1e5,
            fit.volume[0],
            210,
            max_batch_size=batch_size,
        )
        expected.append(hazard.sum())
    for mask in (*range(1, 16), 16, 20, 24, 28):
        enabled = [index for index in range(len(names)) if mask & (1 << index)]
        reference = sum(expected[index] for index in enabled)
        options = dict(
            mechanism_config=CoagulationMechanismConfig(
                mechanisms=tuple(names[index] for index in enabled),
                hamaker_constant=7e-21 if 4 in enabled else None,
                relative_permittivity=1.0 if 4 in enabled else None,
            ),
            fluid_density=AIR_DENSITY,
            turbulent_dissipation=DISSIPATION,
            settling_density="mean",
        )
        fork = owner.copy()
        rates = fork.total_propensity(290.0, 1e5, **options)
        np.testing.assert_allclose(rates, [reference, 0.0], rtol=5e-10, atol=0)
        fork.step(290.0, 1e5, 3.0 / reference, **options)
        baseline = direct.copy()
        options["mechanism_config"] = replace(
            options["mechanism_config"], algorithm_mode="reference"
        )
        baseline.step(290.0, 1e5, 3.0 / reference, **options)
        np.testing.assert_array_equal(fork.last_events, baseline.last_events)
        actual = fork.checkpoint_state()
        expected_state = baseline.checkpoint_state()
        for name in ("counter", "count"):
            np.testing.assert_array_equal(
                actual[name], expected_state[name], err_msg=f"{mask=} {name}"
            )
        live = actual["count"] > 0
        for name in ("charge", "mass", "origin", "subgroup"):
            np.testing.assert_array_equal(
                actual[name][live],
                expected_state[name][live],
                err_msg=f"{mask=} {name}",
            )
        snapshot = fork.to_cpu()
        assert fork.last_events[0] > 0
        np.testing.assert_allclose(
            snapshot.species_mass_inventory,
            fit.species_mass_inventory,
            rtol=1e-13,
            atol=0,
        )
        np.testing.assert_allclose(
            snapshot.water_mass_inventory,
            fit.water_mass_inventory,
            rtol=1e-13,
            atol=0,
        )
        np.testing.assert_array_equal(
            snapshot.charge_inventory, fit.charge_inventory
        )


def test_exported_checkpoint_owns_every_array(device):
    """Editing any exported field must preserve the resident ledger and RNG."""
    owner = WarpStatisticalCoagulation(
        _population((12, 8)), device=device, max_pair_evaluations=64
    )
    owner.step(290.0, 1e5, 0.1)
    exported = owner.checkpoint_state()
    expected = {name: array.copy() for name, array in exported.items()}
    for array in exported.values():
        array.fill(1)
    for name, array in owner.checkpoint_state().items():
        np.testing.assert_array_equal(array, expected[name], err_msg=name)


def test_inexact_fractional_cross_debit_rolls_back(device):
    """A 0.75-member transfer cannot debit one member from a coarse parent."""
    from particula.dynamics import SedimentationCoagulationStrategy
    from particula.gpu.kernels.coagulation import CoagulationMechanismConfig

    population = _population((float(2**52 + 1), 0.75))
    initial = population.copy()
    # Equal-size self-pairs have zero settling speed difference, so only
    # the cross-pair can be selected. Its two parents have different sizes.
    process = Coagulation(SedimentationCoagulationStrategy("particle_resolved"))
    with pytest.raises(ValueError, match="debit"):
        process.execute(_build_test_aerosol(population), time_step=1.0)
    np.testing.assert_array_equal(population.population, initial.population)
    np.testing.assert_array_equal(population.boxes[0].rng, initial.boxes[0].rng)
    owner = WarpStatisticalCoagulation(
        population, device=device, max_pair_evaluations=64
    )
    before = owner.checkpoint_state()
    with pytest.raises(FloatingPointError, match="precision"):
        owner.step(
            290.0,
            1e5,
            1.0,
            mechanism_config=CoagulationMechanismConfig(
                mechanisms=("sedimentation_sp2016",)
            ),
            settling_density="mean",
        )
    for name, array in owner.checkpoint_state().items():
        np.testing.assert_array_equal(array, before[name], err_msg=name)


def test_depleted_self_collision_matches_reference_hazard_and_budget(device):
    """Depleting a self-colliding cohort must not double-count its daughter."""
    import math

    mask = (1 << 64) - 1

    def ticket(key, counter):
        bits = (key + (counter + 1) * 0x9E3779B97F4A7C15) & mask
        bits = ((bits ^ (bits >> 30)) * 0xBF58476D1CE4E5B9) & mask
        bits = ((bits ^ (bits >> 27)) * 0x94D049BB133111EB) & mask
        return (((bits ^ (bits >> 31)) >> 12) + 0.5) / float(1 << 52)

    for counts, key in (((8.0, 1.5), 172), ((1.5, 8.0), 1)):
        particles = _population(counts)
        common = dict(
            device=device,
            stream_keys=[key, 999999],
            max_events=1,
            max_pair_evaluations=64,
        )
        ref = WarpStatisticalCoagulation(
            particles, algorithm_mode="reference", **common
        )
        counter0 = int(ref._counter.numpy()[0])
        rate0 = ref.total_propensity(290.0, 1e5)[0]
        t1 = -math.log1p(-ticket(key, counter0)) / rate0
        ref.step(290.0, 1e5, t1 * (1.0 + 1e-6))
        post_rate = ref.total_propensity(290.0, 1e5)[0]

        opt = WarpStatisticalCoagulation(
            particles, algorithm_mode="optimized", **common
        )
        opt.step(290.0, 1e5, t1 * (1.0 + 1e-6))
        np.testing.assert_allclose(
            opt._opt_cache["race"].rate.numpy()[0], post_rate, rtol=1e-12
        )

        t_tight = t1 + 0.99 * (
            -math.log1p(-ticket(key, counter0 + 2)) / post_rate
        )
        run_ref = WarpStatisticalCoagulation(
            particles, algorithm_mode="reference", **common
        )
        run_opt = WarpStatisticalCoagulation(
            particles, algorithm_mode="optimized", **common
        )
        run_ref.step(290.0, 1e5, t_tight)
        run_opt.step(290.0, 1e5, t_tight)
        np.testing.assert_array_equal(run_opt.last_events, run_ref.last_events)


def test_multiblock_rate_overflow_preserves_state(device):
    """Multiple row groups can report pair overflow in the same box."""
    from particula.particles.tests.statistical_condensation_shape_test import (
        _one_flank,
    )

    particles = _one_flank()
    particles.volume[:] = 1e-305
    particles.boxes[0].weight[:] = 1e14
    for mode in ("reference", "optimized"):
        owner = WarpStatisticalCoagulation(
            particles,
            device=device,
            algorithm_mode=mode,
            flank_intervals=64,
            max_pair_evaluations=100_000,
        )
        before = owner.checkpoint_state()
        with pytest.raises(ValueError, match="pair rate"):
            owner.total_propensity(290.0, 1e5)
        for key, value in owner.checkpoint_state().items():
            np.testing.assert_array_equal(value, before[key])


def test_charged_hard_sphere_mfp_underflow_matches_reference(device):
    """Underflowing mean free path falls back to the reference zero hazard."""
    from particula.gpu.kernels._coagulation_config import (
        CoagulationMechanismConfig,
    )

    fit = _population((8.0, 1.5))
    fit.boxes[0].packet["charge"][:] = 0
    for mode in ("reference", "optimized"):
        owner = WarpStatisticalCoagulation(
            fit, device=device, algorithm_mode=mode
        )
        cfg = CoagulationMechanismConfig(
            mechanisms=("charged_hard_sphere",), algorithm_mode=mode
        )
        np.testing.assert_array_equal(
            owner.total_propensity(1e-10, 1e308, mechanism_config=cfg),
            [0.0, 0.0],
        )


def test_optimized_workspace_bytes_accounts_for_scratch(device):
    """Optimized coagulation budgets cached transport, tile and bucket scratch."""
    from particula.gpu.kernels._coagulation_config import (
        CoagulationMechanismConfig,
    )

    fit = _population((8.0, 1.5))
    ref = WarpStatisticalCoagulation(
        fit, device=device, max_pair_evaluations=16, algorithm_mode="reference"
    )
    opt = WarpStatisticalCoagulation(
        fit, device=device, max_pair_evaluations=16, algorithm_mode="optimized"
    )
    assert opt.workspace_bytes > ref.workspace_bytes
    with pytest.raises(MemoryError):
        WarpStatisticalCoagulation(
            fit,
            device=device,
            max_pair_evaluations=16,
            algorithm_mode="optimized",
            max_workspace_bytes=ref.workspace_bytes,
        )
    cfg = CoagulationMechanismConfig(
        mechanisms=("charged_hard_sphere",), algorithm_mode="optimized"
    )
    assert opt.get_workspace_bytes(cfg) > opt.workspace_bytes
    tight = WarpStatisticalCoagulation(
        fit,
        device=device,
        max_pair_evaluations=16,
        algorithm_mode="optimized",
        max_workspace_bytes=opt.workspace_bytes,
    )
    with pytest.raises(MemoryError):
        tight.total_propensity(290.0, 1e5, mechanism_config=cfg)


def test_batch_propensity_and_work(device):
    """With ample parents every initial hazard scales by the inverse cap."""
    particles = _population((128, 64))
    exact = WarpStatisticalCoagulation(
        particles, device=device, max_pair_evaluations=8192
    )
    grouped = WarpStatisticalCoagulation(
        particles, device=device, max_pair_evaluations=8192, max_batch_size=8
    )
    rate = exact.total_propensity(290.0, 1e5)
    np.testing.assert_allclose(
        grouped.total_propensity(290.0, 1e5), rate / 8, rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(
        grouped.proposal_rate(290.0, 1e5), rate / 8, rtol=1e-12, atol=0
    )
    for owner in (exact, grouped):
        owner.step(290.0, 1e5, 48 / rate[0])
        loss = 192 - owner.to_cpu().population.sum()
        assert loss == owner.last_events[0] * owner.max_batch_size
    assert 0 < grouped.last_events[0] < exact.last_events[0]
    with pytest.raises(ValueError, match="requires full_pairs"):
        WarpStatisticalCoagulation(
            particles, device=device, sampler="size_first", max_batch_size=2
        )


def test_fractional_batch_exhaustion_matches_reference(device):
    """Do not postpone the final collision when the live sum exceeds one."""
    from particula.gpu.kernels._coagulation_config import (
        CoagulationMechanismConfig,
    )

    fit = _population((1000.7, 37.3))
    results = []
    for mode in ("reference", "optimized"):
        owner = WarpStatisticalCoagulation(
            fit,
            device=device,
            max_batch_size=8,
            algorithm_mode=mode,
            max_pair_evaluations=65536,
        )
        config = CoagulationMechanismConfig(
            mechanisms=("sedimentation_sp2016",), algorithm_mode=mode
        )
        events = []
        for _ in range(3):
            owner.step(
                290.0,
                1e5,
                1e10,
                mechanism_config=config,
                settling_density="mean",
            )
            events.append(int(owner.last_events[0]))
        assert events[0] > 0 and events[1:] == [0, 0]
        results.append(owner.checkpoint_state())
    for field in ("counter", "count"):
        np.testing.assert_array_equal(results[0][field], results[1][field])


@pytest.mark.parametrize("slots,weight", [(257, 16.0), (11, 1 / 11), (10, 0.1)])
def test_grouped_brownian_entry(device, slots, weight):
    """Compare wide pair tables and the one-member boundary on entry."""
    from particula.particles.tests.statistical_particle_data_test import (
        _make_resolved_population,
    )

    masses = np.ones((1, slots, 3)) * 1e-18
    masses[0, :, 0] *= np.linspace(1, 2, slots)
    source = _make_resolved_population(
        masses, np.full((1, slots), weight), np.zeros((1, slots)), [2e-14]
    )
    fit = _fit_test_population(source, capacity=slots, buffer_capacity=8)
    outputs = []
    for mode in ("reference", "optimized"):
        owner = WarpStatisticalCoagulation(
            fit,
            device=device,
            max_batch_size=8,
            algorithm_mode=mode,
            max_events=16,
            max_pair_evaluations=65536,
        )
        assert np.count_nonzero(owner.checkpoint_state()["count"]) == slots
        rate = owner.total_propensity(290.0, 1e5)[0]
        if mode == "reference":
            reference_rate = rate
            duration = 4 / rate if slots > 256 else 1e10
        else:
            np.testing.assert_allclose(rate, reference_rate, rtol=1e-12, atol=0)
        owner.step(290.0, 1e5, duration)
        outputs.append((int(owner.last_events[0]), owner.checkpoint_state()))
    assert outputs[0][0] == outputs[1][0]
    if slots > 256:
        assert outputs[0][0] > 0
    else:
        # The reference sums in slot order, just above one for 11 slots
        # and just below for 10. One collision takes the total below one.
        assert outputs[0][0] == int(slots == 11)
    for field in ("count", "counter", "mass", "charge"):
        np.testing.assert_array_equal(
            outputs[0][1][field], outputs[1][1][field]
        )
