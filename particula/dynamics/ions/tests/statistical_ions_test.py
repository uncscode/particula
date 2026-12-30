"""Conservation, ion transfer and multi-charge tests on statistical particles."""

from copy import deepcopy

import numpy as np
import pytest
import warp as wp
from particula.dynamics.ions.coagulation import (
    NEGATIVE_ION_MASS,
    POSITIVE_ION_MASS,
)
from particula.dynamics.ions.statistical import (
    StatisticalIonInventory,
    advance_statistical_ions,
)
from particula.particles import ParticleData, StatisticalParticleData
from particula.particles.tests.statistical_capability_matrix_test import (
    _make_statistical_aerosol,
)
from particula.particles.tests.statistical_multicharge_test import (
    _charge_summary,
)


@pytest.fixture(params=["numpy", "cpu", "cuda:0"])
def device(request):
    """Run NumPy and Warp backends independently."""
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    return request.param


def _parcel(charge=(0,), count=1.0):
    """Bind a 100 nm core population and two reserved nonvolatile columns."""
    state = _make_statistical_aerosol()
    members = len(charge)
    mass = np.zeros((1, members, 3))
    if count:
        mass[0, :, 0] = 1000 * np.pi / 6 * 1e-21
    source = ParticleData(
        masses=mass,
        population=np.full((1, members), float(count)),
        charge=np.array([charge], dtype=float),
        density=np.full(3, 1000.0),
        volume=np.array([1e-12]),
        distribution_type="particle_resolved",
    )
    state.particles = StatisticalParticleData.from_resolved(
        source,
        species=("core", "positive", "negative"),
        capacity=1,
        buffer_capacity=0,
        max_subgroups_per_row=16,
        attempts=0,
    )
    return state


def _inventory(state, counts):
    """Return ion counts in positive, negative and neutral order."""
    return StatisticalIonInventory.from_particles(
        state.particles, 1, 2, counts=[counts]
    )


@pytest.mark.parametrize("events", [4, 3])
def test_fractional_attachment(device, events):
    """Exhaust one ion without a spurious extra fractional attachment."""
    count = 1.0 / events
    state = _parcel(count=count)
    ions = _inventory(state, [1, 0, 0])
    result = advance_statistical_ions(
        state, ions, 10000, device=device, max_events=events
    )
    np.testing.assert_array_equal(result.inventory.counts, [[0, 0, 0]])
    np.testing.assert_array_equal(result.attached, [[1, 0]])
    np.testing.assert_array_equal(ions.counts, [[1, 0, 0]])
    assert _charge_summary(state.particles) == {events: count}
    np.testing.assert_allclose(
        state.particles.species_mass_inventory[0, 1],
        POSITIVE_ION_MASS,
        rtol=1e-14,
        atol=0,
    )


def test_repeated_tenths_deplete_the_pool(device):
    """Allow enough time for attachment against rising Coulomb repulsion."""
    state = _parcel(count=0.1)
    ions = _inventory(state, [1, 0, 0])
    result = advance_statistical_ions(
        state, ions, 1e8, device=device, max_events=10
    )
    np.testing.assert_array_equal(result.inventory.counts, [[0, 0, 0]])
    np.testing.assert_allclose(result.attached, [[1, 0]], rtol=1e-15, atol=0)
    assert _charge_summary(state.particles) == {10: 0.1}


def test_closed_recombination_cleanup(device):
    """With no aerosols, opposite ions form neutral pairs exported on request."""
    state = _parcel(count=0)
    initial = _inventory(state, [4, 3, 2])
    result = advance_statistical_ions(
        state, initial, 100, device=device, max_events=3
    )
    np.testing.assert_array_equal(result.inventory.counts, [[1, 0, 5]])
    np.testing.assert_array_equal(result.recombined, [3])
    neutral = advance_statistical_ions(
        state, result.inventory, 1, device=device, cleanup=True
    )
    np.testing.assert_array_equal(neutral.inventory.counts, [[1, 0, 0]])
    np.testing.assert_array_equal(neutral.exported, [5])
    assert state.particles.population.sum() == 0


def test_charge_ladder_and_finite_reservoirs(device):
    """Seven initial charge classes in one row retain each polarity budget."""
    state = _parcel(charge=tuple(range(-3, 4)), count=10.0)
    control = deepcopy(state)
    initial = _inventory(state, [5, 6, 1])
    counts = state.particles.population.copy()
    mass = state.particles.species_mass_inventory.copy()
    controls = dict(production_rate=12e12, max_events=256, cleanup=True)
    result = advance_statistical_ions(
        state, initial, 1, device=device, **controls
    )
    reference = advance_statistical_ions(control, initial, 1, **controls)
    assert result.pairs[0] > 0
    assert result.attached.min() > 0
    np.testing.assert_allclose(
        result.inventory.counts, reference.inventory.counts, atol=1e-12
    )
    np.testing.assert_allclose(result.attached, reference.attached, atol=1e-12)
    assert _charge_summary(state.particles) == pytest.approx(
        _charge_summary(control.particles)
    )
    assert len(_charge_summary(state.particles)) > 4
    np.testing.assert_allclose(state.particles.population, counts, rtol=1e-13)
    np.testing.assert_allclose(
        result.inventory.counts[:, :2]
        + result.attached
        + result.recombined[:, None],
        initial.counts[:, :2] + result.pairs[:, None],
        rtol=1e-13,
    )
    np.testing.assert_allclose(result.exported, result.recombined + 1)
    np.testing.assert_allclose(
        state.particles.charge_inventory
        + result.inventory.counts[:, 0]
        - result.inventory.counts[:, 1],
        [-1],
        atol=1e-11,
        rtol=0,
    )
    np.testing.assert_allclose(
        state.particles.species_mass_inventory[:, 1:] - mass[:, 1:],
        result.attached * [POSITIVE_ION_MASS, NEGATIVE_ION_MASS],
        rtol=1e-12,
        atol=0,
    )
    np.testing.assert_allclose(
        state.particles.species_mass_inventory[:, 0],
        mass[:, 0],
        rtol=1e-13,
        atol=0,
    )


def test_failed_ion_interval_is_atomic(device):
    """Exhausting the event budget cannot publish early events or RNG draws."""
    state = _parcel(count=0)
    ions = _inventory(state, [0, 0, 0])
    original = state.particles.boxes
    rng = original[0].rng.copy()
    with pytest.raises(RuntimeError, match="budget"):
        advance_statistical_ions(
            state, ions, 1, device=device, production_rate=100e12, max_events=1
        )
    assert state.particles.boxes is original
    np.testing.assert_array_equal(original[0].rng, rng)
    np.testing.assert_array_equal(ions.counts, 0)


@pytest.mark.parametrize("pool", [1.0, 0.25])
def test_independent_waiting_time(device, pool):
    """Bracket the first attachment with the analytic exponential waiting law."""
    from particula.dynamics.coagulation.statistical_coagulation import (
        get_statistical_ticket,
    )
    from particula.dynamics.ions.attachment import attachment_coefficient

    state = _parcel(count=2.5)
    ions = _inventory(state, [pool, 0, 0])
    box = state.particles.boxes[0]
    seed = np.random.SeedSequence([int(box.rng[0]), state.particles.box_ids[0]])
    ticket = get_statistical_ticket(
        seed.generate_state(1, dtype=np.uint64)[0], int(box.rng[1])
    )
    # For pool <= 1 the pair rate scales with pool, but so does the
    # packet transferred per event. The first-event frequency is unchanged.
    frequency = float(attachment_coefficient(50e-9, 0, 1)) * 2.5 / 1e-12
    wait = -np.log1p(-ticket) / frequency
    before = advance_statistical_ions(
        deepcopy(state), ions, wait * (1 - 1e-7), device=device
    )
    after = advance_statistical_ions(
        state, ions, wait * (1 + 1e-7), device=device
    )
    np.testing.assert_array_equal(before.attached, [[0, 0]])
    np.testing.assert_array_equal(after.attached, [[pool, 0]])
    np.testing.assert_array_equal(before.inventory.counts, [[pool, 0, 0]])
    np.testing.assert_array_equal(after.inventory.counts, [[0, 0, 0]])
    assert _charge_summary(state.particles) == {0: 2.5 - pool, 1: pool}


def test_growth_between_ion_steps(device):
    """Only the aerosol grows while free ions remain in their own pools."""
    from particula.dynamics import CondensationIsothermal, MassCondensation
    from particula.particles.activity_strategies import ActivityIdealMolar
    from particula.particles.tests.statistical_capability_matrix_test import (
        _make_condensation_strategy,
    )

    state = _parcel(count=2)
    initial = _inventory(state, [1, 0, 2])
    result = advance_statistical_ions(state, initial, 100, device=device)
    strategy = _make_condensation_strategy(CondensationIsothermal)
    strategy.activity_strategy = ActivityIdealMolar(
        np.array([0.12, 0.150, 0.090, 0.01801528])
    )
    process = MassCondensation(strategy, statistical_water_index=3)
    inventory = state.particles.species_mass_inventory.copy()
    if device == "numpy":
        process.execute(state, 1e-5)
    else:
        with process.prepare(state, time_step=1e-5, device=device) as owner:
            owner.step()
            state = owner.snapshot()
    assert state.particles.species_mass_inventory[0, 0] > inventory[0, 0]
    np.testing.assert_allclose(
        state.particles.species_mass_inventory[:, 1:],
        inventory[:, 1:],
        rtol=1e-13,
        atol=0,
    )
    final = advance_statistical_ions(
        state, result.inventory, 1, cleanup=True, device=device
    )
    np.testing.assert_array_equal(final.exported, [2])
    assert _charge_summary(state.particles) == {0: 1, 1: 1}


def test_invalid_environment_and_pool_identity():
    """No unsupported forcing or material mapping may silently change rates."""
    state = _parcel()
    ions = _inventory(state, [0, 0, 0])
    with pytest.raises(ValueError, match="distinct"):
        StatisticalIonInventory.from_particles(state.particles, 1, 1)
    state.environment.temperature[:] = 298.0
    with pytest.raises(ValueError, match="LF2013"):
        advance_statistical_ions(state, ions, 1)
    state.particles.species = state.particles.species[::-1]
    with pytest.raises(ValueError, match="original boxes"):
        advance_statistical_ions(state, ions, 1)


def test_small_remaining_ion_count_is_preserved(device):
    """A genuine fractional remainder survives recombination and cleanup."""
    state = _parcel(count=0)
    remainder = 2.0**-42
    ions = _inventory(state, [1 + remainder, 1, 0])
    result = advance_statistical_ions(
        state, ions, 100, cleanup=True, device=device
    )
    np.testing.assert_array_equal(result.inventory.counts, [[remainder, 0, 0]])
    np.testing.assert_array_equal(result.exported, [1])


@pytest.mark.parametrize("algorithm_mode", ["reference", "optimized"])
def test_unrepresentable_fractional_ion_transfer(device, algorithm_mode):
    """Reject a final fractional pair that cannot be credited accurately."""
    state = _parcel(count=0)
    amount = 2.721160240248821e-6
    neutral = 11.99999727883976
    assert abs((neutral + amount) - neutral - amount) > amount * 1e-10
    ions = _inventory(state, [amount, amount, neutral])
    with pytest.raises(ValueError, match="ion .*transfer"):
        advance_statistical_ions(
            state, ions, 1e9, device=device, algorithm_mode=algorithm_mode
        )
    np.testing.assert_array_equal(ions.counts, [[amount, amount, neutral]])


def test_recombination_roundoff_is_depleted(device):
    """A one-ULP difference must not leave a reactive free monomer."""
    state = _parcel(count=0)
    ions = _inventory(state, [np.nextafter(1.0, 2.0), 1, 0])
    result = advance_statistical_ions(state, ions, 100, device=device)
    np.testing.assert_array_equal(result.inventory.counts, [[0, 0, 1]])
    np.testing.assert_array_equal(result.recombined, [1])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"], indirect=True)
def test_last_ion_attachment_zero_duration_and_reactivation_match_reference(
    device,
):
    """Optimized LF2013 matches reference on empty pools and zero duration."""

    def make_3nm(charge):
        state = _parcel()
        source = ParticleData(
            masses=np.array(
                [[[1000.0 * 4.0 * np.pi / 3.0 * (3e-9) ** 3, 0.0, 0.0]]]
            ),
            population=np.ones((1, 1)),
            charge=np.full((1, 1), float(charge)),
            density=np.full(3, 1000.0),
            volume=np.array([1e-12]),
            distribution_type="particle_resolved",
        )
        state.particles = StatisticalParticleData.from_resolved(
            source,
            species=("core", "positive", "negative"),
            capacity=1,
            buffer_capacity=0,
            max_subgroups_per_row=16,
            attempts=0,
        )
        return state

    # Final positive ion attachment: daughter (+1 at 3 nm) is outside fit,
    # but positive pool is now empty so no further lookup is needed.
    s_ref, s_opt = make_3nm(0), make_3nm(0)
    r_ref = advance_statistical_ions(
        s_ref,
        _inventory(s_ref, [1, 0, 0]),
        1e5,
        device=device,
        algorithm_mode="reference",
        omitted="reject",
    )
    r_opt = advance_statistical_ions(
        s_opt,
        _inventory(s_opt, [1, 0, 0]),
        1e5,
        device=device,
        algorithm_mode="optimized",
        omitted="reject",
    )
    np.testing.assert_array_equal(
        r_opt.inventory.counts, r_ref.inventory.counts
    )
    np.testing.assert_array_equal(r_opt.attached, r_ref.attached)
    np.testing.assert_array_equal(r_opt.attached, [[1.0, 0.0]])

    # Zero-duration no-op must not eagerly reject a +1 3 nm particle.
    z_ref_state, z_opt_state = make_3nm(1), make_3nm(1)
    z_ref = advance_statistical_ions(
        z_ref_state,
        _inventory(z_ref_state, [1, 0, 0]),
        0.0,
        device=device,
        algorithm_mode="reference",
        omitted="reject",
    )
    z_opt = advance_statistical_ions(
        z_opt_state,
        _inventory(z_opt_state, [1, 0, 0]),
        0.0,
        device=device,
        algorithm_mode="optimized",
        omitted="reject",
    )
    np.testing.assert_array_equal(
        z_opt.inventory.counts, z_ref.inventory.counts
    )
    np.testing.assert_array_equal(z_opt.attached, [[0.0, 0.0]])

    # Production from empty pools and reactivation after depleting pool 0.
    for initial_pools in ([0, 0, 0], [1, 0, 0]):
        base = _parcel(count=10.0)
        prod = 20.0 / float(base.particles.volume[0]) / 10.0
        p_ref = advance_statistical_ions(
            deepcopy(base),
            _inventory(base, initial_pools),
            10.0,
            production_rate=prod,
            device=device,
            algorithm_mode="reference",
        )
        p_opt = advance_statistical_ions(
            deepcopy(base),
            _inventory(base, initial_pools),
            10.0,
            production_rate=prod,
            device=device,
            algorithm_mode="optimized",
        )
        np.testing.assert_array_equal(
            p_opt.inventory.counts, p_ref.inventory.counts
        )
        np.testing.assert_array_equal(p_opt.attached, p_ref.attached)


def test_observed_competing_hazards():
    """A fit affects the waiting time even when the interval ends first."""
    from particula import citations

    state = _parcel()
    ions = _inventory(state, [1, 0, 0])
    with citations.collect() as run:
        result = advance_statistical_ions(state, ions, 1e-20)
    assert not np.any(result.attached)
    assert set(run.cite().snapshots()[0].data()["observed"]) == {
        "ion.attachment.lf2013.centered",
        "ion.population.direct",
    }
    with citations.collect() as rejected:
        advance_statistical_ions(state, ions, 0)
        with pytest.raises(RuntimeError, match="budget"):
            advance_statistical_ions(
                state, ions, 1, production_rate=100e12, max_events=1
            )
    assert not rejected.cite().snapshots()


def test_observed_population_without_attachment(tmp_path):
    """Source and recombination compete without any aerosol target."""
    from particula import citations

    state = _parcel(count=0)
    ions = _inventory(state, [1, 1, 0])
    with citations.collect() as run:
        advance_statistical_ions(state, ions, 1e-20, production_rate=1e12)
    assert set(run.cite().snapshots()[0].data()["observed"]) == {
        "ion.population.production",
        "ion.population.recombination",
        "ion.population.direct",
    }
    path = tmp_path / "population.bib"
    run.cite().export(path, format="bibtex")
    text = path.read_text(encoding="ascii")
    assert "Gillespie1977Exact" in text
    assert "ZaunerWieczorek2022Recombination" in text


@pytest.mark.parametrize("policy", ["lower", "upper"])
def test_observed_omitted_hazard(policy):
    """A positive upper bound can set a clock without using the fit."""
    from particula import citations

    state = _parcel(charge=(20,))
    ions = _inventory(state, [1, 0, 0])
    with citations.collect() as run:
        advance_statistical_ions(state, ions, 1e-20, omitted=policy)
    expected = {"ion.attachment.bound"}
    if policy == "upper":
        expected.add("ion.population.direct")
    assert set(run.cite().snapshots()[0].data()["observed"]) == expected
    assert "LopezYglesias2013Flux" not in run.cite().data()["works"]


def test_observed_race_ignores_hazards_lost_to_rounding():
    """Small positive channels have zero width after a dominant source."""
    from particula import citations

    state = _parcel()
    ions = _inventory(state, [1, 1, 0])
    with citations.collect() as run:
        result = advance_statistical_ions(
            state, ions, 1e-35, production_rate=1e30
        )
    assert not np.any(result.pairs)
    assert set(run.cite().snapshots()[0].data()["observed"]) == {
        "ion.population.production",
        "ion.population.direct",
    }


def test_observed_transfer_and_cleanup_require_direct_update():
    """An accepted direct update and a staged coupling have distinct scope."""
    from particula import citations
    from particula.execution.statistical_coupling import (
        StatisticalCoupling,
        StatisticalIonConfig,
    )

    state = _parcel()
    staged = deepcopy(state)
    ions = _inventory(state, [1, 0, 1])
    with citations.collect() as direct:
        result = advance_statistical_ions(state, ions, 10000, cleanup=True)
    np.testing.assert_array_equal(result.attached, [[1, 0]])
    np.testing.assert_array_equal(result.exported, [1])
    assert set(direct.cite().snapshots()[0].data()["observed"]) == {
        "ion.attachment.lf2013.centered",
        "ion.population.direct",
        "ion.population.transfer",
        "ion.population.cleanup",
    }

    coupling = StatisticalCoupling(ions, StatisticalIonConfig(cleanup=True))
    with citations.collect() as candidate:
        updated = coupling.advance(staged, (), None, 10000, 0.0)
    np.testing.assert_array_equal(updated.ions.counts, result.inventory.counts)
    assert not candidate.cite().snapshots()


def test_observed_ion_device_exclusion():
    """Warp on the CPU executes a fit without a NumPy observation."""
    from particula import citations

    state = _parcel()
    ions = _inventory(state, [1, 0, 0])
    with citations.collect() as run:
        result = advance_statistical_ions(state, ions, 10000, device="cpu")
    np.testing.assert_array_equal(result.attached, [[1, 0]])
    assert not run.cite().snapshots()


def test_fit_rounded_out_by_later_bound():
    """An intermediate increment alone does not establish use of a fit."""
    from particula.dynamics.ions.statistical import _record_race

    # Production, recombination, then two cohorts with two polarities.
    # The second cohort's bound rounds the total back to exactly 2**53.
    rates = np.array([2**52 + 1, 0, 1, 0, 2**52 - 1, 0], dtype=float)
    prefix = np.cumsum(rates)
    fitted = np.array([[True, False], [False, False]])
    assert prefix[2] > prefix[1] and prefix[-1] == 2**53
    uses = set()
    _record_race(uses, rates, prefix, fitted)
    assert "ion.attachment.lf2013.centered" not in uses
    # With equal totals, a draw that switches channels still uses the fit.
    ticket = (0.5 + 2**-53) * prefix[-1]
    _record_race(uses, rates, prefix, fitted, ticket=ticket)
    assert "ion.attachment.lf2013.centered" in uses


def test_dominant_fit_erases_source_and_recombination():
    """The source and recombination vanish when the fit enters the sum."""
    from particula import citations

    state = _parcel(count=1e18)
    ions = _inventory(state, [1, 1, 0])
    with citations.collect() as run:
        advance_statistical_ions(state, ions, 1e-35, production_rate=1e12)
    assert set(run.cite().snapshots()[0].data()["observed"]) == {
        "ion.attachment.lf2013.centered",
        "ion.population.direct",
    }
