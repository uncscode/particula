"""Native coagulation stepping, weighted inventories and mutation boundaries."""

from copy import deepcopy
from fractions import Fraction

import numpy as np
import numpy.testing as npt
import pytest
from particula.dynamics import (
    CombineCoagulationStrategy,
    TurbulentShearCoagulationStrategy,
    get_turbulent_shear_kernel_st1956_via_system_state,
)
from particula.dynamics.coagulation.coagulation_strategy import _native_step
from particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc import (
    _get_binned_kernel_data_from_particle_data,
    _get_particle_resolved_kernel_radius_data,
)
from particula.dynamics.coagulation.coagulation_strategy.tests.native_rates_test import (
    CHARGED,
    MECHANISMS,
    _particle,
    _reference,
    _strategy,
)
from particula.dynamics.coagulation.particle_resolved_step import (
    particle_resolved_method,
)
from particula.particles import (
    ParticleData,
    create_lognormal_binned_particle_data,
    create_resolved_particle_data,
)


def _state(particle):
    return {
        name: (getattr(particle, name), getattr(particle, name).copy())
        for name in ("masses", "population", "charge", "density", "volume")
    }


def _unchanged(particle, state):
    for name, (original, values) in state.items():
        assert getattr(particle, name) is original
        npt.assert_array_equal(original, values)


def _inventory(particle):
    # Deliberately independent of ParticleData's inventory/density helpers.
    count = particle.population[0]
    species = np.sum(particle.masses[0] * count[:, None], axis=0)
    charge = np.dot(particle.charge[0], count)
    return species, charge


@pytest.mark.parametrize("volume", [0.25, 1.0, 4.0])
@pytest.mark.parametrize("weight", [0.25, 1.0, 4.0])
@pytest.mark.parametrize("name", MECHANISMS)
def test_resolved_merge_weights_volume_charge_and_identity(
    monkeypatch, volume, weight, name
):
    """Resolved merge weights volume charge and identity."""
    particle = _particle("particle_resolved", volume)
    particle.population[:] = weight
    particle.population[0, 1] = 0  # Positive material but inactive slot.
    particle.masses[0, 0, 1] = 0  # Valid zero-material composition.
    state = _state(particle)
    mass_before, charge_before = _inventory(particle)
    strategy = _strategy(name, "particle_resolved")
    rng_before = deepcopy(strategy.random_generator.bit_generator.state)

    def select(**kwargs):
        assert kwargs["volume"] == volume
        assert kwargs["time_step"] == 3.0 * weight
        assert kwargs["random_generator"] is strategy.random_generator
        npt.assert_allclose(
            kwargs["particle_radius"], particle.radii[0, [0, 2, 3]]
        )
        return np.array([[0, 2], [1, 2]], dtype=np.int64)

    monkeypatch.setattr(
        particle_resolved_method,
        "get_particle_resolved_coagulation_step",
        select,
    )
    assert strategy.step(particle, 298.15, 101325.0, 3.0) is particle
    mass_after, charge_after = _inventory(particle)
    npt.assert_allclose(mass_after, mass_before, rtol=2e-15, atol=0)
    assert charge_after == charge_before
    npt.assert_array_equal(particle.population, [[0, 0, 0, weight]])
    npt.assert_allclose(
        particle.masses[0, 3],
        np.sum(state["masses"][1][0, [0, 2, 3]], axis=0),
        rtol=2e-15,
        atol=0,
    )
    npt.assert_array_equal(particle.masses[0, 1], state["masses"][1][0, 1])
    for key, (original, values) in state.items():
        assert getattr(particle, key) is original
        if key in ("density", "volume"):
            npt.assert_array_equal(original, values)
    assert strategy.random_generator.bit_generator.state == rng_before


@pytest.mark.parametrize("volume", [0.25, 1.0, 4.0])
def test_binning_preserves_species_counts_and_zero_material(volume):
    """Binning preserves species counts and zero material."""
    particle = _particle("particle_resolved", volume)
    particle.masses[0, :, 1] = 0
    particle.population[0, 1] = 0
    before = _state(particle)
    edges = np.array([1e-10, 1e-5])
    result = _get_binned_kernel_data_from_particle_data(particle, edges)
    assert result.distribution_type == "particle_resolved"
    assert result.masses.shape == (1, 1, 2)
    npt.assert_array_equal(result.volume, [volume])
    npt.assert_allclose(
        _inventory(result)[0], _inventory(particle)[0], rtol=2e-15
    )
    assert result.concentration.sum() == particle.population.sum()
    assert result.charge[0, 0] == np.median(particle.charge[0, [0, 2, 3]])
    npt.assert_array_equal(result.masses[0, :, 1], 0)
    _unchanged(particle, before)
    for name in before:
        assert not np.shares_memory(
            getattr(result, name), getattr(particle, name)
        )


@pytest.mark.parametrize("name", MECHANISMS)
@pytest.mark.parametrize("duration", [0.0, 1.0])
def test_unequal_weights_reject_before_selection(monkeypatch, name, duration):
    """Unequal weights reject before selection."""
    particle = _particle("particle_resolved", 0.25)
    strategy = _strategy(name, "particle_resolved")
    state, rng = (
        _state(particle),
        deepcopy(strategy.random_generator.bit_generator.state),
    )

    def forbidden(**kwargs):
        pytest.fail("unsupported weights must reject before drawing")

    monkeypatch.setattr(
        particle_resolved_method,
        "get_particle_resolved_coagulation_step",
        forbidden,
    )
    with pytest.raises(ValueError, match="equal positive"):
        strategy.step(particle, 298.15, 101325.0, duration)
    _unchanged(particle, state)
    assert strategy.random_generator.bit_generator.state == rng


@pytest.mark.parametrize(
    "kind", ["discrete", "continuous_pdf", "particle_resolved"]
)
@pytest.mark.parametrize(
    "field", ["masses", "population", "charge", "density", "volume"]
)
def test_mutated_physical_state_rejects_before_writes(kind, field):
    """Mutated physical state rejects before writes."""
    particle = _particle(kind)
    particle.population[:] = 1
    getattr(particle, field).flat[0] = np.nan
    state = _state(particle)
    with pytest.raises(ValueError):
        _strategy("brownian", kind).step(particle, 298.15, 101325.0, 0)
    _unchanged(particle, state)


@pytest.mark.parametrize(
    "kind", ["discrete", "continuous_pdf", "particle_resolved"]
)
@pytest.mark.parametrize("duration", [-1, np.nan, np.inf, True, np.array(1.0)])
def test_bad_time_rejects_even_zero_population(kind, duration):
    """Bad time rejects even zero population."""
    particle = _particle(kind)
    particle.population[:] = 0
    state = _state(particle)
    with pytest.raises(ValueError, match="time_step"):
        _strategy("brownian", kind).step(particle, 298.15, 101325.0, duration)
    _unchanged(particle, state)


@pytest.mark.parametrize("size", [0, 1, 4])
def test_empty_or_single_active_is_rng_preserving(monkeypatch, size):
    """Empty or single active is rng preserving."""
    particle = _particle("particle_resolved", 4.0)
    particle.masses = particle.masses[:, :size].copy()
    particle.population = particle.population[:, :size].copy()
    particle.charge = particle.charge[:, :size].copy()
    particle.population[:] = 0
    if size == 1:
        particle.population[:] = 4
    state = _state(particle)
    strategy = _strategy("brownian", "particle_resolved")
    rng = deepcopy(strategy.random_generator.bit_generator.state)
    assert strategy.step(particle, 298.15, 101325.0, 1.0) is particle
    _unchanged(particle, state)
    assert strategy.random_generator.bit_generator.state == rng


@pytest.mark.parametrize("bad", [True, 1, 0, -1, 2.5, np.nan])
def test_invalid_bin_count_preflight(bad):
    """Invalid bin count preflight."""
    particle = _particle("particle_resolved")
    particle.population[:] = 0
    strategy = _strategy("brownian", "particle_resolved")
    strategy.particle_resolved_bins_number = bad
    with pytest.raises(ValueError, match="total_bins"):
        strategy.step(particle, 298.15, 101325.0, 0)


@pytest.mark.parametrize(
    "edges", [[1e-7], [2e-7, 1e-7], [1e-7, np.inf], [0, 1], [[1, 2]]]
)
def test_invalid_edges_reject(edges):
    """Invalid edges reject."""
    particle = _particle("particle_resolved")
    with pytest.raises(ValueError, match="edges"):
        _get_particle_resolved_kernel_radius_data(particle, np.asarray(edges))


def test_edges_do_not_silently_drop_active_particles():
    """Edges do not silently drop active particles."""
    particle = _particle("particle_resolved")
    with pytest.raises(ValueError, match="cover every active"):
        _get_binned_kernel_data_from_particle_data(
            particle, np.array([1e-12, 1e-11])
        )


@pytest.mark.parametrize(
    "kind", ["discrete", "continuous_pdf", "particle_resolved"]
)
def test_readonly_writer_and_protected_alias_reject(kind):
    """Readonly writer and protected alias reject."""
    particle = _particle(kind)
    particle.population[:] = 1
    strategy = _strategy("brownian", kind)
    particle.population.flags.writeable = False
    with pytest.raises(ValueError, match="writable"):
        strategy.step(particle, 298.15, 101325.0, 0)
    particle.population.flags.writeable = True
    particle.charge = particle.population.view()
    state = _state(particle)
    with pytest.raises(ValueError, match="alias"):
        strategy.step(particle, 298.15, 101325.0, 0)
    _unchanged(particle, state)


@pytest.mark.parametrize(
    "pairs",
    [
        np.array([[0, 9]]),
        np.array([[-1, 2]]),
        np.array([[0.0, 2.0]]),
        np.array([0, 2]),
        np.array([[0, 2], [0, 3]]),
        np.array([[0, 1], [1, 2]]),
    ],
)
def test_invalid_selection_rejects_without_particle_writes(monkeypatch, pairs):
    """Invalid selection rejects without particle writes."""
    particle = _particle("particle_resolved")
    particle.population[:] = 1
    state = _state(particle)
    monkeypatch.setattr(
        particle_resolved_method,
        "get_particle_resolved_coagulation_step",
        lambda **kwargs: pairs,
    )
    with pytest.raises(ValueError, match="selector"):
        _strategy("brownian", "particle_resolved").step(
            particle, 298.15, 101325.0, 1
        )
    _unchanged(particle, state)


def test_self_root_is_noop_and_duplicate_recipients_conserve():
    """Self root is noop and duplicate recipients conserve."""
    particle = _particle("particle_resolved")
    particle.population[:] = 4
    inventory = _inventory(particle)
    _native_step._merge(
        particle, np.arange(4), np.array([[0, 2], [1, 2], [2, 2]])
    )
    npt.assert_allclose(_inventory(particle)[0], inventory[0], rtol=2e-15)
    assert _inventory(particle)[1] == inventory[1]
    assert particle.population[0, 2] == 4


@pytest.mark.parametrize("kind", ["discrete", "continuous_pdf"])
@pytest.mark.parametrize("volume", [0.25, 1.0, 4.0])
def test_density_step_equals_existing_rate_times_duration(kind, volume):
    """Density step equals existing rate times duration."""
    particle = _particle(kind)
    strategy = _strategy("brownian", kind)
    control = particle.copy()
    particle.population *= volume
    particle.volume[:] = volume
    before = _state(particle)
    duration = 1e-3
    rate = strategy.net_rate(control, 298.15, 101325.0)
    expected_density = control.population + rate[None, :] * duration
    assert strategy.step(particle, 298.15, 101325.0, duration) is particle
    npt.assert_array_equal(particle.population, expected_density * volume)
    for name in ("masses", "charge", "density", "volume"):
        npt.assert_array_equal(getattr(particle, name), before[name][1])


@pytest.mark.parametrize("kind", ["discrete", "continuous_pdf"])
def test_negative_density_proposal_rejects_without_clipping(kind, monkeypatch):
    """Negative density proposal rejects without clipping."""
    particle = _particle(kind)
    state = _state(particle)
    strategy = _strategy("brownian", kind)
    monkeypatch.setattr(
        strategy, "net_rate", lambda *args: -2 * particle.population[0]
    )
    with pytest.raises(ValueError, match="smaller finite"):
        strategy.step(particle, 298.15, 101325.0, 1)
    _unchanged(particle, state)


@pytest.mark.parametrize("name", list(CHARGED))
@pytest.mark.parametrize("volume", [0.25, 1.0, 4.0])
@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_direct_callback_uses_original_active_material(
    monkeypatch, name, volume, mode
):
    """Check both attractive and neutral pairs across an inactive slot."""
    particle = _particle("particle_resolved", volume)
    particle.population[:] = 2
    particle.population[0, 1] = 0
    # At these radii +1 and -4 elementary charges distinguish all five laws.
    particle.charge[0, 2] = -4.0
    strategy = _strategy(name, "particle_resolved")
    strategy.use_direct_kernel = True
    expected = strategy.kernel(
        particle, 298.15, 101325.0, algorithm_mode="reference"
    )[0, [2, 3]]

    def select(**kwargs):
        result = kwargs["kernel_index_func"](np.array([0, 0]), np.array([1, 2]))
        npt.assert_allclose(result, expected, rtol=2e-14, atol=0)
        return np.empty((0, 2), dtype=np.int64)

    monkeypatch.setattr(
        particle_resolved_method,
        "get_particle_resolved_coagulation_step",
        select,
    )
    strategy.step(particle, 298.15, 101325.0, 1, algorithm_mode=mode)


@pytest.mark.parametrize("name", MECHANISMS)
@pytest.mark.parametrize("volume", [0.25, 1.0, 4.0])
def test_real_selector_conserves_species_and_charge(name, volume):
    """Real selector conserves species and charge."""
    particle = _particle("particle_resolved", volume)
    particle.population[:] = 2
    strategy = _strategy(name, "particle_resolved")
    strategy.use_direct_kernel = name in CHARGED
    strategy.random_generator = np.random.default_rng(123)
    inventory = _inventory(particle)
    # Resolve the same interval within both selectors' work limits,
    # including the strong Gatti rates at the smallest volume.
    steps = 256 if name in CHARGED else 32
    for _ in range(steps):
        strategy.step(particle, 298.15, 101325.0, 1e16 / steps)
        if np.count_nonzero(particle.population) < 2:
            break
    if name in CHARGED:
        assert np.count_nonzero(particle.population) < 4
    npt.assert_allclose(_inventory(particle)[0], inventory[0], rtol=2e-15)
    npt.assert_allclose(_inventory(particle)[1], inventory[1], rtol=2e-15)
    assert np.all(particle.population >= 0)


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_direct_adjacent_radii_on_automatic_grid(mode):
    """Different 53 nm compositions can give identical occupied-bin means."""
    density = np.array([1200.0, 1800.0])
    fraction = np.array([0.01, 0.07, 0.45])
    masses = (
        np.column_stack((fraction, 1 - fraction))
        * density
        * (4 * np.pi / 3)
        * (53 * 1e-9) ** 3
    )
    particle = create_resolved_particle_data(
        masses=masses,
        density=density,
        charge=[-2, -2, 1],
        population=1e10,
        volume=0.25,
    )
    strategy = _strategy("dyachkov", "particle_resolved")
    strategy.use_direct_kernel = True
    strategy.random_generator = np.random.default_rng(17)
    before = _state(particle)
    rng = strategy.random_generator.bit_generator.state
    strategy.step(particle, 298.15, 101325.0, 0.0, algorithm_mode=mode)
    _unchanged(particle, before)
    assert strategy.random_generator.bit_generator.state == rng

    species, signed = _inventory(particle)
    strategy.step(particle, 298.15, 101325.0, 1000.0, algorithm_mode=mode)
    assert strategy.random_generator.bit_generator.state != rng
    assert np.count_nonzero(particle.population) == 2
    after, charge = _inventory(particle)
    npt.assert_allclose(after, species, rtol=2e-15, atol=0)
    assert charge == signed


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize("reverse", [False, True])
def test_direct_rounded_means_keep_trial_budget(monkeypatch, mode, reverse):
    """Two sorted means define one trial group, even when they coincide."""
    particle = create_resolved_particle_data(
        masses=np.array([[1e-18], [1e-18 * (1 + 1e-14)]] * 2),
        density=[1500.0],
        charge=[-2, 1, -6, 1],
        population=1e10,
        volume=0.25,
    )
    strategy = _strategy("dyachkov", "particle_resolved")
    strategy.use_direct_kernel = True
    strategy.random_generator = np.random.default_rng(9)
    edge = particle.radii[0, 1]
    strategy.particle_resolved_radius = np.array([1e-9, edge, 1e-6])
    original = _native_step.binned_kernel_data

    def rounded(material, edges):
        # Force the rounding case independently of platform cube roots.
        binned = original(material, edges)
        binned.masses[0] = material.masses[0, [1, 0 if reverse else 1]]
        return binned

    rates = _reference("dyachkov", particle)
    maximum = np.max(np.triu(rates, 1))
    scale = 0.25 / (1e10 * maximum)
    # Replay the increasing-means case. Six distinct pairs at 6.5 times
    # the unit scale need 39 trials, just inside the 40-trial cap.
    expected = particle.copy()
    control = deepcopy(strategy)
    control.step(expected, 298.15, 101325.0, 6.5 * scale, algorithm_mode=mode)

    monkeypatch.setattr(_native_step, "binned_kernel_data", rounded)
    before = _state(particle)
    rng = strategy.random_generator.bit_generator.state
    # The true maximum needs 42 trials here. Median charges would pass.
    with pytest.raises(ValueError, match="direct resolved.*smaller timestep"):
        strategy.step(
            particle, 298.15, 101325.0, 7 * scale, algorithm_mode=mode
        )
    _unchanged(particle, before)
    assert strategy.random_generator.bit_generator.state == rng

    strategy.step(particle, 298.15, 101325.0, 6.5 * scale, algorithm_mode=mode)
    npt.assert_array_equal(particle.population, expected.population)
    npt.assert_array_equal(particle.charge, expected.charge)
    npt.assert_array_equal(particle.masses, expected.masses)
    assert (
        strategy.random_generator.bit_generator.state
        == control.random_generator.bit_generator.state
    )


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_direct_tied_interior_nodes_skip_empty_interval(monkeypatch, mode):
    """Bound the occupied intervals on both sides of a repeated node."""
    particle = create_resolved_particle_data(
        masses=1e-18 * np.array([[1], [2], [2 + 1e-14], [4]]),
        density=[1500.0],
        charge=[-2, -6, 1, 1],
        volume=0.25,
    )
    strategy = _strategy("dyachkov", "particle_resolved")
    strategy.use_direct_kernel = True
    strategy.particle_resolved_radius = np.r_[particle.radii[0], 1e-6]
    original = _native_step.binned_kernel_data
    scan = particle_resolved_method._direct_bounds
    rates = _reference("dyachkov", particle)
    observed = {}

    def tied(material, edges):
        binned = original(material, edges)
        binned.masses[0, 2] = binned.masses[0, 1]
        return binned

    def record_bounds(*args):
        bounds = scan(*args)
        observed.update(bounds)
        return bounds

    monkeypatch.setattr(_native_step, "binned_kernel_data", tied)
    monkeypatch.setattr(
        particle_resolved_method, "_direct_bounds", record_bounds
    )
    strategy.step(particle, 298.15, 101325.0, 1.0, algorithm_mode=mode)
    # The first interval includes the tied radius. The second is empty.
    assert set(observed) == {(0, 0), (0, 2), (2, 2)}
    npt.assert_allclose(
        [observed[0, 0], observed[0, 2], observed[2, 2]],
        [rates[0, 1], rates[:2, 2:].max(), rates[2, 3]],
        rtol=2e-14,
        atol=0,
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_rounded_means_keep_their_charge_bin_rates(monkeypatch, reverse):
    """Tied or reversed mean radii must not reject or swap kernel rows."""
    particle = create_resolved_particle_data(
        masses=np.array([[1e-18], [1e-18 * (1 + 1e-14)]]),
        density=[1500.0],
        volume=1e-12,
    )
    particle.charge[0] = [-6.0, 1.0]
    strategy = _strategy("dyachkov", "particle_resolved")
    active = particle.radii[0]
    strategy.particle_resolved_radius = np.array([1e-9, active[1], 1e-6])
    original = _native_step.binned_kernel_data

    def rounded(material, edges):
        # Simulate roundoff in a multispecies mean without depending on
        # platform-specific cube root rounding at the shared edge.
        binned = original(material, edges)
        binned.masses[0] = material.masses[0, [1, 0 if reverse else 1]]
        return binned

    def select(**kwargs):
        npt.assert_array_equal(kwargs["kernel_radius"], active)
        rates = kwargs["kernel"]
        assert rates[0, 0] < 1e-6 * rates[1, 1]
        return np.empty((0, 2), dtype=np.int64)

    monkeypatch.setattr(_native_step, "binned_kernel_data", rounded)
    monkeypatch.setattr(
        particle_resolved_method,
        "get_particle_resolved_coagulation_step",
        select,
    )
    strategy.step(particle, 298.15, 101325.0, 10.0)


def test_rounded_representative_cannot_duplicate_adjacent_charge_boundary():
    """A mean rounded up to the next bin must stay on its own side."""
    edge = 50e-9
    left = np.nextafter(edge, 0.0)
    grid, rates = _native_step._cover_active_radii(
        radii=np.array([edge, 52e-9]),
        kernel=np.array([[0.0, 1.0], [1.0, 0.0]]),
        active_radii=np.array([left, edge, 54e-9]),
        edges=np.array([1e-9, edge, 60e-9]),
        charge=np.array([-6.0, 1.0]),
    )
    npt.assert_array_equal(grid, [left, edge, 52e-9, 54e-9])
    npt.assert_array_equal(rates[0], [0.0, 1.0, 1.0, 1.0])
    npt.assert_array_equal(rates[1:, 1:], 0.0)


def test_end_bins_preserve_suppressed_like_charge_rates():
    """Extend an attractive cross rate without creating same-sign collisions."""
    radii = np.array([5e-9, 50e-9])
    cross = 2e-13
    kernel = np.array([[0.0, cross], [cross, 0.0]])
    grid, rates = _native_step._cover_active_radii(
        radii,
        kernel,
        np.array([51e-9, 4e-9, 49e-9, 6e-9]),
        np.array([1e-9, 10e-9, 40e-9, 60e-9]),
    )
    npt.assert_array_equal(grid, [4e-9, 5e-9, 6e-9, 49e-9, 50e-9, 51e-9])
    npt.assert_array_equal(rates[:3, :3], 0.0)
    npt.assert_array_equal(rates[3:, 3:], 0.0)
    npt.assert_array_equal(rates[:3, 3:], cross)
    npt.assert_array_equal(rates[3:, :3], cross)


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize("adjacent", [False, True])
def test_separated_ions_do_not_induce_like_charge_mergers(mode, adjacent):
    """A narrow spread in each mode must not mix ion and aerosol rates."""
    radius = np.repeat([50e-9, 5e-9], [100, 6])
    radius *= np.exp(0.02 * np.random.default_rng(1).standard_normal(106))
    initial = create_resolved_particle_data(
        masses=(4 / 3 * np.pi * radius**3 * 1500.0)[:, None],
        density=[1500.0],
        volume=1e-12,
    )
    initial.charge[0, :100] = -6
    initial.charge[0, 100:] = 1
    strategy = _strategy("dyachkov", "particle_resolved")
    if adjacent:
        strategy.particle_resolved_radius = np.array([1e-9, 10e-9, 60e-9])
    # The unbinned rate predicts fewer than 3e-9 aerosol-aerosol
    # encounters per step, but several ion captures.
    captures = 0.0
    for seed in range(10):
        particle = deepcopy(initial)
        strategy.random_generator = np.random.default_rng(seed)
        strategy.step(particle, 298.15, 101325.0, 0.05, algorithm_mode=mode)
        assert particle.population[0, :100].sum() == 100
        captures += particle.charge[0, :100].sum() + 600
        assert _inventory(particle)[1] == -594
    assert captures > 0


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize("case", ["default", "one_bin", "bimodal"])
def test_narrow_population_tracks_distinct_pair_rate(mode, case):
    """Check the binned sampler against all unbinned Brownian pairs."""
    radius = 1e-7 * np.exp(0.02 * np.random.default_rng(1).standard_normal(500))
    if case == "bimodal":
        radius[:250] *= 0.1
        radius[250:] *= 2
    volume = 1e-8
    initial = create_resolved_particle_data(
        masses=(4 / 3 * np.pi * radius**3 * 1500.0)[:, None],
        density=[1500.0],
        volume=volume,
    )
    strategy = _strategy("brownian", "particle_resolved")
    if case == "one_bin":
        strategy.particle_resolved_radius = np.array([5e-8, 2e-7])
    kernel = strategy.kernel(
        initial, 283.0, 83000.0, algorithm_mode="reference"
    )
    # Each unordered pair contributes K_ij / V per second. Keep the step
    # short so reuse of a donor and population depletion are infrequent.
    expected = 10
    duration = expected * volume / np.triu(kernel, k=1).sum()
    collisions = []
    for seed in range(32):
        particle = deepcopy(initial)
        strategy.random_generator = np.random.default_rng(seed)
        strategy.step(particle, 283.0, 83000.0, duration, algorithm_mode=mode)
        collisions.append(radius.size - particle.population.sum())
        npt.assert_allclose(
            _inventory(particle)[0], _inventory(initial)[0], rtol=2e-15, atol=0
        )
    # Allow four Poisson standard errors across independent seeds.
    assert abs(np.mean(collisions) - expected) < 4 * np.sqrt(
        expected / len(collisions)
    )


@pytest.mark.parametrize("size", [4, 7, 10])
@pytest.mark.parametrize("weight", [0.1, 0.25, 1.0, 4.0])
def test_monodisperse_single_kernel_point_is_finite(size, weight):
    """Monodisperse single kernel point is finite."""
    particle = _particle("particle_resolved")
    particle.masses = np.repeat(particle.masses[:, :1], size, axis=1)
    particle.charge = np.zeros((1, size))
    particle.population = np.full((1, size), weight)
    strategy = _strategy("brownian", "particle_resolved")
    strategy.random_generator = np.random.default_rng(2)
    inventory = _inventory(particle)[0]
    before = _state(particle)
    rng_before = strategy.random_generator.bit_generator.state
    with pytest.raises(ValueError, match="smaller timestep"):
        strategy.step(particle, 298.15, 101325.0, 1e20)
    _unchanged(particle, before)
    assert strategy.random_generator.bit_generator.state == rng_before
    # Schedule one expected collision at the sole tabulated rate.
    rate = strategy.kernel(particle, 298.15, 101325.0)[0, 1]
    duration = particle.volume[0] / (weight * rate * (size * (size - 1) // 2))
    strategy.step(particle, 298.15, 101325.0, duration)
    npt.assert_allclose(_inventory(particle)[0], inventory, rtol=2e-15)
    assert np.count_nonzero(particle.population) < size


@pytest.mark.parametrize("volume", [0.25, 1.0, 4.0])
@pytest.mark.parametrize("weight", [0.25, 1.0, 4.0])
def test_normalized_selector_replay_preserves_existing_draws(volume, weight):
    """Same physical hazard yields identical draws on this NumPy backend."""
    first = _particle("particle_resolved", 1.0)
    second = _particle("particle_resolved", volume)
    first.concentration[:] = 1
    second.concentration[:] = weight
    left = _strategy("hard", "particle_resolved")
    right = _strategy("hard", "particle_resolved")
    left.use_direct_kernel = right.use_direct_kernel = True
    left.random_generator = np.random.default_rng(45)
    right.random_generator = np.random.default_rng(45)
    left.step(first, 298.15, 101325.0, 1e15)
    right.step(second, 298.15, 101325.0, 1e15 * volume / weight)
    npt.assert_array_equal(second.masses, first.masses)
    npt.assert_array_equal(second.charge, first.charge)
    npt.assert_array_equal(second.concentration, first.concentration * weight)
    assert (
        right.random_generator.bit_generator.state
        == left.random_generator.bit_generator.state
    )


@pytest.mark.parametrize("kind", ["discrete", "continuous_pdf"])
@pytest.mark.parametrize(
    "rate",
    [np.zeros(3), np.full(4, np.nan), np.full(4, 1j), np.ones(4, dtype=bool)],
)
def test_invalid_rate_proposals_are_atomic(monkeypatch, kind, rate):
    """Reject invalid custom rate outputs before any density publication."""
    particle = _particle(kind)
    state = _state(particle)
    strategy = _strategy("brownian", kind)
    monkeypatch.setattr(strategy, "net_rate", lambda *args: rate)
    with pytest.raises(ValueError, match="finite slot shape"):
        strategy.step(particle, 298.15, 101325.0, 1.0)
    _unchanged(particle, state)


@pytest.mark.parametrize("kind", ["discrete", "continuous_pdf"])
def test_uniform_composition_inventory_error_converges_with_grid(kind):
    """Bound retained quadrature error against gross transfer, not tiny dt.

    This fixture establishes uniform-composition convergence only. It does not
    establish conservation for size-dependent composition on the fixed grid.
    """
    errors = []
    for count in (128, 256, 512):
        radius = np.geomspace(1e-9, 1e-6, count)
        mass = 4 * np.pi / 3 * 1000 * radius**3
        pdf = (
            1e10
            * np.exp(-0.5 * (np.log(radius / 1e-7) / 0.35) ** 2)
            / (radius * 0.35 * np.sqrt(2 * np.pi))
        )
        density = (
            pdf
            if kind == "continuous_pdf"
            else pdf * np.diff(radius, append=2 * radius[-1] - radius[-2])
        )
        particle = ParticleData(
            masses=np.stack([0.4 * mass, 0.6 * mass], axis=1)[None],
            population=density[None],
            charge=np.zeros((1, count)),
            density=np.array([1000.0, 1000.0]),
            volume=np.ones(1),
            distribution_type=kind,
            radius_grid=radius if kind == "continuous_pdf" else None,
        )
        strategy = _strategy("brownian", kind)
        kernel = np.full((count, count), 1e-15)
        loss = strategy.loss_rate(particle, kernel)
        gain = strategy.gain_rate(particle, kernel)
        gross = particle.masses[0] * loss[:, None]
        defect = particle.masses[0] * (gain - loss)[:, None]
        if kind == "continuous_pdf":
            # Independent trapezoid inventory, without container helpers.
            widths = np.diff(radius)[:, None]
            gross_total = np.sum((gross[1:] + gross[:-1]) * widths / 2, axis=0)
            defect_total = np.sum(
                (defect[1:] + defect[:-1]) * widths / 2, axis=0
            )
        else:
            gross_total, defect_total = gross.sum(axis=0), defect.sum(axis=0)
        errors.append(np.abs(defect_total / gross_total))
    errors = np.array(errors)
    # Both measures converge quadratically for this well-resolved peak.
    assert np.all(errors[1:] < 0.3 * errors[:-1])
    assert np.all(errors[-1] < (5e-5 if kind == "discrete" else 3e-5))


def test_discrete_brownian_pair_budget_and_hourly_drift():
    """Separate width bias from initialization and upper-grid escape."""
    strategy = _strategy("brownian", "discrete")
    drift = []
    for count in (32, 64):
        radius = np.geomspace(2e-9, 500e-9, count)
        # Equal log-radius intervals, with negligible tails. Prescribe the
        # counts directly so this check is independent of PMF construction.
        weights = np.exp(-0.5 * (np.log(radius / 20e-9) / np.log(1.5)) ** 2)
        number = 1e12 * weights / weights.sum()
        volume = 4 * np.pi / 3 * radius**3
        particle = ParticleData(
            masses=(1000 * volume)[None, :, None],
            population=number[None].copy(),
            charge=np.zeros((1, count)),
            density=np.array([1000.0]),
            volume=np.ones(1),
            distribution_type="discrete",
        )
        kernel = strategy.kernel(particle, 298.15, 101325.0)
        pairs = 0.5 * kernel * np.outer(number, number)
        products = volume[:, None] + volume
        escaped = products > volume[-1]
        transfer = pairs * products
        assert transfer[escaped].sum() < 1e-9 * transfer.sum()
        loss = strategy.loss_rate(particle, kernel)
        gain = strategy.gain_rate(particle, kernel)
        npt.assert_allclose(loss @ volume, transfer.sum(), rtol=1e-14, atol=0)
        # One birth per retained collision, two parents removed per event.
        tolerance = 0.006 * (32 / count) ** 2
        npt.assert_allclose(
            gain @ volume, transfer[~escaped].sum(), rtol=tolerance, atol=0
        )
        npt.assert_allclose(
            (loss - gain).sum(),
            pairs.sum() + pairs[escaped].sum(),
            rtol=tolerance,
            atol=0,
        )

        # With fixed sizes and temperature, check that the upper tail
        # stays negligible in a nodal pair sum. This diagnostic treats
        # parents as point masses, unlike the spline gain integral.
        initial_volume = number @ volume
        escape_kernel = 0.5 * kernel * products * escaped
        escaped_volume = 0.0
        for _ in range(360):
            current = particle.population[0]
            escaped_volume += 10.0 * (current @ escape_kernel @ current)
            strategy.step(particle, 298.15, 101325.0, 10.0)
        assert escaped_volume < 1e-6 * initial_volume
        drift.append(abs(particle.population[0] @ volume / initial_volume - 1))
    assert drift[1] < 0.005
    assert drift[1] < 0.3 * drift[0]


@pytest.mark.parametrize("kind", ["discrete", "continuous_pdf"])
@pytest.mark.parametrize(
    "upper, volume, count",
    [(500e-9, 0.25, n) for n in (64, 128, 256, 512)]
    + [(60e-9, 4.0, 64), (85e-9, 0.25, 512)],
)
def test_brownian_balance_near_minimum_radius(kind, upper, volume, count):
    """Check one second against initial pair counts and additive volumes."""
    strategy = _strategy("brownian", kind)
    radius = np.geomspace(50e-9, upper, count)
    particle = create_lognormal_binned_particle_data(
        distribution_type=kind,
        radius_bins=radius,
        mode=[60e-9],
        geometric_standard_deviation=[1.25],
        number_concentration=[1e8],
        density=1000.0,
        volume=volume,
    )
    kernel = strategy.kernel(particle, 298.15, 101325.0)
    weights = particle.population[0] / volume
    if kind == "continuous_pdf":
        midpoints = (radius[1:] + radius[:-1]) / 2
        weights *= np.diff(np.r_[radius[0], midpoints, radius[-1]])
    pairs = 0.5 * kernel * np.outer(weights, weights)
    material = 4 * np.pi / 3 * radius**3
    products = material[:, None] + material
    escaped = products > material[-1]
    # In this nodal reference each collision costs one particle, plus
    # another if the product escapes. Spline gain approximates this
    # balance for well-resolved densities.
    expected_number = -pairs.sum() - pairs[escaped].sum()
    gross_mass = pairs * products * 1000.0 * volume
    expected_mass = -gross_mass[escaped].sum()
    number = particle.number_density[0]
    mass = particle.species_mass_inventory[0, 0]
    strategy.step(particle, 298.15, 101325.0, 1.0)
    delta_number = particle.number_density[0] - number
    delta_mass = particle.species_mass_inventory[0, 0] - mass

    if upper == 60e-9:
        assert escaped.all()
        npt.assert_array_equal(strategy.gain_rate(particle, kernel), 0)
        tolerance = 1e-8  # Subtraction of nearly equal inventories.
    elif upper == 85e-9:
        # Mixed escape exercises both represented births and lost products.
        assert 0.3 < pairs[escaped].sum() / pairs.sum() < 0.32
        tolerance = 5e-4
    else:
        assert gross_mass[escaped].sum() < 1e-16 * gross_mass.sum()
        # These bounds are specific to this grid and distribution.
        # PDF number error need not decrease at every refinement.
        # Appreciable first-bin counts still limit PMF convergence here.
        tolerance = (
            0.025 * (64 / count)
            if kind == "discrete"
            else 0.0005 * (64 / count) ** 2
        )
    assert abs(delta_number / expected_number - 1) < tolerance
    assert abs(delta_mass - expected_mass) < tolerance * gross_mass.sum()


@pytest.mark.parametrize("species", [1, 2])
@pytest.mark.parametrize("volume", [0.25, 1.0, 4.0])
def test_native_binning_retains_material_and_requested_grid(species, volume):
    """Ten positive edges and native material bins preserve weighted inventory."""
    particle = ParticleData(
        masses=np.arange(1, 3 * species + 1, dtype=np.float64).reshape(
            1, 3, species
        )
        * 1e-18,
        population=np.array([[1.0, 2.0, 3.0]]),
        charge=np.array([[0.0, 1.0, -1.0]]),
        density=np.full(species, 1000.0),
        volume=np.array([volume]),
        distribution_type="particle_resolved",
    )
    before = _state(particle)
    edges = _get_particle_resolved_kernel_radius_data(particle, total_bins=10)
    assert edges.shape == (10,)
    assert np.all(edges > 0)
    assert np.all(np.diff(edges) > 0)
    binned = _get_binned_kernel_data_from_particle_data(particle, edges)
    assert isinstance(binned, ParticleData)
    assert binned is not particle
    assert binned.distribution_type == "particle_resolved"
    assert binned.n_species == species
    assert np.all(binned.masses >= 0)
    assert np.all(np.isfinite(binned.masses))
    npt.assert_array_equal(binned.volume, particle.volume)
    npt.assert_allclose(
        np.sum(binned.masses[0] * binned.concentration[0, :, None], axis=0),
        np.sum(particle.masses[0] * particle.population[0, :, None], axis=0),
        rtol=2e-15,
        atol=0,
    )
    assert binned.concentration.sum() == particle.population.sum()
    _unchanged(particle, before)


@pytest.mark.parametrize(
    "mode, volume", [("optimized", 0.25), ("reference", 2.0)]
)
@pytest.mark.parametrize(
    "charge, spread", [(12, 0.0), (3, 0.0), (12, 1e-9), (0, 0.0)]
)
@pytest.mark.parametrize("permuted", [False, True])
def test_direct_charged_distinct_pair_rate(
    mode, volume, charge, spread, permuted
):
    """Dry cores can have the same radius and different collision rates."""
    size = 128
    weight = 1e9 * volume
    radius = 21e-9 * (1 + spread * np.linspace(-1, 1, size))
    # Like signs at both extrema and a nonzero net charge when charged.
    signs = np.ones(size)
    signs[1:-1:2] = -1
    if permuted:
        signs = np.random.default_rng(42).permutation(signs)
    mass = 4 / 3 * np.pi * 1000 * radius**3
    initial = create_resolved_particle_data(
        masses=np.column_stack([mass / 4, 3 * mass / 4]),
        density=[1000.0, 1000.0],
        charge=charge * signs,
        population=np.full(size, weight),
        volume=volume,
    )
    strategy = _strategy("gopal", "particle_resolved")
    strategy.use_direct_kernel = True
    kernel = strategy.kernel(
        initial, 298.15, 101325.0, algorithm_mode="reference"
    )
    # Use the sum over distinct unordered pairs, independently of binning.
    expected = 2.0
    duration = expected * volume / (weight * np.triu(kernel, 1).sum())
    species, net_charge = _inventory(initial)
    losses = []
    for seed in range(32):
        particle = initial.copy()
        strategy.random_generator = np.random.default_rng(seed)
        strategy.step(particle, 298.15, 101325.0, duration, algorithm_mode=mode)
        losses.append(size - particle.population.sum() / weight)
        after, signed = _inventory(particle)
        npt.assert_allclose(after, species, rtol=2e-15, atol=0)
        assert signed == net_charge
        inactive = particle.population[0] == 0
        npt.assert_array_equal(particle.masses[0, inactive], 0)
        npt.assert_array_equal(particle.charge[0, inactive], 0)
    # Short step with few repeated donors. Allow four Poisson standard errors.
    assert abs(np.mean(losses) - expected) < 4 * np.sqrt(expected / len(losses))


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("charge, trace", [(2.0, 1e-6), (12.0, 1e-12)])
def test_direct_near_neutral_fallback_at_unit_acceptance(mode, charge, trace):
    """A mixed tile must use the same pair law for bounds and acceptance."""
    particle = create_resolved_particle_data(
        masses=np.full((3, 1), 4 / 3 * np.pi * 1000 * (21e-9) ** 3),
        density=[1000.0],
        charge=[charge, -charge, trace],
        volume=1.0,
    )
    strategy = _strategy("gopal", "particle_resolved")
    strategy.use_direct_kernel = True
    # The third charge triggers the reference path for the full scan tile.
    # Seed 11 draws the strongest pair alone at 3 K dt / V = 1. Use this
    # platform's reference rate to place the trial exactly at the boundary.
    rate = strategy.kernel(
        particle, 298.15, 101325.0, algorithm_mode="reference"
    )[0, 1]
    particle.volume[:] = 3 * rate
    strategy.random_generator = np.random.default_rng(11)
    before = _inventory(particle)
    strategy.step(particle, 298.15, 101325.0, 1.0, algorithm_mode=mode)
    npt.assert_array_equal(particle.population, [[0, 1, 1]])
    npt.assert_array_equal(particle.charge, [[0, 0, trace]])
    after = _inventory(particle)
    npt.assert_allclose(after[0], before[0], rtol=2e-15, atol=0)
    assert after[1] == before[1]


def _constant_binned_step(monkeypatch, rate, weight, volume, *, law=False):
    """Build two identical slots and a constant charged kernel in m³/s."""
    particle = create_resolved_particle_data(
        masses=np.full((2, 1), 1e-18),
        density=[1000.0],
        charge=np.ones(2),
        population=np.full(2, weight),
        volume=volume,
    )
    strategy = _strategy("gatti", "particle_resolved")
    strategy.use_direct_kernel = False
    strategy.random_generator = np.random.default_rng(0)
    # A custom strategy and a custom dimensional law enter through
    # different native kernel validation paths.
    target = strategy.kernel_strategy if law else strategy
    monkeypatch.setattr(
        target, "kernel", lambda **kwargs: np.full((1, 1), rate)
    )
    return particle, strategy


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.skipif(
    np.finfo(np.longdouble).maxexp <= np.finfo(float).maxexp,
    reason="longdouble has no wider exponent range",
)
@pytest.mark.parametrize("source", ["time_step", "table", "law"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_native_binned_wide_values_reject_before_draws(
    monkeypatch, mode, source, sign
):
    """Each wide example has unit intensity but lies outside float64 range."""
    wide = np.ldexp(np.longdouble(1), sign * 1200)
    other = 2.0 ** (-sign * 1000)
    duration, rate = (wide, other) if source == "time_step" else (other, wide)
    particle, strategy = _constant_binned_step(
        monkeypatch, rate, 1.0, 2.0 ** (sign * 200), law=source == "law"
    )
    before = _state(particle)
    rng = strategy.random_generator.bit_generator.state
    with pytest.raises(ValueError, match="float64|time_step"):
        strategy.step(particle, 298.15, 101325.0, duration, algorithm_mode=mode)
    _unchanged(particle, before)
    assert strategy.random_generator.bit_generator.state == rng


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("weight", [0.5, 1.0, 1.5])
def test_native_weighted_subnormal_duration(monkeypatch, mode, weight):
    """An exact intensity of one selects a pair even if dt*w rounds to zero."""
    # For weight 1.5, use the same dyadic volume factor as the weight.
    volume = 2.0**-200 if weight == 0.5 else weight * 2.0**-200
    rate = 2.0**875 if weight == 0.5 else 2.0**874
    particle, strategy = _constant_binned_step(
        monkeypatch, rate, weight, volume
    )
    before = _state(particle)
    rng = strategy.random_generator.bit_generator.state
    strategy.step(particle, 298.15, 101325.0, 0.0, algorithm_mode=mode)
    _unchanged(particle, before)
    assert strategy.random_generator.bit_generator.state == rng
    inventory = _inventory(particle)
    strategy.step(
        particle,
        298.15,
        101325.0,
        float.fromhex("0x1p-1074"),
        algorithm_mode=mode,
    )
    assert strategy.random_generator.bit_generator.state != rng
    assert particle.population.sum() == weight
    assert particle.volume[0] == volume
    npt.assert_array_equal(_inventory(particle)[0], inventory[0])
    assert _inventory(particle)[1] == inventory[1]


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("volume", [2.0**-200, 2.0**1023])
def test_native_subnormal_rejects_before_draws(monkeypatch, mode, volume):
    """Recover the over-cap budget or reject an unrepresentable rescaling."""
    particle, strategy = _constant_binned_step(
        monkeypatch, 21 * 2.0**875, 0.5, volume
    )
    before = _state(particle)
    rng = strategy.random_generator.bit_generator.state
    error = "smaller timestep" if volume < 1 else "weighted time_step"
    with pytest.raises(ValueError, match=error):
        strategy.step(
            particle,
            298.15,
            101325.0,
            float.fromhex("0x1p-1074"),
            algorithm_mode=mode,
        )
    _unchanged(particle, before)
    assert strategy.random_generator.bit_generator.state == rng


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("exponent", [-1074, -200])
@pytest.mark.parametrize("excess", [False, True])
def test_native_weighted_trial_ceiling(monkeypatch, mode, exponent, excess):
    """Rounding dt*w can move an exact cap up or a true excess down."""
    unit = 2.0**-52
    duration = 5 * 2.0**exponent
    weight = 1 + (2 if excess else 3) * unit
    volume = (1.25 + 2 * unit if excess else weight) * 2.0**-200
    rate = (1.25 if excess else 1.0) * 2.0 ** (-198 - exponent)
    intensity = (
        Fraction(rate)
        * Fraction(duration)
        * Fraction(weight)
        / Fraction(volume)
    )
    particle, strategy = _constant_binned_step(
        monkeypatch, rate, weight, volume
    )
    before = _state(particle)
    rng = strategy.random_generator.bit_generator.state
    if excess:
        assert intensity == 20 + Fraction(5, 2814749767106561)
        with pytest.raises(ValueError, match="smaller timestep"):
            strategy.step(
                particle, 298.15, 101325.0, duration, algorithm_mode=mode
            )
        _unchanged(particle, before)
        assert strategy.random_generator.bit_generator.state == rng
        return

    assert intensity == 20
    # The same unit-probability trials at exactly representable dt and w
    # independently check the number and order of draws.
    control, reference = _constant_binned_step(monkeypatch, 20.0, 1.0, 1.0)
    reference.step(control, 298.15, 101325.0, 1.0, algorithm_mode=mode)
    strategy.step(particle, 298.15, 101325.0, duration, algorithm_mode=mode)
    npt.assert_array_equal(particle.population, control.population * weight)
    assert particle.population.sum() == weight
    assert (
        strategy.random_generator.bit_generator.state
        == reference.random_generator.bit_generator.state
    )


@pytest.mark.skipif(
    np.finfo(np.longdouble).maxexp <= np.finfo(float).maxexp,
    reason="longdouble has no wider exponent range",
)
@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("reverse", [False, True])
def test_binned_combination_checks_children_before_sum(
    monkeypatch, mode, reverse
):
    """A float64 accumulator must not erase an unsupported positive rate."""
    rate = np.ldexp(np.longdouble(1), -1200)
    particle, tiny = _constant_binned_step(
        monkeypatch, rate, 1.0, 2.0**-200, law=True
    )
    zero = _strategy("shear", "particle_resolved")
    zero.turbulent_dissipation = 0.0
    strategy = CombineCoagulationStrategy(
        [tiny, zero] if reverse else [zero, tiny]
    )
    strategy.use_direct_kernel = False
    before = _state(particle)
    rng = strategy.random_generator.bit_generator.state
    with pytest.raises(ValueError, match="float64"):
        strategy.step(
            particle, 298.15, 101325.0, 2.0**1000, algorithm_mode=mode
        )
    _unchanged(particle, before)
    assert strategy.random_generator.bit_generator.state == rng


@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant < 59,
    reason="requires extra mantissa bits",
)
@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("subnormal", [False, True])
def test_binned_combined_shear_rounds_after_sum(mode, subnormal):
    """Rounding built-in shear terms separately hides a real cap excess."""
    if subnormal and np.finfo(np.longdouble).minexp > -2200:
        pytest.skip("longdouble cannot represent the shear dissipation")
    particle = create_resolved_particle_data(
        masses=np.full((2, 1), 1e-18),
        density=[1000.0],
        charge=np.zeros(2),
        population=np.ones(2),
        volume=2.0**-200 if subnormal else 2.0**-30,
    )
    unit_rate = get_turbulent_shear_kernel_st1956_via_system_state(
        particle.radii[0], np.longdouble(1), 298.15, 1.2
    )[0, 0]
    if subnormal:
        unit = np.longdouble(np.finfo(float).smallest_subnormal)
        terms = [1.375 * unit] * 2
        duration = 2.0**877
        expected = 24
    else:
        unit = np.longdouble(2) ** -52
        terms = [(1 + a * unit) * 2.0**-40 for a in (0.25, 1.25)]
        duration = 10240.0
        expected = 20 + Fraction(5, 2**50)
    strategy = CombineCoagulationStrategy(
        [
            TurbulentShearCoagulationStrategy(
                "particle_resolved", (term / unit_rate) ** 2, 1.2
            )
            for term in terms
        ]
    )
    strategy.use_direct_kernel = False
    strategy.random_generator = np.random.default_rng(0)
    rate = strategy.kernel(particle, 298.15, 101325.0, algorithm_mode=mode)[
        0, 0
    ]
    assert (
        Fraction(rate) * Fraction(duration) / Fraction(particle.volume[0])
        == expected
    )
    before = _state(particle)
    rng = strategy.random_generator.bit_generator.state
    with pytest.raises(ValueError, match="smaller timestep"):
        strategy.step(particle, 298.15, 101325.0, duration, algorithm_mode=mode)
    _unchanged(particle, before)
    assert strategy.random_generator.bit_generator.state == rng


@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant < 59,
    reason="requires extra mantissa bits",
)
@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("excess", [False, True])
def test_binned_combined_ordinary_cap(monkeypatch, mode, excess):
    """Rounding each term first moves the total across the cap either way."""
    first = np.longdouble(16) + 2.0**-49
    if excess:
        second = np.longdouble(4) + 2.0**-51
    else:
        first += 2.0**-55
        second = np.longdouble(4) - 2.0**-53
    particle, left = _constant_binned_step(
        monkeypatch, first, 1.0, 1.0, law=True
    )
    _, right = _constant_binned_step(monkeypatch, second, 1.0, 1.0, law=True)
    strategy = CombineCoagulationStrategy([left, right])
    strategy.use_direct_kernel = False
    strategy.random_generator = np.random.default_rng(0)
    expected = np.nextafter(20.0, np.inf) if excess else 20.0
    assert float(first + second) == expected
    assert float(first) + float(second) != expected
    before = _state(particle)
    rng = strategy.random_generator.bit_generator.state
    if excess:
        with pytest.raises(ValueError, match="smaller timestep"):
            strategy.step(particle, 298.15, 101325.0, 1.0, algorithm_mode=mode)
        _unchanged(particle, before)
        assert strategy.random_generator.bit_generator.state == rng
    else:
        strategy.step(particle, 298.15, 101325.0, 1.0, algorithm_mode=mode)
        assert particle.population.sum() == 1.0
        assert strategy.random_generator.bit_generator.state != rng


@pytest.mark.parametrize("mode", ["optimized", "reference"])
@pytest.mark.parametrize("at_tiny", [False, True])
def test_native_weighted_volume_headroom(monkeypatch, mode, at_tiny):
    """The rounded acceptance duration needs at most one bit of scaling."""
    unit = 2.0**-52
    if at_tiny:
        duration = (1 + unit) * 2.0**-1022
        weight = 1 - unit
        volume = 2.0**972
    else:
        duration = (1 + unit) * 2.0**-500
        weight = (1 + unit) * 2.0**-523
        volume = 2.0**971
    particle, strategy = _constant_binned_step(
        monkeypatch, 2.0**1023, weight, volume
    )
    before = _state(particle)
    rng = strategy.random_generator.bit_generator.state
    strategy.step(particle, 298.15, 101325.0, duration, algorithm_mode=mode)
    # A positive intensity far below one still requires a proposal.
    _unchanged(particle, before)
    assert strategy.random_generator.bit_generator.state != rng
