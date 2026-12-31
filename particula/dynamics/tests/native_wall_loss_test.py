"""Native CPU wall-loss units, independent sinks, stochastic laws and admission."""

import warnings
from contextlib import nullcontext
from copy import deepcopy

import numpy as np
import numpy.testing as npt
import pytest
from particula import citations
from particula.dynamics import (
    ChargedWallLossStrategy,
    CoupledCylindricalWallLossStrategy,
    CoupledRectangularWallLossStrategy,
    CoupledSphericalWallLossStrategy,
    RectangularWallLossStrategy,
    SphericalWallLossStrategy,
)
from particula.particles import ParticleData, get_coulomb_enhancement_ratio

FAMILIES = [
    "spherical",
    "rectangular",
    "charged_spherical",
    "charged_rectangular",
    "charged_coupled",
    "charged_coupled_cylinder",
    "charged_coupled_sphere",
]
KINDS = ["discrete", "continuous_pdf", "particle_resolved"]


def _strategy(family, kind):
    parameters = {"wall_eddy_diffusivity": 1e-3, "distribution_type": kind}
    if family == "charged_coupled_sphere":
        return CoupledSphericalWallLossStrategy(
            **parameters,
            chamber_radius=0.5,
            field_axis="y",
            wall_electric_field=-500.0,
        )
    if family == "charged_coupled_cylinder":
        return CoupledCylindricalWallLossStrategy(
            **parameters,
            chamber_radius=0.5,
            chamber_height=0.8,
            field_axis="y",
            wall_electric_field=-500.0,
        )
    if family == "charged_coupled":
        return CoupledRectangularWallLossStrategy(
            **parameters,
            chamber_dimensions=(1.0, 0.6, 0.3),
            field_axis="x",
            wall_electric_field=500.0,
        )
    if "charged" in family:
        return ChargedWallLossStrategy(
            **parameters,
            chamber_geometry=family.removeprefix("charged_"),
            chamber_radius=0.5,
            chamber_dimensions=(1.0, 0.6, 0.3),
            wall_potential=0.05,
            wall_electric_field=10.0,
        )
    if family == "spherical":
        return SphericalWallLossStrategy(**parameters, chamber_radius=0.5)
    return RectangularWallLossStrategy(
        **parameters, chamber_dimensions=(1.0, 0.6, 0.3)
    )


def _particle(kind="particle_resolved", volume=1.0):
    return ParticleData(
        masses=np.array(
            [[[1, 2], [4, 3], [10, 9], [25, 30], [50, 12], [0, 0]]],
            dtype=np.float64,
        )
        * 1e-18,
        population=np.array([[0.25, 2.5, 0, 4, 1, 0]])
        * (1e17 if kind == "continuous_pdf" else 1),
        charge=np.array([[-1.0, 2, 17, 0, -3, 11]]),
        density=np.array([1000.0, 1600.0]),
        volume=np.array([volume], dtype=np.float64),
        distribution_type=kind,
        radius_grid=np.array([1, 2, 4, 8, 10, 20]) * 1e-7
        if kind == "continuous_pdf"
        else None,
    )


def _snapshot(particle):
    fields = ["masses", "population", "charge", "density", "volume"]
    if particle.radius_grid is not None:
        fields.append("radius_grid")
    return {
        name: (getattr(particle, name), getattr(particle, name).copy())
        for name in fields
    }


def _unchanged(particle, before):
    for name, (identity, values) in before.items():
        assert getattr(particle, name) is identity
        npt.assert_array_equal(identity, values)


def _constant(strategy, monkeypatch, value=0.2):
    name = (
        "compute_coefficient_from_arrays"
        if hasattr(strategy, "compute_coefficient_from_arrays")
        else "loss_coefficient_for_particles"
    )
    monkeypatch.setattr(
        strategy, name, lambda radius, *args: np.full(radius.shape, value)
    )


def _inventory(masses, concentration, radius=None):
    weighted = masses[0] * concentration[0, :, None]
    if radius is None:
        return weighted.sum(axis=0)
    return np.sum(
        (weighted[1:] + weighted[:-1]) * np.diff(radius)[:, None] / 2, axis=0
    )


def _image_warning(family, kind):
    """Only fixed grids evaluate the empty +17 bin in this fixture."""
    if kind != "particle_resolved" and family in (
        "charged_spherical",
        "charged_rectangular",
    ):
        return pytest.warns(RuntimeWarning, match="image.*thermal flux")
    return nullcontext()


@pytest.mark.parametrize("geometry", ["spherical", "rectangular"])
def test_resolved_image_matches_self_pair_diagonal(geometry):
    """At zero field only active slots receive the capped image multiplier."""
    particle = _particle(volume=0.25)
    particle.charge[0, 4] = -50.0  # Beyond both the pair and image caps.
    wall = ChargedWallLossStrategy(
        1e-3,
        geometry,
        chamber_radius=0.5,
        chamber_dimensions=(1.0, 0.6, 0.3),
        distribution_type="particle_resolved",
    )
    active = particle.population[0] > 0
    radius = particle.radii[0, active]
    charge = particle.charge[0, active]
    neutral = wall.loss_coefficient_for_particles(
        radius, particle.effective_density[0, active], 298.15, 101325.0
    )
    pairs = get_coulomb_enhancement_ratio(radius, charge, 298.15)
    exponent = np.abs(np.diag(pairs))
    assert exponent[-1] > 50
    expected = np.zeros(particle.n_particles)
    expected[active] = neutral * np.exp(np.minimum(exponent, 50.0))

    before = _snapshot(particle)
    with pytest.warns(RuntimeWarning, match="image.*thermal flux"):
        coefficient = wall.loss_coefficient(particle, 298.15, 101325.0)
    _unchanged(particle, before)
    npt.assert_allclose(coefficient, expected, rtol=2e-14, atol=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.longdouble])
@pytest.mark.parametrize("scalar", [True, False])
def test_image_precision_and_warning_match_pair_law(dtype, scalar, monkeypatch):
    """Rounding the factor to float32 can change the thermal-flux warning."""
    wall = ChargedWallLossStrategy(
        21826.71418226354, "spherical", chamber_radius=0.5
    )
    radius, density, charge = (
        np.asarray(value if scalar else [value], dtype=dtype)
        for value in (40e-9, 1000.0, 2.0)
    )
    pairs = np.asarray(
        get_coulomb_enhancement_ratio(
            radius[()] if scalar else radius, charge, 298.15
        )
    )
    phi = pairs if scalar else pairs.diagonal()
    expected_factor = np.exp(np.minimum(np.abs(phi), 50.0))

    # Use the former factor at this near-threshold mixing rate. The exact
    # side of the warning boundary can depend on NumPy and the platform.
    def evaluate():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            result = wall.compute_coefficient_from_arrays(
                radius, density, charge, 298.15, 101325.0
            )
        return result, [(w.category, str(w.message)) for w in caught]

    factor = wall._electrostatic_factor(radius, charge, 298.15)
    actual, emitted = evaluate()
    monkeypatch.setattr(
        wall, "_electrostatic_factor", lambda **kwargs: expected_factor
    )
    expected, reference_warnings = evaluate()
    assert emitted == reference_warnings
    npt.assert_array_equal(factor, expected_factor, strict=True)
    npt.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize(
    "charge", [np.int8(-128), np.int64(-(2**63)), np.float32(1e30)]
)
@pytest.mark.parametrize("policy", ["warn", "raise"])
def test_scalar_image_overflow_matches_pair_law(charge, policy, monkeypatch):
    """NumPy scalar multiplication reports overflow differently from arrays."""
    wall = ChargedWallLossStrategy(0.001, "spherical", chamber_radius=0.5)
    radius = np.array(40e-9, dtype=np.float32)
    density = np.array(1000.0, dtype=np.float32)

    def reference(particle_radius, particle_charge, temperature):
        phi = get_coulomb_enhancement_ratio(
            particle_radius[()], particle_charge, temperature
        )
        return np.exp(np.minimum(np.abs(phi), 50.0))

    def evaluate():
        with (
            warnings.catch_warnings(record=True) as caught,
            np.errstate(over=policy),
        ):
            warnings.simplefilter("always", RuntimeWarning)
            try:
                result = wall.compute_coefficient_from_arrays(
                    radius, density, charge, 298.15, 101325.0
                )
            except FloatingPointError as error:
                result = str(error)
        return result, [(w.category, str(w.message)) for w in caught]

    actual = evaluate()
    monkeypatch.setattr(wall, "_electrostatic_factor", reference)
    assert actual == evaluate()


def test_image_factor_does_not_tile_particle_pairs(monkeypatch):
    """Reject the pair helper's square allocations before they occur."""
    wall = ChargedWallLossStrategy(0.05, "spherical", chamber_radius=1.0)
    radius = np.full(512, 60e-9)
    charge = np.ones_like(radius)

    def reject_tile(*args, **kwargs):
        pytest.fail("Image enhancement must not tile the particle vectors")

    monkeypatch.setattr(np, "tile", reject_tile)
    factor = wall._electrostatic_factor(radius, charge, 298.15)
    assert factor.shape == radius.shape
    assert factor[0] > 1
    npt.assert_array_equal(factor, factor[0])


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", ["discrete", "continuous_pdf"])
def test_density_loss_and_removed_species_follow_forward_euler(
    family, kind, monkeypatch
):
    """Independent density-measure accounting preserves the CPU Euler law."""
    particle = _particle(kind)
    strategy = _strategy(family, kind)
    _constant(strategy, monkeypatch)
    before = _snapshot(particle)
    expected = particle.population * 0.9
    npt.assert_allclose(
        strategy.rate(particle, 298.15, 101325),
        -0.2 * particle.population[0],
        rtol=2e-15,
    )
    assert strategy.step(particle, 298.15, 101325, 0.5) is particle
    npt.assert_allclose(particle.population, expected, rtol=2e-15)
    initial = _inventory(
        before["masses"][1], before["population"][1], particle.radius_grid
    )
    final = _inventory(
        particle.masses, particle.population, particle.radius_grid
    )
    removed = _inventory(
        before["masses"][1],
        0.1 * before["population"][1],
        particle.radius_grid,
    )
    npt.assert_allclose(final + removed, initial, rtol=2e-15, atol=0)
    for name, (identity, values) in before.items():
        assert getattr(particle, name) is identity
        if name != "population":
            npt.assert_array_equal(identity, values)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("volume", [0.25, 1.0, 4.0])
def test_resolved_sink_uses_raw_unequal_counts_and_preserves_survivors(
    family, volume, monkeypatch
):
    """Removal consumes whole weighted representatives without N/V roundoff."""
    particle = _particle(volume=volume)
    strategy = _strategy(family, "particle_resolved")
    _constant(strategy, monkeypatch)
    before = _snapshot(particle)
    expected_active = (
        np.array([0, 1, 3, 4]) if "charged" in family else np.arange(5)
    )
    draws = (
        np.array([0, 1, 0, 1])
        if "charged" in family
        else np.array([0, 1, 1, 0, 1])
    )

    class Draws:
        def binomial(self, n, p):
            assert n == 1
            npt.assert_allclose(
                p, np.full(expected_active.size, np.exp(-0.1)), rtol=2e-15
            )
            return draws

    strategy.random_generator = Draws()
    expected_rate = -0.2 * before["population"][1][0] / volume
    npt.assert_allclose(
        strategy.rate(particle, 298.15, 101325), expected_rate, rtol=2e-15
    )
    strategy.step(particle, 298.15, 101325, 0.5)
    lost = np.array([0, 3])
    expected_counts = before["population"][1].copy()
    expected_counts[0, lost] = 0
    npt.assert_array_equal(particle.population, expected_counts)
    npt.assert_array_equal(particle.masses[0, lost], 0)
    survivors = np.array([1, 2, 4, 5])
    npt.assert_array_equal(
        particle.masses[0, survivors], before["masses"][1][0, survivors]
    )
    removed_counts = before["population"][1] - expected_counts
    initial = _inventory(before["masses"][1], before["population"][1])
    removed = _inventory(before["masses"][1], removed_counts)
    npt.assert_allclose(
        _inventory(particle.masses, particle.population) + removed,
        initial,
        rtol=2e-15,
        atol=0,
    )
    npt.assert_allclose(
        (initial - removed) / volume,
        _inventory(particle.masses, particle.population) / volume,
        rtol=2e-15,
        atol=0,
    )
    charge_before = np.dot(before["charge"][1][0], before["population"][1][0])
    charge_after = np.dot(particle.charge[0], particle.population[0])
    charge_removed = np.dot(before["charge"][1][0], removed_counts[0])
    npt.assert_allclose(
        charge_after + charge_removed, charge_before, rtol=2e-15, atol=0
    )
    for name, (identity, values) in before.items():
        assert getattr(particle, name) is identity
        if name not in ("masses", "population", "charge"):
            npt.assert_array_equal(identity, values)
    npt.assert_array_equal(particle.charge[0, lost], 0)
    npt.assert_array_equal(
        particle.charge[0, survivors], before["charge"][1][0, survivors]
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("volume", [0.25, 1.0, 4.0])
def test_weighted_bernoulli_survival_matches_independent_statistics(
    family, volume, monkeypatch
):
    """Weighted extensive inventory has mean p*sum(w) and variance p(1-p)sum(w²)."""
    size = 12000
    particle = _particle(volume=volume)
    particle.masses = np.tile([1e-18, 3e-18], (1, size, 1))
    particle.population = np.tile([0.25, 1.0, 4.0], (1, size // 3))
    particle.charge = np.full((1, size), 2.0)
    counts = particle.population[0].copy()
    strategy = _strategy(family, "particle_resolved")
    strategy.random_generator = np.random.default_rng(7321)
    _constant(strategy, monkeypatch, value=0.7)
    strategy.step(particle, 298.15, 101325, 1.0)
    probability = np.exp(-0.7)
    expected = probability * counts.sum()
    sigma = np.sqrt(probability * (1 - probability) * np.dot(counts, counts))
    assert abs(particle.population.sum() - expected) < 6 * sigma
    npt.assert_allclose(
        _inventory(particle.masses, particle.population),
        particle.population.sum() * np.array([1e-18, 3e-18]),
        rtol=5e-14,
        atol=0,
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "field", ["masses", "population", "charge", "density", "volume"]
)
def test_mutated_storage_rejects_before_writes_or_draws(family, kind, field):
    """Every current physical field is rechecked even for zero-time calls."""
    particle = _particle(kind)
    getattr(particle, field).flat[0] = np.nan
    before = _snapshot(particle)
    strategy = _strategy(family, kind)
    rng = deepcopy(strategy.random_generator.bit_generator.state)
    with pytest.raises(ValueError):
        strategy.step(particle, 298.15, 101325, 0)
    _unchanged(particle, before)
    assert strategy.random_generator.bit_generator.state == rng


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_multibox_and_mismatched_representation_reject(family, kind):
    """Shared containers do not expand CPU execution or infer a distribution."""
    particle = _particle(kind)
    strategy = _strategy(family, kind)
    strategy.distribution_type = "invalid"
    before = _snapshot(particle)
    with pytest.raises(ValueError, match="distribution_type"):
        strategy.step(particle, 298.15, 101325, 0)
    _unchanged(particle, before)
    strategy.distribution_type = kind
    for name in ("masses", "population", "charge", "volume"):
        setattr(particle, name, np.repeat(getattr(particle, name), 2, axis=0))
    before = _snapshot(particle)
    with pytest.raises(ValueError, match="n_boxes=1"):
        strategy.step(particle, 298.15, 101325, 0)
    _unchanged(particle, before)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("duration", [-1, np.inf, np.nan, True, np.array(1.0)])
def test_invalid_time_rejects_without_mutation(family, kind, duration):
    """A malformed step cannot be hidden by zero-work shortcuts."""
    particle = _particle(kind)
    before = _snapshot(particle)
    with pytest.raises(ValueError, match="time_step"):
        _strategy(family, kind).step(particle, 298.15, 101325, duration)
    _unchanged(particle, before)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", ["discrete", "continuous_pdf"])
def test_unstable_euler_step_rejects_atomically(family, kind, monkeypatch):
    """Retain Euler; reject a negative proposal without clipping or a new solver."""
    particle = _particle(kind)
    strategy = _strategy(family, kind)
    _constant(strategy, monkeypatch, 2)
    before = _snapshot(particle)
    with pytest.raises(ValueError, match="smaller finite"):
        strategy.step(particle, 298.15, 101325, 1)
    _unchanged(particle, before)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_material_inputs_match_existing_physical_coefficient_laws(
    family, kind
):
    """Independently derive material inputs to the unchanged lower-level laws."""
    particle = _particle(kind, 0.25 if kind == "particle_resolved" else 1)
    strategy = _strategy(family, kind)
    selected = (
        np.array([0, 1, 3, 4]) if kind == "particle_resolved" else np.arange(5)
    )
    masses = particle.masses[0, selected]
    radius = (3 * np.sum(masses / particle.density, axis=1) / (4 * np.pi)) ** (
        1 / 3
    )
    density = masses.sum(axis=1) / np.sum(masses / particle.density, axis=1)
    if "charged" in family:
        # A stale legacy cache must not override current native charges.
        strategy._particle_charge_cache = np.full(selected.size, 1000.0)
        with _image_warning(family, kind):
            expected = strategy.compute_coefficient_from_arrays(
                radius, density, particle.charge[0, selected], 298.15, 101325
            )
    else:
        expected = strategy.loss_coefficient_for_particles(
            radius, density, 298.15, 101325
        )
    with _image_warning(family, kind):
        result = strategy.loss_coefficient(particle, 298.15, 101325)
    npt.assert_allclose(result[selected], expected, rtol=2e-14, atol=0)
    absent = np.ones(6, dtype=bool)
    absent[selected] = False
    npt.assert_array_equal(result[absent], 0)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "entry", ["loss_coefficient", "loss_rate", "rate", "step"]
)
def test_mutated_controls_reject_at_every_native_entry(family, kind, entry):
    """Runtime geometry validation is independent of constructor validation."""
    particle = _particle(kind)
    strategy = _strategy(family, kind)
    strategy.wall_eddy_diffusivity = np.nan
    before = _snapshot(particle)
    arguments = (
        (particle, 298.15, 101325, 0)
        if entry == "step"
        else (particle, 298.15, 101325)
    )
    with pytest.raises(ValueError, match="wall_eddy_diffusivity"):
        getattr(strategy, entry)(*arguments)
    _unchanged(particle, before)


@pytest.mark.parametrize(
    "field,value",
    [
        ("chamber_geometry", "other"),
        ("chamber_radius", 0),
        ("wall_potential", np.nan),
        ("wall_electric_field", [1, 2]),
        ("wall_electric_field", [1, np.inf, 3]),
        ("wall_electric_field", np.array(1)),
    ],
)
def test_mutated_charged_configuration_rejects_before_drawing(field, value):
    """Field and geometry errors cannot hide behind a zero time step."""
    particle = _particle()
    strategy = _strategy("charged_spherical", "particle_resolved")
    setattr(strategy, field, value)
    rng = deepcopy(strategy.random_generator.bit_generator.state)
    with pytest.raises(ValueError):
        strategy.step(particle, 298.15, 101325, 0)
    assert strategy.random_generator.bit_generator.state == rng


def test_image_warning_as_error_preserves_resolved_state_and_rng():
    """Escalation inside a collection stops before any draw or slot write."""
    particle = _particle()
    particle.charge[0, 0] = 17
    strategy = _strategy("charged_spherical", "particle_resolved")
    before = _snapshot(particle)
    rng = deepcopy(strategy.random_generator.bit_generator.state)
    with citations.collect() as run, warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeWarning, match="image.*thermal flux"):
            strategy.step(particle, 298.15, 101325, 1.0)
    assert not run.cite().snapshots()
    _unchanged(particle, before)
    assert strategy.random_generator.bit_generator.state == rng


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("case", ["readonly", "alias", "zero_time", "empty"])
def test_storage_and_zero_work_contract(family, kind, case):
    """Reject overlapping/writable storage errors; valid no-ops preserve bytes."""
    particle = _particle(kind)
    strategy = _strategy(family, kind)
    if case == "readonly":
        particle.population.flags.writeable = False
    if case == "alias":
        particle.charge = particle.population.view()
    if case == "empty":
        particle.population[:] = 0
    before = _snapshot(particle)
    rng = deepcopy(strategy.random_generator.bit_generator.state)
    if case in ("readonly", "alias"):
        with pytest.raises(ValueError, match="writable|aliases"):
            strategy.step(particle, 298.15, 101325, 0)
    else:
        with _image_warning(family, kind):
            strategy.step(
                particle, 298.15, 101325, 0 if case == "zero_time" else 1
            )
    _unchanged(particle, before)
    assert strategy.random_generator.bit_generator.state == rng


@pytest.mark.parametrize("family", FAMILIES)
def test_empty_resolved_storage_preserves_identity(family):
    """Empty capacity is a valid write-free no-op."""
    particle = _particle()
    for name in ("masses", "population", "charge"):
        setattr(particle, name, getattr(particle, name)[:, :0].copy())
    before = _snapshot(particle)
    strategy = _strategy(family, "particle_resolved")
    npt.assert_array_equal(strategy.rate(particle, 298.15, 101325), np.zeros(0))
    strategy.step(particle, 298.15, 101325, 1)
    _unchanged(particle, before)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("value", [np.nan, -1, np.inf, 1j, True])
def test_invalid_coefficient_rejects_before_any_draw(
    family, value, monkeypatch
):
    """A helper's invalid physical output cannot be clamped into valid state."""
    particle = _particle()
    strategy = _strategy(family, "particle_resolved")
    _constant(strategy, monkeypatch, value)
    before = _snapshot(particle)
    rng = deepcopy(strategy.random_generator.bit_generator.state)
    with pytest.raises(ValueError, match="coefficient"):
        strategy.step(particle, 298.15, 101325, 1)
    _unchanged(particle, before)
    assert strategy.random_generator.bit_generator.state == rng


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", ["discrete", "continuous_pdf"])
@pytest.mark.parametrize("volume", [0.25, 4.0])
def test_binned_zero_step_at_nonunit_volume(family, kind, volume):
    """Zero-duration loss preserves extensive bins at every positive volume."""
    particle = _particle(kind)
    particle.volume[0] = volume
    before = _snapshot(particle)
    with _image_warning(family, kind):
        _strategy(family, kind).step(particle, 298.15, 101325, 0)
    _unchanged(particle, before)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("field", ["temperature", "pressure"])
@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf, True, np.array(1.0)])
def test_invalid_environment_rejects_even_for_empty_work(family, field, value):
    """Environmental state is preflighted before empty/no-time returns."""
    particle = _particle()
    particle.population[:] = 0
    before = _snapshot(particle)
    arguments = {"temperature": 298.15, "pressure": 101325}
    arguments[field] = value
    with pytest.raises(ValueError, match=field):
        _strategy(family, "particle_resolved").step(
            particle, time_step=0, **arguments
        )
    _unchanged(particle, before)


@pytest.mark.parametrize("family", FAMILIES)
def test_occupied_zero_mass_is_not_silently_removed(family):
    """Reject inconsistent material before running a removal experiment."""
    particle = _particle()
    particle.masses[0, 0] = 0
    before = _snapshot(particle)
    with pytest.raises(ValueError, match="positive mass"):
        _strategy(family, "particle_resolved").step(particle, 298.15, 101325, 1)
    _unchanged(particle, before)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("field", ["masses", "charge"])
def test_resolved_mass_must_be_writable(family, field):
    """Read-only material cannot cause partial publication of new counts."""
    particle = _particle()
    getattr(particle, field).flags.writeable = False
    before = _snapshot(particle)
    with pytest.raises(ValueError, match="writable"):
        _strategy(family, "particle_resolved").step(particle, 298.15, 101325, 1)
    _unchanged(particle, before)


@pytest.mark.parametrize("field", ["chamber_dimensions", "wall_electric_field"])
def test_writer_cannot_alias_process_configuration(field):
    """Native in-place updates must not rewrite geometry or field arrays."""
    particle = _particle()
    particle.population[0, :5] = 1
    strategy = _strategy("charged_rectangular", "particle_resolved")
    setattr(strategy, field, particle.population[0, :3])
    before = _snapshot(particle)
    with pytest.raises(ValueError, match="aliases"):
        strategy.step(particle, 298.15, 101325, 0)
    _unchanged(particle, before)


def test_array_geometry_and_field_retain_coefficients_and_ownership():
    """Valid mutable array configuration has the same physical coefficient."""
    particle = _particle()
    strategy = _strategy("charged_rectangular", "particle_resolved")
    strategy.wall_electric_field = (10.0, 0.0, 0.0)
    expected = strategy.loss_coefficient(particle, 298.15, 101325)
    dimensions = np.array(strategy.chamber_dimensions)
    field = np.array(strategy.wall_electric_field)
    strategy.chamber_dimensions = dimensions
    strategy.wall_electric_field = field
    npt.assert_array_equal(
        strategy.loss_coefficient(particle, 298.15, 101325), expected
    )
    strategy.step(particle, 298.15, 101325, 0.1)
    assert strategy.chamber_dimensions is dimensions
    assert strategy.wall_electric_field is field
    npt.assert_array_equal(dimensions, [1.0, 0.6, 0.3])
    npt.assert_array_equal(field, [10.0, 0.0, 0.0])


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "entry", ["loss_coefficient", "loss_rate", "rate", "step"]
)
def test_non_native_particles_reject_before_coefficient_or_writer(
    family, entry, monkeypatch
):
    """Removed facade shapes cannot enter any population-based entry point."""
    from types import SimpleNamespace

    particle = _particle()
    old_shape = SimpleNamespace(data=particle)
    before = _snapshot(particle)
    strategy = _strategy(family, "particle_resolved")

    def unexpected(*args, **kwargs):
        pytest.fail("coefficient calculation must not run")

    monkeypatch.setattr(strategy, "loss_coefficient_for_particles", unexpected)
    if "charged" in family:
        monkeypatch.setattr(
            strategy, "compute_coefficient_from_arrays", unexpected
        )
    args = (old_shape, 298.15, 101325) + ((1.0,) if entry == "step" else ())
    with pytest.raises(
        TypeError, match="wall loss requires native ParticleData"
    ):
        getattr(strategy, entry)(*args)
    _unchanged(particle, before)


@pytest.mark.parametrize("geometry", ["spherical", "rectangular", "coupled"])
def test_charge_free_array_interface_has_no_implicit_particle_charge(geometry):
    """Charge must be supplied explicitly; preceding evaluations create no cache."""
    particle = _particle()
    strategy = _strategy("charged_" + geometry, "particle_resolved")
    radius, density = particle.radii[0, :2], particle.effective_density[0, :2]
    expected = strategy.compute_coefficient_from_arrays(
        radius,
        density,
        np.zeros(2),
        298.15,
        101325,
    )
    strategy.loss_coefficient(particle, 298.15, 101325)
    assert not hasattr(strategy, "_particle_charge_cache")
    actual = strategy.loss_coefficient_for_particles(
        radius, density, 298.15, 101325
    )
    npt.assert_allclose(actual, expected, rtol=1e-14, atol=0)
    charged = strategy.compute_coefficient_from_arrays(
        radius,
        density,
        np.ones(2),
        298.15,
        101325,
    )
    assert np.any(charged != actual)
