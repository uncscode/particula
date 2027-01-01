"""Check float64 reductions against hand counts and independent box sums.

Use zero absolute tolerance so no small water or core inventory disappears.
Relative tolerance of 2e-15 allows rounding in these short weighted sums,
normalization and conversion back to extensive amounts.
"""

from itertools import combinations
from math import fsum

import numpy as np
import numpy.testing as npt
import pytest
from particula.particles.cloud_moments import (
    CloudMoments,
    project_cloud_moments,
)
from particula.particles.particle_data import ParticleData

_CUTOFF = 1e-12
_KINDS = ("particle_resolved", "discrete")
_WATER = (("water", 1000.0),)
_MIXTURE = (("salt", 2100.0), ("water", 1000.0), ("dust", 2600.0))
_RTOL = 2e-15


def _drops(kind="particle_resolved", volume=1.5):
    return ParticleData(
        masses=np.array([[[0.5], [1.0]]]) * _CUTOFF,
        population=np.array([[3.0, 2.0]]),
        charge=np.zeros((1, 2)),
        density=np.array([1000.0]),
        volume=np.array([volume]),
        distribution_type=kind,
    )


def _project(particles, **kwargs):
    options = dict(
        water_index=0,
        materials=_WATER,
        dry_air_mass=np.array([2.0]),
        liquid_mass_cutoff=_CUTOFF,
    )
    options.update(kwargs)
    return project_cloud_moments(particles, **options)


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("volume", [1.5, 0.25])
def test_count_and_liquid_per_dry_mass(kind, volume):
    """Three small drops and two at the cutoff give the hand calculation."""
    result = _project(_drops(kind, volume))
    assert isinstance(result, CloudMoments)
    assert result.distribution_type == kind
    assert result.origin == "projected_from_particles"
    assert result.eligibility == "all_pure_water"
    assert result.equality_category == "rain"
    assert result.liquid_mass_cutoff == _CUTOFF
    assert result.materials == _WATER and result.water_index == 0
    npt.assert_array_equal(result.volume, [volume])
    npt.assert_array_equal(result.dry_air_mass, [2.0])
    assert result.units == {
        ("mass", "cloud"): "kg/kg",
        ("mass", "rain"): "kg/kg",
        ("number", "cloud"): "#/kg",
        ("number", "rain"): "#/kg",
    }
    assert result.values.keys() == result.units.keys()
    npt.assert_array_equal(result.values["number", "cloud"], [1.5])
    npt.assert_array_equal(result.values["number", "rain"], [1.0])
    npt.assert_array_equal(result.values["mass", "cloud"], [0.75 * _CUTOFF])
    npt.assert_array_equal(result.values["mass", "rain"], [_CUTOFF])
    assert not result.dry_mass and not result.excluded_dry_mass
    npt.assert_array_equal(result.excluded_number, [0.0])
    npt.assert_array_equal(result.excluded_water, [0.0])


@pytest.mark.parametrize("kind", _KINDS)
def test_exact_cutoff_neighbors(kind):
    """A one-ulp difference changes category without a threshold tolerance."""
    below = np.nextafter(_CUTOFF, 0.0)
    above = np.nextafter(_CUTOFF, np.inf)
    particles = _drops(kind)
    particles.masses = np.array([[[below], [_CUTOFF], [above]]])
    particles.population = np.array([[4.0, 2.0, 1.0]])
    particles.charge = np.zeros((1, 3))
    fields = _project(particles).values
    npt.assert_array_equal(fields["number", "cloud"], [2.0])
    npt.assert_array_equal(fields["number", "rain"], [1.5])
    npt.assert_array_equal(fields["mass", "cloud"], [2 * below])
    npt.assert_array_equal(fields["mass", "rain"], [_CUTOFF + above / 2])


@pytest.mark.parametrize("kind", _KINDS)
def test_distinct_eight_drop_spectra_have_equal_moments(kind):
    """Compare the two manufactured spectra in units of a binary cutoff."""
    cutoff = 2.0**-40
    fractions = np.array([[3 / 8] * 8, [5 / 16] * 7 + [13 / 16]])
    particles = ParticleData(
        masses=fractions[:, :, None] * cutoff,
        population=np.ones((2, 8)),
        charge=np.zeros((2, 8)),
        density=np.array([1000.0]),
        volume=np.array([1.5, 0.25]),
        distribution_type=kind,
    )
    md = np.array([2.0, 2.0])
    fields = _project(
        particles, dry_air_mass=md, liquid_mass_cutoff=cutoff
    ).values
    npt.assert_array_equal(fields["mass", "cloud"] * md / cutoff, [3, 3])
    npt.assert_array_equal(fields["number", "cloud"] * md, [8, 8])
    npt.assert_array_equal(fields["mass", "rain"], [0, 0])
    npt.assert_array_equal(fields["number", "rain"], [0, 0])
    assert ("number", "ice") not in fields


def _mixed(kind):
    # The large first core would move a cloud drop into rain if counted.
    particles = ParticleData(
        masses=np.array(
            [
                [[2, 0.5, 0.1], [0, 1, 0.3], [0.1, 0.2, 0.4], [0.5, 0, 0]],
                [[0, 3, 0.2], [0.5, 0.1, 0], [0.4, 2, 1], [0, 0, 0]],
                [[0, 0, 0]] * 4,
            ]
        )
        * _CUTOFF,
        population=np.array([[0.5, 3, 5, 7], [1.25, 4, 0.75, 0], [0] * 4]),
        charge=np.array([[2.0, -1, 0, 1], [1, 0, -2, 0], [0] * 4]),
        density=np.array([2100.0, 1000.0, 2600.0]),
        volume=np.array([0.25, 1.5, 2.0]),
        distribution_type=kind,
    )
    return particles, dict(
        materials=_MIXTURE,
        water_index=1,
        dry_air_mass=np.array([0.3, 2.1, 3.0]),
        eligible=np.array(
            [
                [True, True, False, False],
                [False, True, True, False],
                [False] * 4,
            ]
        ),
    )


def _intensive(result):
    return [
        *result.values.values(),
        *result.dry_mass.values(),
        result.excluded_number,
        result.excluded_water,
        *result.excluded_dry_mass.values(),
    ]


@pytest.mark.parametrize("kind", _KINDS)
def test_independent_box_inventories_and_scaling(kind):
    """Close each budget using explicit slot lists and native raw counts."""
    particles, options = _mixed(kind)
    result = _project(particles, **options)
    assert result.materials == _MIXTURE and result.water_index == 1
    assert result.eligibility == "mask"
    assert (
        tuple(result.dry_mass)
        == tuple(result.excluded_dry_mass)
        == ("salt", "dust")
    )

    def check(box, value, slots, lane=None):
        weights = particles.population[box]
        mass = particles.masses[box]
        expected = fsum(
            weights[i] * (1 if lane is None else mass[i, lane]) for i in slots
        )
        actual = value[box] * options["dry_air_mass"][box]
        npt.assert_allclose(actual, expected, rtol=_RTOL, atol=0)

    for box, (cloud, rain, other) in enumerate(
        [([0], [1], [2, 3]), ([1], [2], [0]), ([], [], [])]
    ):
        for category, slots in (("cloud", cloud), ("rain", rain)):
            check(box, result.values["number", category], slots)
            check(box, result.values["mass", category], slots, 1)
        check(box, result.excluded_number, other)
        check(box, result.excluded_water, other, 1)
        for name, lane in (("salt", 0), ("dust", 2)):
            check(box, result.dry_mass[name], cloud + rain, lane)
            check(box, result.excluded_dry_mass[name], other, lane)
            check(
                box,
                result.dry_mass[name] + result.excluded_dry_mass[name],
                range(4),
                lane,
            )
        for field, residual, lane in (
            ("mass", result.excluded_water, 1),
            ("number", result.excluded_number, None),
        ):
            check(
                box,
                result.values[field, "cloud"]
                + result.values[field, "rain"]
                + residual,
                range(4),
                lane,
            )

    scale = np.array([3.0, 0.2, 7.0])
    particles.population *= scale[:, None]
    particles.volume *= scale
    options["dry_air_mass"] *= scale
    scaled = _project(particles, **options)
    for original, new in zip(
        _intensive(result), _intensive(scaled), strict=True
    ):
        npt.assert_allclose(new, original, rtol=_RTOL, atol=0)


@pytest.mark.parametrize("kind", _KINDS)
def test_detached_inputs_and_rng(kind):
    """A read leaves every buffer, binding and random state intact."""
    particles, options = _mixed(kind)
    arrays = {
        name: value
        for name, value in vars(particles).items()
        if isinstance(value, np.ndarray)
    }
    inputs = [*arrays.values(), options["eligible"], options["dry_air_mass"]]
    originals = [array.copy() for array in inputs]
    for array in inputs:
        array.flags.writeable = False
    rng = np.random.get_state()
    result = _project(particles, **options)
    npt.assert_equal(np.random.get_state(), rng)
    assert particles.distribution_type == kind and particles.radius_grid is None
    assert all(getattr(particles, key) is val for key, val in arrays.items())
    outputs = [result.volume, result.dry_air_mass, *_intensive(result)]
    for left, right in combinations(outputs, 2):
        assert not np.shares_memory(left, right)
    for output in outputs:
        assert output.shape == (3,) and output.dtype == np.float64
        assert all(not np.shares_memory(output, source) for source in inputs)
    for array, original in zip(inputs, originals, strict=True):
        npt.assert_array_equal(array, original)
        assert not array.flags.writeable


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("slots", [0, 2])
def test_empty_population(kind, slots):
    """Empty bins may keep grid properties. Free resolved slots are clear."""
    particles = _drops(kind)
    particles.population = np.zeros((1, slots))
    particles.charge = np.zeros((1, slots))
    particles.masses = np.zeros((1, slots, 1))
    if kind == "discrete":
        particles.masses.fill(_CUTOFF)
        particles.charge.fill(-3)
    result = _project(particles)
    assert len(result.values) == 4
    for value in _intensive(result):
        npt.assert_array_equal(value, [0.0])


@pytest.mark.parametrize("kind", _KINDS)
def test_empty_and_occupied_slot_validation(kind):
    """A mask cannot hide missing material or a dirty free slot."""
    particles = _drops(kind)
    particles.masses[0, 0] = 0
    with pytest.raises(ValueError, match="contain material"):
        _project(particles, eligible=np.array([[False, True]]))
    particles.population[0, 0] = 0
    particles.charge[0, 0] = -2
    if kind == "particle_resolved":
        with pytest.raises(ValueError, match="free resolved"):
            _project(particles)
        particles.charge[0, 0] = 0
        particles.masses[0, 0] = _CUTOFF
        with pytest.raises(ValueError, match="free resolved"):
            _project(particles)
    else:
        particles.masses[0, 0] = _CUTOFF
        npt.assert_array_equal(
            _project(particles).values["number", "rain"], [1]
        )


@pytest.mark.parametrize("kind", _KINDS)
def test_mixed_selection_is_explicit_and_requires_liquid(kind):
    """Wet haze cannot be inferred from water alone."""
    particles, options = _mixed(kind)
    for invalid in (None, np.ones(4, dtype=bool), np.ones((3, 4))):
        options["eligible"] = invalid
        with pytest.raises(ValueError, match="eligible"):
            _project(particles, **options)
    options["eligible"] = np.ones((3, 4), dtype=bool)
    before = particles.masses.copy()
    with pytest.raises(ValueError, match="positive liquid"):
        _project(particles, **options)
    npt.assert_array_equal(particles.masses, before)


@pytest.mark.parametrize("index", [True, -1, 0, 3, 1.0, None])
def test_water_lane_is_explicit(index):
    """Do not infer the water lane from a common density."""
    particles, options = _mixed("discrete")
    options["water_index"] = index
    with pytest.raises(ValueError, match="water_index"):
        _project(particles, **options)


@pytest.mark.parametrize(
    "materials",
    [
        None,
        _MIXTURE[:-1],
        _MIXTURE[::-1],
        (("salt", 2100.0), ("water", 1000.0), ("salt", 2600.0)),
        ((" ", 2100.0), *_MIXTURE[1:]),
        (("salt",), *_MIXTURE[1:]),
        (("salt", 2100.0), ("water", 999.0), ("dust", 2600.0)),
    ],
)
def test_invalid_material_mapping(materials):
    """Reject unknown, ambiguous and inconsistent lanes."""
    particles, options = _mixed("discrete")
    options["materials"] = materials
    with pytest.raises(ValueError, match="material"):
        _project(particles, **options)


@pytest.mark.parametrize(
    "md",
    [
        1.0,
        np.array([1], dtype=np.int32),
        np.array([0.0]),
        np.array([-0.1]),
        np.array([np.inf]),
        np.array([np.nan]),
        np.ones((1, 1)),
        np.ones(2),
    ],
)
def test_invalid_dry_mass(md):
    """Never broadcast the normalization across boxes."""
    with pytest.raises(ValueError, match="dry_air_mass"):
        _project(_drops(), dry_air_mass=md)


@pytest.mark.parametrize("cutoff", [0.0, -1.0, np.inf, np.nan, True, [1.0]])
def test_invalid_threshold(cutoff):
    """The cutoff must be a positive finite scalar in kg."""
    with pytest.raises(ValueError, match="liquid_mass_cutoff"):
        _project(_drops(), liquid_mass_cutoff=cutoff)


def test_reject_unsupported_population():
    """Only ordinary count storage has a supported reduction."""
    with pytest.raises(TypeError, match="ParticleData"):
        _project(object())
    for kind in (None, "continuous_pdf", "statistical"):
        with pytest.raises(ValueError, match="particle_resolved or discrete"):
            _project(_drops(kind))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("density", 0.0),
        ("population", -1.0),
        ("masses", np.nan),
        ("volume", 0.0),
        ("charge", np.inf),
    ],
)
def test_revalidate_live_storage(field, value):
    """Projection must check native arrays even after construction."""
    particles = _drops()
    getattr(particles, field).flat[0] = value
    with pytest.raises(ValueError, match="physical values|volume"):
        _project(particles)


@pytest.mark.parametrize("count", [np.finfo(float).max, np.finfo(float).tiny])
def test_out_of_range_inventory(count):
    """Fail explicitly on overflow and underflow instead of losing a budget."""
    particles = _drops()
    particles.population.fill(count)
    particles.masses.fill(2.0 if count > 1 else 1e-30)
    with pytest.raises(ValueError, match="float64 range"):
        _project(particles)


def test_masked_inputs_cannot_supply_hidden_values():
    """The underlying bit of a missing selection must never select a drop."""
    particles = _drops()
    missing = np.ma.array([[False, True]], mask=[[False, True]])
    with pytest.raises(ValueError, match="masked"):
        _project(particles, eligible=missing)
    particles.population = np.ma.array(particles.population, mask=missing.mask)
    with pytest.raises(ValueError, match="masked"):
        _project(particles)
