"""Check native initialization against a fixed census before any evolution."""

from math import cbrt, fsum, pi

import numpy as np
import pytest
from particula.dynamics.coagulation.particle_resolved_step import (
    _super_droplet as sd,
)
from particula.dynamics.coagulation.particle_resolved_step.tests import (
    _super_droplet_fixtures as fixtures,
)
from particula.particles.particle_data_initialization import (
    create_resolved_particle_data,
)

_KG = 2.0**-40
# Allow a few fp64 ulps for material division, cube roots and squaring.
# Dyadic masses, counts and charges below require exact equality.
_RTOL = 2e-15


def _pass(box, collision):
    """Use a synthetic constant K [m³/s] small enough for all three layouts."""
    return sd._propose(
        box,
        temperature=293.15,
        pressure=101325.0,
        h=1.0,
        rng=collision,
        kernel=lambda left, right: np.full(left.size, 2.0**-11),
        kernel_bound=2.0**-11,
        allow_passive_charge=True,
    )


@pytest.mark.parametrize("volume", [0.25, 4.0])
@pytest.mark.parametrize("from_density", [False, True])
@pytest.mark.parametrize(
    ("slots", "expected"),
    [
        (fixtures.UNIFORM, ([33, 34, 34], [12, 12, 13], [1, 2, 2])),
        (fixtures.TAIL_RESOLVED, ([50, 51], [18, 19], [1] * 5)),
        (None, ([1] * 101, [1] * 37, [1] * 5)),
    ],
)
def test_finite_census(slots, expected, volume, from_density):
    """Both allocations and the explicit twin must match the same census."""
    layout, collision = fixtures.streams(73)
    box = fixtures.finite_box(
        slots, rng=layout, volume=volume, from_density=from_density
    )
    assert box.distribution_type == "particle_resolved"
    for array in (
        box.population,
        box.masses,
        box.charge,
        box.density,
        box.volume,
    ):
        assert array.dtype == np.float64 and array.flags.owndata
    np.testing.assert_array_equal(box.volume, [volume])
    np.testing.assert_array_equal(box.density, [2000, 1000])
    w, mass, charge = box.population[0], box.masses[0], box.charge[0]
    np.testing.assert_array_equal(np.flatnonzero(w == 0), [1, len(w) - 1])
    np.testing.assert_array_equal(mass[w == 0], 0)
    np.testing.assert_array_equal(charge[w == 0], 0)

    # Compare multiplicities within each joint composition/charge class.
    # This detects swaps even between the two equal-radius small classes.
    for q, lane, weights in zip(
        (1, -2, 3), ([4, 1], [2, 2], [128, 384]), expected, strict=True
    ):
        mask = charge == q
        np.testing.assert_array_equal(np.sort(w[mask]), weights)
        np.testing.assert_array_equal(
            mass[mask], np.tile(lane, (len(weights), 1)) * _KG
        )
    assert np.count_nonzero(w) == sum(map(len, expected))
    assert w.sum() == 143
    assert w @ charge == 42
    np.testing.assert_array_equal(box.number_density, [143 / volume])
    np.testing.assert_array_equal(
        box.species_mass_inventory, np.array([[1118, 2095]]) * _KG
    )
    assert w @ box.total_mass[0] == 3213 * _KG
    _check_geometry(box)

    # Admission must see the extensive weights, independent of input units.
    result = _pass(box, collision)
    assert result.diagnostics.members == 143
    assert result.diagnostics.active_before == np.count_nonzero(w)
    assert result.diagnostics.candidates == np.count_nonzero(w) // 2


def _check_geometry(box):
    """Check area [m²], second volume moment [m⁶] and the >40 µm tail."""
    # Additive volumes from the census in units of _KG / (1000 kg/m³).
    small, large = 3 * _KG / 1000, 448 * _KG / 1000
    expected_area = fsum(
        n * 4 * pi * cbrt(3 * x / (4 * pi)) ** 2
        for n, x in ((138, small), (5, large))
    )
    w, radius = box.population[0], box.radii[0]
    volumes = (box.masses[0] / box.density).sum(axis=1)
    np.testing.assert_allclose(
        [fsum(w * 4 * pi * radius**2), fsum(w * volumes**2)],
        [expected_area, 138 * small**2 + 5 * large**2],
        rtol=_RTOL,
        atol=0,
    )
    tail = radius > 40e-6
    assert w[tail].sum() == 5
    assert w[tail] @ box.masses[0, tail, 1] == 1920 * _KG


@pytest.mark.parametrize("slots", [(3, 3, 6), (3, 3, 0), (102, 1, 1)])
def test_impossible_occupancy(slots):
    """Never invent a large member or silently omit a populated group."""
    with pytest.raises(ValueError, match="occupied slots"):
        fixtures.finite_box(slots, rng=np.random.default_rng(7))


@pytest.mark.parametrize("volume", [0.25, 4.0])
def test_fractional_density_is_preserved_but_inadmissible(volume):
    """Even one ulp above an integer stays fractional through admission."""
    count = np.nextafter(2.0, 3.0)
    box = create_resolved_particle_data(
        masses=[_KG, _KG],
        density=1000.0,
        concentration=[count / volume, 1 / volume],
        concentration_units="1/m^3",
        volume=volume,
    )
    np.testing.assert_array_equal(box.population, [[count, 1]])
    _, collision = fixtures.streams(19)
    before = collision.bit_generator.state
    with pytest.raises(ValueError, match="exact integers"):
        _pass(box, collision)
    np.testing.assert_array_equal(box.population, [[count, 1]])
    assert collision.bit_generator.state == before


def test_layout_and_collision_streams():
    """Replay a layout without coupling its draw count to collision draws."""
    layout, collision = fixtures.streams(42)
    replay, other = fixtures.streams(42)
    assert layout.bit_generator.state != collision.bit_generator.state
    box = fixtures.finite_box(fixtures.UNIFORM, rng=layout)
    assert layout.bit_generator.state != replay.bit_generator.state
    assert collision.bit_generator.state == other.bit_generator.state
    twin_layout, twin_collision = fixtures.streams(42)
    fixtures.finite_box(None, rng=twin_layout)
    assert twin_layout.bit_generator.state != layout.bit_generator.state
    assert twin_collision.bit_generator.state == collision.bit_generator.state
    before = layout.bit_generator.state
    _pass(box, collision)
    assert layout.bit_generator.state == before
    assert collision.bit_generator.state != other.bit_generator.state

    # Consuming collision draws first leaves the same initialization.
    other.random(17)
    same = fixtures.finite_box(fixtures.UNIFORM, rng=replay)
    for field in ("population", "masses", "charge"):
        np.testing.assert_array_equal(getattr(box, field), getattr(same, field))
    assert replay.bit_generator.state == before
