"""Hand-counted circulation on a synthetic rectangular cavity export."""

import json

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from particula.coupling.cavity_replay import (
    _cell_mapping,
    _face_rates,
    map_cavity,
)
from particula.coupling.grid import FlowGrid
from particula_docs import documentation_path

_SHAPE = (3, 2, 1)
_BOUNDS = ((-3, 3), (2, 10), (1, 1.5))
_IDS = (42, 7, 83, 19, 61, 5)
# Each pair of rows is one column, south then north.
_CENTERS = np.array([[x, y, 1.25] for x in (-2, 0, 2) for y in (4, 8)])
_NATIVE = [3, 0, 5, 4, 1, 2]


def _cells():
    """Give the six 4 m³ cells unrelated IDs and file order."""
    return {
        "cell_id": np.array(_IDS)[_NATIVE],
        "centres": _CENTERS[_NATIVE],
        "volumes": np.full(6, 4.0),
    }


def test_cell_mapping_uses_physical_centres_and_slice_thickness():
    """Locate synthetic cells from shifted origins and check physical volume.

    Particula (2026), conservative forcing and independent CFD replay
    https://github.com/uncscode/particula/blob/445d58149a8ff04ac2803f7d4b391fe05fbb0aa6/docs/theory/dynamics/prescribed-transport.md#conservative-forcing-and-independent-cfd-replay
    A 2 by 4 m footprint extends only 0.5 m into the page. Treating it as
    unit depth doubles one inventory. A displaced center also invalidates
    the mapping even when it remains inside the same logical cell.
    """
    grid = FlowGrid(_SHAPE, _BOUNDS)
    cells = _cells()
    lookup, order = _cell_mapping(grid, cells)
    assert lookup == {42: 0, 7: 1, 83: 2, 19: 3, 61: 4, 5: 5}
    assert_array_equal(order, [1, 4, 5, 0, 3, 2])
    cells["volumes"][4] = 8.0
    with pytest.raises(ValueError, match="centres or volumes"):
        _cell_mapping(grid, cells)
    cells = _cells()
    cells["centres"][2, 1] += 0.125
    with pytest.raises(ValueError, match="centres or volumes"):
        _cell_mapping(grid, cells)


def _faces():
    """List interior faces by owner, neighbor, outward area and signed rate."""
    interior = [
        (0, 2, (2, 0, 0), 0.25),
        (4, 2, (-2, 0, 0), -0.75),
        (1, 3, (2, 0, 0), -0.25),
        (5, 3, (-2, 0, 0), 0.75),
        (1, 0, (0, -1, 0), 0.25),
        (2, 3, (0, 1, 0), -0.5),
        (4, 5, (0, 1, 0), 0.75),
    ]
    faces = [
        (_IDS[i], _IDS[j], area, (_CENTERS[i] + _CENTERS[j]) / 2, rate, 0)
        for i, j, area, rate in interior
    ]
    for owner, (x, y, z) in zip(_IDS, _CENTERS, strict=True):
        if x == -2:
            faces.append((owner, -1, (-2, 0, 0), (-3, y, z), 0, 2))
        elif x == 2:
            faces.append((owner, -1, (2, 0, 0), (3, y, z), 0, 2))
        if y == 4:
            faces.append((owner, -1, (0, -1, 0), (x, 2, z), 0, 2))
        else:
            faces.append((owner, -1, (0, 1, 0), (x, 10, z), 0, 1))
        for sign in (-1, 1):
            faces.append(
                (owner, -1, (0, 0, 8 * sign), (x, y, z + 0.25 * sign), 0, 3)
            )
    keys = (
        "owner",
        "neighbour",
        "area_vectors",
        "face_centres",
        "phi",
        "patch",
    )
    return dict(zip(keys, zip(*faces, strict=True), strict=True))


# Physical directions W E S N bottom top. Rates in m³/s.
_CIRCULATION = np.array(
    [
        [0, 0.25, 0, -0.25, 0, 0],
        [0, -0.25, 0.25, 0, 0, 0],
        [-0.25, 0.75, 0, -0.5, 0, 0],
        [0.25, -0.75, 0.5, 0, 0, 0],
        [-0.75, 0, 0, 0.75, 0, 0],
        [0.75, 0, -0.75, 0, 0, 0],
    ]
)
_EXCHANGE = (
    np.array(
        [
            [0, 4, 0, 1, 0, 0],
            [0, 4, 1, 0, 0, 0],
            [4, 4, 0, 1, 0, 0],
            [4, 4, 1, 0, 0, 0],
            [4, 0, 0, 1, 0, 0],
            [4, 0, 1, 0, 0, 0],
        ]
    )
    / 16
)


def test_face_rates_superpose_two_unequal_circulations():
    """Opposing return paths subtract while diffusion stays symmetric.

    Particula (2026), outward flux and shared exchange conventions
    https://github.com/uncscode/particula/blob/445d58149a8ff04ac2803f7d4b391fe05fbb0aa6/docs/theory/dynamics/prescribed-transport.md#conservative-forcing-and-independent-cfd-replay
    Synthetic counterclockwise loops carry 1/4 and 3/4 m³/s. Their
    common leg carries 1/2 m³/s south. A unit concentration contrast
    across distance L drives diffusive exchange D A/L. At D=1/4 m²/s,
    east-west faces give (1/4)(2/2) and north-south (1/4)(1/4) m³/s.
    """
    lookup = {key: row for row, key in enumerate(_IDS)}
    rates, exchange = _face_rates(
        FlowGrid(_SHAPE, _BOUNDS), _faces(), lookup, 0.25
    )
    assert_array_equal(rates, _CIRCULATION)
    assert_array_equal(exchange, _EXCHANGE)


def test_map_cavity_integrates_each_accepted_interval_in_native_units():
    """Separate synthetic rates, concentrations and air diagnostics.

    Particula (2026), cavity schema and frozen owner-outward rates
    https://github.com/uncscode/particula/blob/445d58149a8ff04ac2803f7d4b391fe05fbb0aa6/docs/data/prescribed-flow-cavity/cavity.json
    Use only the format of the published export. Each constant m³/s
    rate sweeps half then one and a half times its numerical value in
    m³. The three conservative kg/m³ histories stay instantaneous.
    Kinematic pressure (m²/s²) cannot replace background pressure (Pa).
    """
    path = documentation_path() / "data/prescribed-flow-cavity/cavity.json"
    schema = json.loads(path.read_text())
    metadata = {
        key: schema[key]
        for key in ("schema", "units", "patches", "phi_convention")
    }
    metadata.update(
        solver="synthetic",
        shape=_SHAPE,
        bounds=_BOUNDS,
        first_step=7,
        last_step=9,
        diffusivity_m2_s=0.25,
        temperature_K=288,
        pressure_Pa=98000,
        vapor_kg_per_kg_dry_air=0.007,
    )
    velocity = (
        np.array(
            [
                [1, -1, 0],
                [-2, -1, 0],
                [3, -2, 0],
                [-4, -2, 0],
                [5, 3, 0],
                [-6, 3, 0],
            ]
        )
        / 16
    )
    initial = np.array([16, 0, 0, 0, 0, 0])
    scalar = np.array([initial, [13, 1, 2, 0, 0, 0], [8, 2, 3, 1, 2, 0]]) / 1024
    half = np.array([initial, [12, 1, 3, 0, 0, 0], [7, 2, 3, 1, 2, 1]]) / 1024
    fine = np.array([initial, [14, 1, 1, 0, 0, 0], [9, 2, 2, 1, 1, 1]]) / 1024
    data = dict(
        **_cells(),
        **_faces(),
        step=[7, 8, 9],
        time=[3, 3.5, 5],
        delta_t=[0.5, 1.5],
        velocity=velocity[_NATIVE],
        kinematic_pressure=np.arange(6),
        scalar=scalar[:, _NATIVE],
        half_step=half[:, _NATIVE],
        fine_restricted=fine[:, _NATIVE],
    )
    case = map_cavity(metadata, data)
    assert_array_equal(case.concentration, scalar)
    assert_array_equal(case.half_step, half)
    assert_array_equal(case.fine_restricted, fine)
    assert_array_equal(case.forcing.times, [3, 3.5, 5])
    for frame, seconds in zip(case.forcing.frames, (0.5, 1.5), strict=True):
        assert_array_equal(frame.transfer, _CIRCULATION * seconds)
        assert_array_equal(frame.mixing, _EXCHANGE * seconds)
        assert_array_equal(frame.speed, velocity)
        assert_array_equal(frame.air[:, :3], velocity)
        assert_array_equal(frame.air[:, 3:], [[288, 98000, 0.007]] * 6)
        assert_array_equal(frame.diffusivity, np.full((6, 3), 0.25))
