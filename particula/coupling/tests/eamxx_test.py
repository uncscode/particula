"""Budget, feedback, periodic geometry and strided device-view regressions."""

from types import SimpleNamespace

import numpy as np
import pytest
from particula.coupling.eamxx import FEEDBACK, AlignedExchange, advance_ratios
from particula.coupling.eamxx_grid import (
    advect,
    air_transfers,
    overlap,
    project,
)
from scipy.io import netcdf_file


@pytest.fixture
def optical_inputs(tmp_path):
    """Write synthetic band edges for portable optical tests."""
    for kind, descriptor, count, limits in [
        ("sw", "g112", 14, (800.0, 38000.0)),
        ("lw", "g128", 16, (10.0, 3200.0)),
    ]:
        edges = np.linspace(*limits, count + 1)
        with netcdf_file(
            tmp_path / f"rrtmgp-data-{kind}-{descriptor}-210809.nc", "w"
        ) as nc:
            nc.createDimension("band", count)
            nc.createDimension("pair", 2)
            nc.createVariable("bnd_limits_wavenumber", "d", ("band", "pair"))[
                :
            ] = np.column_stack((edges[:-1], edges[1:]))
    return tmp_path


def initial():
    """Create a moist column with both occupied and unoccupied cells."""
    shape = (2, 3)
    n = np.full(shape, 1e8)
    n[0, 0] = 0
    mass = n * 6.283185307179586e-18
    fields = {
        "particula_num": n,
        "particula_mass": mass,
        "particula_vapor": np.full(shape, 1e-9),
        "T_mid": np.full(shape, 280.0),
        "p_mid": np.full(shape, 92000.0),
        "qv": np.full(shape, 0.01),
        "pseudo_density": np.full(shape, 1000.0),
        "pseudo_density_dry": np.full(shape, 990.0),
        "nccn": np.zeros(shape),
    }
    for k in FEEDBACK[1:]:
        fields[k] = np.zeros((2, 16 if k.endswith("lw") else 14, 3))
    return fields


def test_two_cell_oracle():
    """Transport counts and both masses twice across unequal cells."""
    before = np.array([2.0, 1.0]).reshape(2, 1, 1)
    ratios = (
        np.array([[80e6, 4e-9, 8e-9], [0.0, 0.0, 0.0]]).reshape(2, 1, 1, 3)
        / before[..., None]
    )
    transfers = (
        np.full_like(before, 0.25),
        np.zeros_like(before),
        np.zeros_like(before),
    )
    moved, _ = advect(ratios, before, before, transfers)
    expected = np.array([[70e6, 3.5e-9, 7e-9], [10e6, 0.5e-9, 1e-9]])
    np.testing.assert_allclose(
        (moved * before[..., None]).reshape(2, 3), expected, atol=0, rtol=1e-14
    )
    mass, gas = advance_ratios(*np.moveaxis(moved, -1, 0), -np.log(0.9), 1.0)
    moved[..., 1] = mass
    moved[..., 2] = gas
    again, _ = advect(moved, before, before, transfers)
    assert again[1, 0, 0, 2] == pytest.approx(1.4625e-9, rel=1e-14, abs=0)


def test_continuity_and_offset_overlap():
    """Preserve a uniform tracer under changing pressure and subcycling."""
    rng = np.random.default_rng(48)
    a = rng.uniform(2, 3, (4, 5, 6))
    b = rng.uniform(2, 3, a.shape)
    u = rng.normal(size=(*a.shape, 2))
    q = rng.random((*a.shape, 3))
    q[..., 0] = 1.0
    new, boundary = advect(q, a, b, air_transfers(a, b, u, [3.0, 2.0], 13.0))
    assert np.min(new) >= 0
    np.testing.assert_allclose(new[..., 0], 1.0, rtol=1e-14)
    np.testing.assert_allclose(
        (new * b[..., None] - q * a[..., None]).sum(axis=(0, 1, 2)),
        boundary,
        atol=1e-13,
    )
    weights = [overlap(n, 2, 0.5) for n in a.shape[:2]]
    fine = project(*weights, a)
    np.testing.assert_allclose(fine.sum(axis=(0, 1)) / 4, a.sum(axis=(0, 1)))
    same, _ = advect(q, a, a, air_transfers(a, a, u * 0, [3.0, 2.0], 1.0))
    np.testing.assert_allclose(same, q, rtol=2e-16)


def test_replay_and_controlled_feedback(optical_inputs):
    """Check units, bounds and replay of five feedback fields."""
    a = AlignedExchange(
        "active", optical_inputs, 0, [2, 9], optical_inputs, 0.002
    )
    fields = initial()
    total = fields["particula_mass"] + fields["particula_vapor"]
    a.step("1", 30.0, fields)
    np.testing.assert_allclose(
        fields["particula_mass"] + fields["particula_vapor"], total, atol=0
    )
    assert fields["nccn"][0, 0] == 0
    assert fields["nccn"][1, 1] == pytest.approx(1e8 * 100 / 99)
    assert np.all(fields["aero_tau_lw"][0, :, 0] == 0)
    assert np.all(fields["aero_tau_sw"][1] > 0)
    assert np.all((fields["aero_ssa_sw"] >= 0) & (fields["aero_ssa_sw"] <= 1))
    AlignedExchange(
        "record", optical_inputs, 0, [2, 9], optical_inputs, 0
    ).step("1", 30, fields)
    replay = AlignedExchange(
        "replay", optical_inputs, 0, [2, 9], optical_inputs, 0
    )
    copied = initial()
    replay.step("1", 30, copied)
    for key in FEEDBACK:
        np.testing.assert_array_equal(copied[key], fields[key])
    with pytest.raises(ValueError, match="grid or timestep"):
        AlignedExchange(
            "replay", optical_inputs, 0, [2, 9], optical_inputs, 0
        ).step("1", 60, copied)


def test_cuda_strided_exchange(optical_inputs):
    """Compare borrowed CUDA fields and protect surrounding storage."""
    import warp as wp
    from particula.coupling.eamxx_device import DeviceExchange

    if not wp.is_cuda_available():
        pytest.skip("requires an actual CUDA device")
    fields = initial()
    # Each field starts one element into its allocation, with trailing level padding.
    owners, views = {}, {}
    for key, array in fields.items():
        padded = np.full((*array.shape[:-1], array.shape[-1] + 3), -777.0)
        padded[..., 1:-2] = array
        data = wp.array(padded, dtype=wp.float64, device="cuda:0")
        owners[key] = data
        views[key] = SimpleNamespace(
            dtype=array.dtype,
            shape=array.shape,
            strides=padded.strides,
            ctypes=SimpleNamespace(data=data.ptr + 8),
        )
    active = AlignedExchange(
        "active", optical_inputs, 0, [2, 9], optical_inputs, 0.002
    )
    active.step("1", 30.0, fields)
    DeviceExchange(optical_inputs, 0.002, 0).step("1", 30.0, views)
    for key, data in owners.items():
        got = data.numpy()
        np.testing.assert_allclose(
            got[..., 1:-2], fields[key], rtol=2e-13, atol=1e-26
        )
        assert np.all(got[..., 0] == -777.0) and np.all(got[..., -2:] == -777.0)


def test_persistent_fine_grid_in_still_air(tmp_path):
    """Keep unresolved number contrast and reject angular coordinates."""
    from particula.coupling.eamxx_grid import PeriodicPlane

    comm = SimpleNamespace(allgather=lambda x: [x])
    coords = np.array([12500.0, 37500.0])
    x, y = (v.ravel() for v in np.meshgrid(coords, coords, indexing="ij"))
    with pytest.raises(ValueError, match="Cartesian"):
        PeriodicPlane(comm, x / 1000, y / 1000, 2, 0.5)
    grid = PeriodicPlane(comm, x, y, 2, 0.5)
    fields = {
        k: np.tile(v, (2,) + (1,) * (v.ndim - 1)) for k, v in initial().items()
    }
    fields["horiz_winds"] = np.zeros((4, 2, 3))

    def optics(data):
        n = data["particula_num"]
        sw = np.broadcast_to(n[:, None, :], (n.shape[0], 14, n.shape[1]))
        lw = np.broadcast_to(n[:, None, :], (n.shape[0], 16, n.shape[1]))
        return dict(
            zip(
                FEEDBACK,
                (n, sw, np.ones_like(sw), np.zeros_like(sw), lw),
                strict=True,
            )
        )

    grid.step(fields, 30.0, 0.0, optics)
    # A variation introduced on the fine grid must outlive its coarse archive.
    grid.ratios[::2] *= 1.25
    expected = grid.ratios.copy()
    fields["particula_num"][:] = 0.0
    grid.step(fields, 30.0, 0.0, optics)
    np.testing.assert_allclose(grid.ratios, expected, rtol=3e-16, atol=0)
