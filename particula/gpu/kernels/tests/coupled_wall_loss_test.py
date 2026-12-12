"""Uniform horizontal electric drift on resolved and statistical Warp paths."""

from dataclasses import replace

import numpy as np
import pytest

from particula.dynamics import WallLoss, WallLossFactory
from particula.execution.prepared_processes import _wall_loss_plan
from particula.gpu.kernels.tests.wall_loss_native_test import (
    _assert_sink,
    _snapshot,
    _state,
)

wp = pytest.importorskip("warp")
pytestmark = pytest.mark.warp

from particula.gpu.kernels import _statistical_loss, wall_loss  # noqa: E402
from particula.gpu.statistical_loss import _chamber  # noqa: E402


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    """Use Warp CPU and hardware CUDA where available."""
    if request.param == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    return request.param


@pytest.fixture(
    params=["spherical", "cylindrical", "rectangular_x", "rectangular_y"]
)
def strategy(request):
    """Use unequal wall separations and signed fields in the native factory."""
    geometry, _, axis = request.param.partition("_")
    parameters = {
        "rectangular": dict(chamber_dimensions=(0.31, 1.3, 0.9)),
        "cylindrical": dict(chamber_radius=0.4, chamber_height=0.67),
        "spherical": dict(chamber_radius=0.6),
    }
    return WallLossFactory().get_strategy(
        "coupled_" + geometry,
        dict(
            **parameters[geometry],
            field_axis=axis or "y",
            wall_electric_field=-25000.0,
            wall_eddy_diffusivity=0.08,
            distribution_type="particle_resolved",
        ),
    )


@pytest.mark.parametrize("field", [0.0, -1e-8, 250.0, -25000.0, 1e7])
def test_coupled_device_coefficients(device, strategy, field):
    """Compare actual integrated device hazards at one second over size and sign."""
    strategy.wall_electric_field = field
    radius = np.geomspace(8e-9, 3e-6, 65)
    density = np.linspace(800.0, 1900.0, len(radius))
    charge = np.resize(np.array([-2, -1, 0, 1, 2]), len(radius))
    expected = strategy.compute_coefficient_from_arrays(
        radius, density, charge, 301.0, 85000.0
    )
    shape = (1, len(radius))
    status = wp.zeros(1, dtype=wp.int32, device=device)
    depth = wp.zeros(shape, dtype=wp.float64, device=device)
    wp.launch(
        _statistical_loss.integrated_loss,
        dim=shape,
        inputs=[
            _chamber(WallLoss(strategy), None),
            wp.array([301.0], dtype=wp.float64, device=device),
            wp.array([85000.0], dtype=wp.float64, device=device),
            wp.array(radius[None], dtype=wp.float64, device=device),
            wp.array(density[None], dtype=wp.float64, device=device),
            wp.array(charge[None], dtype=wp.int64, device=device),
            wp.ones(shape, dtype=wp.float64, device=device),
            1.0,
            depth,
            status,
        ],
        device=device,
    )
    wp.synchronize_device(device)
    assert status.numpy()[0] == 0
    np.testing.assert_allclose(depth.numpy()[0], expected, rtol=2e-12, atol=0)


@pytest.mark.stochastic
@pytest.mark.parametrize("selected", [False, True])
def test_resolved_coupled_survival(device, strategy, selected):
    """Predict 50% survival from CPU transport, preserving unselected boxes."""
    state = _state(device, "spherical")
    slots = 8192
    sample = state.cpu.masses[:, 1:2]
    state.p.masses = wp.array(
        np.repeat(sample, slots, axis=1), dtype=wp.float64, device=device
    )
    state.p.population = wp.full(
        (3, slots), 2.5, dtype=wp.float64, device=device
    )
    state.p.charge = wp.full((3, slots), -2.0, dtype=wp.float64, device=device)
    rate = strategy.compute_coefficient_from_arrays(
        state.cpu.radii[0, 1:2],
        state.cpu.effective_density[0, 1:2],
        np.array([-2.0]),
        298.15,
        101325.0,
    )[0]
    state.config = wall_loss.NeutralWallLossConfig(
        **_wall_loss_plan(strategy).values
    )
    state.kwargs.update(config=state.config, time_step=np.log(2) / rate)
    before = _snapshot(state)
    if selected:
        state.kwargs.pop("initialize_rng")
        wall_loss.wall_loss_selected_boxes_step_gpu(
            state.p,
            selected_boxes=wp.array([0, 2], dtype=wp.int32, device=device),
            **state.kwargs,
        )
    else:
        wall_loss.wall_loss_step_gpu(state.p, **state.kwargs)
    after = _snapshot(state)
    lost = _assert_sink(before, after)
    for row in [0, 2] if selected else [0, 1, 2]:
        assert abs(lost[row].sum() - slots / 2) < 6 * np.sqrt(slots / 4)
    if selected:
        assert not lost[1].any()
        assert before["rng"][1] == after["rng"][1]


@pytest.mark.parametrize(
    "changes",
    [
        dict(field_axis=None),
        dict(field_axis="z"),
        dict(wall_potential=1.0),
        dict(wall_electric_field=np.nan),
        dict(wall_electric_field=(1, 2, 3)),
        dict(mode="neutral"),
    ],
)
def test_invalid_coupled_controls_leave_state_untouched(device, changes):
    """Reject mixed field semantics before any particle or RNG writes."""
    state = _state(device, "rectangular")
    config = replace(state.config, mode="coupled", field_axis="x")
    state.kwargs.update(config=replace(config, **changes))
    before = _snapshot(state)
    with pytest.raises((TypeError, ValueError), match="field|potential"):
        wall_loss.wall_loss_step_gpu(state.p, **state.kwargs)
    for name, values in _snapshot(state).items():
        np.testing.assert_array_equal(values, before[name])
