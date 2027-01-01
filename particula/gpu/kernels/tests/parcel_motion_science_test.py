"""Signed, exact kinematics for the parcel face-arrival and drift kernels."""

import numpy as np
import warp as wp

from particula.dynamics.tests.parcel_fixtures import (
    parcel_device_fixture,  # noqa: F401
)
from particula.gpu.kernels.parcel_motion import (
    _displace_flights,
    arrivals,
    displace,
)


def test_arrivals_selects_the_outward_face_and_leaves_stationary_axes(device):
    """The signed distance to the outward face divided by speed is seconds."""
    opts = {"dtype": wp.float64, "device": device}
    pos = wp.array([[2.0, -0.5, 7.0], [0.0, 4.0, 1.0]], **opts)
    velocity = wp.array([[2.0, -2.0, 0.0], [-1.0, 0.0, 4.0]], **opts)
    lo = wp.array([[-1.0, -3.5, 2.0], [0.0, 1.0, 0.0]], **opts)
    hi = wp.array([[6.0, 4.0, 9.0], [3.0, 5.0, 6.0]], **opts)
    times = wp.empty((2, 3), **opts)

    wp.launch(
        arrivals,
        (2, 3),
        [pos, velocity, lo, hi, float("inf")],
        [times],
        device=device,
    )

    # Includes an already-contacting outward face and two zero-velocity lanes.
    np.testing.assert_array_equal(
        times.numpy(), [[2.0, 1.5, np.inf], [0.0, np.inf, 1.25]]
    )


def test_displace_advances_each_signed_component_over_the_supplied_time(device):
    """Integrate constant m/s drift over a fractional second on two slots."""
    opts = {"dtype": wp.float64, "device": device}
    position = wp.array([[-2.0, 1.0, 4.0], [2.0, -3.0, 0.5]], **opts)
    velocity = wp.array([[0.0, -2.0, 0.25], [4.0, 0.0, -1.0]], **opts)
    result = wp.empty((2, 3), **opts)

    wp.launch(
        displace, (2, 3), [position, velocity, 0.5], [result], device=device
    )

    np.testing.assert_array_equal(
        result.numpy(), [[-2.0, 0.0, 4.125], [4.0, -3.0, 0.0]]
    )


def test_flight_durations_match_separate_device_steps(device):
    """Each row must round as it would in a launch with its own duration."""
    opts = {"dtype": wp.float64, "device": device}
    y = np.nextafter(2.0**-53, 1.0)
    position = wp.array([[0, y, 0.5], [1, 2, 3]], **opts)
    velocity = wp.array([[1, 1 + 2.0**-27, 0], [-3, 0, 2]], **opts)
    durations = [1 - 2.0**-27, 0.25]
    mixed = wp.empty((2, 3), **opts)
    wp.launch(
        _displace_flights,
        (2, 3),
        [position, velocity, wp.array(durations, **opts)],
        [mixed],
        device=device,
    )
    actual = mixed.numpy()
    shared = wp.empty((2, 3), **opts)
    for i, dt in enumerate(durations):
        wp.launch(
            displace, (2, 3), [position, velocity, dt], [shared], device=device
        )
        np.testing.assert_array_equal(actual[i], shared.numpy()[i])
