"""Test per-bin coagulation rates and their observed uses."""

import numpy as np
import pytest
from particula import citations, dynamics
from particula.dynamics.coagulation import coagulation_rate

CONCENTRATION = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
KERNEL = np.array(
    [
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
        [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4],
        [0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1],
        [0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8],
        [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        [0.6, 1.2, 1.8, 2.4, 3.0, 3.6, 4.2],
        [0.7, 1.4, 2.1, 2.8, 3.5, 4.2, 4.9],
    ]
)
RADIUS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])


def test_discrete_loss():
    """Test the discrete_loss function with predefined concentration and kernel
    values.
    """
    result = coagulation_rate.get_coagulation_loss_rate_discrete(
        CONCENTRATION, KERNEL
    )
    expected = np.array([14.0, 56.0, 126.0, 224.0, 350.0, 504.0, 686.0])
    np.testing.assert_almost_equal(result, expected, decimal=6)


def test_discrete_gain():
    """Test the discrete_gain function with predefined concentration and kernel
    values.
    """
    result = coagulation_rate.get_coagulation_gain_rate_discrete(
        RADIUS, CONCENTRATION, KERNEL
    )
    expected = np.array(
        [
            8.88984299e-02,
            8.07430616e-01,
            4.71791309e00,
            1.83365875e01,
            5.45636475e01,
            1.33885983e02,
            2.86922649e02,
        ]
    )
    np.testing.assert_almost_equal(result, expected, decimal=6)


def test_continuous_loss():
    """Test the continuous_loss function with predefined radius, concentration,
    and kernel values.
    """
    result = coagulation_rate.get_coagulation_loss_rate_continuous(
        RADIUS, CONCENTRATION, KERNEL
    )
    expected = np.array([1.15, 4.6, 10.35, 18.4, 28.75, 41.4, 56.35])
    np.testing.assert_almost_equal(result, expected, decimal=6)


def test_continuous_gain():
    """Test the continuous_gain function with predefined radius, concentration,
    and kernel values.
    """
    result = coagulation_rate.get_coagulation_gain_rate_continuous(
        RADIUS, CONCENTRATION, KERNEL
    )
    expected = np.array(
        [
            8.88984299e-03,
            8.07430616e-02,
            4.71791309e-01,
            1.83365875e00,
            5.45636475e00,
            1.33885983e01,
            2.86922649e01,
        ]
    )
    np.testing.assert_almost_equal(result, expected, decimal=6)


@pytest.mark.parametrize(
    "mode, leaf", [("optimized", "contraction"), ("reference", "outer")]
)
def test_supplied_kernel_loss(mode, leaf):
    """Sum over incoming partners separately for each bin."""
    counts = np.array([2e6, 3e6])
    kernel = 1e-15 * np.array([[1.0, 4.0], [4.0, 2.0]])
    with citations.collect() as run:
        loss = dynamics.get_coagulation_loss_rate_discrete(
            counts, kernel, algorithm_mode=mode
        )
    expected = [
        n * sum(counts[i] * kernel[i, j] for i in range(2))
        for j, n in enumerate(counts)
    ]
    np.testing.assert_allclose(loss, expected, rtol=1e-14, atol=0)
    assert run.cite().snapshots()[0].data()["observed"] == [
        f"coagulation.discrete.loss.{leaf}"
    ]


def test_supplied_kernel_gain():
    """A constant radius density gives a constant spline on unequal bins."""
    radius = 1e-9 * np.array([10.0, 20.0, 40.0, 70.0])
    width = 1e-9 * np.array([10.0, 20.0, 30.0, 30.0])
    density = 2e14  # m⁻⁴
    kernel = 3e-15  # m³/s
    with citations.collect() as run:
        gain = dynamics.get_coagulation_gain_rate_discrete(
            radius, density * width, np.full((4, 4), kernel)
        )
    # t = r_small / r. Integrate (1 - t³)^(-2/3) in three panels.
    step = 2 ** (-1 / 3) / 3
    integral = step * sum(
        weight * (1 - (i * step) ** 3) ** (-2 / 3)
        for i, weight in enumerate([0.5, 1, 1, 0.5])
    )
    expected = kernel * density**2 * radius * width * integral
    np.testing.assert_allclose(gain, expected, rtol=1e-13, atol=0)
    assert run.cite().snapshots()[0].data()["observed"] == [
        "coagulation.discrete.gain.spline"
    ]


def test_zero_kernel_still_computes_both_rates():
    """A broadcast concentration and zero kernel still evaluate the rates."""
    kernel = np.zeros_like(KERNEL)
    with citations.collect() as run:
        loss = dynamics.get_coagulation_loss_rate_discrete(
            CONCENTRATION, kernel
        )
        gain = dynamics.get_coagulation_gain_rate_discrete(RADIUS, 2.0, kernel)
    np.testing.assert_array_equal(loss, 0.0)
    np.testing.assert_array_equal(gain, 0.0)
    assert run.cite().snapshots()[0].data()["observed"] == [
        "coagulation.discrete.gain.spline",
        "coagulation.discrete.loss.contraction",
    ]


def test_scalar_loss_fallback_and_rejected_gain():
    """A failed spline fit cannot add gain to a completed one-bin loss."""
    with citations.collect() as run:
        loss = dynamics.get_coagulation_loss_rate_discrete(2.0, np.ones((1, 1)))
        with pytest.raises(ValueError, match="increasing"):
            dynamics.get_coagulation_gain_rate_discrete(
                RADIUS[::-1], CONCENTRATION, KERNEL
            )
    np.testing.assert_array_equal(loss, [4.0])
    assert run.cite().snapshots()[0].data()["observed"] == [
        "coagulation.discrete.loss.outer"
    ]
