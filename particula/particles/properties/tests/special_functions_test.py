"""Independent checks of the dimensionless Debye integral."""

import numpy as np
import pytest
from particula.particles import get_debye_function
from scipy.integrate import quad
from scipy.special import zeta


def _reference(x, n):
    """Integrate in the original coordinate without exponential overflow."""
    if x == 0:
        return 1.0

    def integrand(t):
        if t < 0:
            return t**n / np.expm1(t)
        return t**n * np.exp(-t) / -np.expm1(-t)

    integral, _ = quad(
        integrand,
        0,
        x,
        # Resolve the near-zero contribution beside the large polynomial tail.
        points=[-32] if x < -32 else None,
        epsabs=0,
        epsrel=1e-12,
    )
    return n * integral / x**n


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize(
    "x", [-1000.0, -2.0, 0.0, 1e-10, 1.0, 10.0, 100.0, 1000.0]
)
def test_debye_scalar(x, n):
    """Resolve the first interval and the tail for scalar arguments."""
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        result = get_debye_function(x, n=n)
    assert np.isscalar(result)
    if x == 0:
        assert result == 1.0
    np.testing.assert_allclose(result, _reference(x, n), rtol=1e-12, atol=0)


@pytest.mark.parametrize("n", [1, 2])
def test_debye_array(n):
    """Mixed scales and zero limits are independent across array entries."""
    values = np.array([[0.0, 1e-10, 1.0], [2.0, 3.0, 1000.0]])
    expected = np.array([_reference(x, n) for x in values.flat]).reshape(
        values.shape
    )
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        result = get_debye_function(values, n=n)
    assert result.shape == values.shape
    assert result[0, 0] == 1.0
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("n, numerator", [(1, np.pi**2 / 6), (2, 4 * zeta(3))])
def test_debye_large_argument(n, numerator):
    """At 1e10 the omitted tail of the complete integral is negligible."""
    result = get_debye_function(1e10, n=n)
    np.testing.assert_allclose(result, numerator / 1e10**n, rtol=1e-12, atol=0)


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize(
    "x, points", [(1e-10, 10000), (1.0, 100), (1000.0, 100)]
)
def test_debye_integration_points(n, x, points):
    """Check user-selected resolution across short and long intervals."""
    result = get_debye_function(x, integration_points=points, n=n)
    np.testing.assert_allclose(result, _reference(x, n), rtol=1e-12, atol=0)


@pytest.mark.parametrize("n, points", [(0, 1000), (-1, 1000), (1, 0), (1, -1)])
def test_debye_invalid_parameters(n, points):
    """A nonpositive order or empty quadrature cannot define the integral."""
    with pytest.raises(ValueError, match="positive"):
        get_debye_function(1.0, integration_points=points, n=n)


@pytest.mark.parametrize("x", [np.nan, np.inf, -np.inf])
def test_debye_nonfinite(x):
    """Reject nonfinite values before computing the tail cutoff."""
    with pytest.raises(ValueError, match="finite"):
        get_debye_function(x)


@pytest.mark.parametrize("values", [np.array(0.0), np.empty((2, 0))])
def test_debye_array_shape(values):
    """Zero-dimensional and empty arrays retain all axes."""
    result = get_debye_function(values)
    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, np.ones_like(values))
