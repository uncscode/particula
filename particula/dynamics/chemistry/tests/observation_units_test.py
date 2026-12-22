"""Physical units and partially observed Gaussian chemistry measurements."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from particula.dynamics.chemistry.observations import ObservationSeries


def test_missing_total_retains_marginal_channel_covariance():
    """Missing a derived total leaves both constituent uncertainties intact.

    NIST/SEMATECH (2012), §6.5.4.2, https://doi.org/10.18434/M32189.
    Synthetic errors A and B in nmol/m³ have variances 4 and 9 and
    covariance -1. The exact sum has variance 11 and covariances 3 and 8.
    The full matrix is singular, but each observed pair has determinant
    35. Omitting a channel marginalizes it without fixing its error to zero.
    For residuals (2,1) the inverse covariance gives (19,6)/35, so the
    penalty is 22/35. Replacing either component by the sum preserves
    density (unit absolute Jacobian). By the chain rule the gradient
    for the retained component becomes its old entry minus the other's.
    """
    series = ObservationSeries.create(
        [0, 2, 7],
        [[4, np.nan, 3], [4, 7, np.nan], [np.nan, 7, 3]],
        [[4, 3, -1], [3, 11, 8], [-1, 8, 9]],
    )
    for row, (indices, marginal) in enumerate(
        [
            ([0, 2], [[4, -1], [-1, 9]]),
            ([0, 1], [[4, 3], [3, 11]]),
            ([1, 2], [[11, 8], [8, 9]]),
        ]
    ):
        assert_array_equal(series.indices[row], indices)
        factor = series.factors[row]
        assert_allclose(factor @ factor.T, marginal, rtol=2e-14, atol=0)

    loss, gradient = series.loss([[6, 10, 4]] * 3)
    assert_allclose(
        loss,
        3 * (22 / 35 + np.log(2 * np.pi * np.sqrt(35))),
        rtol=2e-14,
        atol=0,
    )
    assert_allclose(
        gradient,
        np.array([[19, 0, 6], [13, 6, 0], [0, 19, -13]]) / 35,
        rtol=2e-14,
        atol=0,
    )


def test_likelihood_density_and_gradient_change_with_mass_units():
    """Changing one channel's units rescales density and sensitivity.

    NIST/SEMATECH (2012), §6.5.4.2, https://doi.org/10.18434/M32189.
    In synthetic µg/m³ and nmol/m³ channels, C has determinant 16 and
    C(1,1)ᵀ = (2,3)ᵀ, the prediction residual. Hence the gradient is
    (1,1) and the quadratic penalty is 5/2. Converting µg to kg multiplies
    the density and the first derivative of the negative log likelihood
    by 1e9. The dimensionless quadratic penalty stays fixed.
    """
    for scale in (1.0, 1e-9):
        series = ObservationSeries.create(
            [2],
            [[5 * scale, 7]],
            [[4 * scale**2, -2 * scale], [-2 * scale, 5]],
        )
        loss, gradient = series.loss([[7 * scale, 10]])
        assert_allclose(
            loss, 2.5 + np.log(8 * np.pi * scale), rtol=2e-14, atol=0
        )
        assert_allclose(gradient, [[1 / scale, 1]], rtol=2e-14, atol=0)
