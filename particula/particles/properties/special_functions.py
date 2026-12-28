"""Special non-standard functions for aerosol properties."""

from operator import index
from typing import Union

import numpy as np
from numpy.typing import NDArray
from scipy.special import exprel, gammainccinv

from particula.util.validate_inputs import validate_inputs

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(8)


@validate_inputs(
    {
        "variable": "finite",
    }
)
def get_debye_function(
    variable: Union[float, NDArray[np.float64]],
    integration_points: int = 1000,
    n: int = 1,
) -> Union[float, NDArray[np.float64]]:
    """Return the dimensionless Debye function Dₙ(x), with Dₙ(0) = 1.

    For nonzero x, Dₙ(x) = (n / xⁿ) ∫₀ˣ tⁿ / (exp(t) − 1) dt.

    Args:
        variable: Finite dimensionless upper limit x, scalar or array.
        integration_points: Positive quadrature point count, rounded up to
            complete panels of eight Gauss–Legendre nodes.
        n: Positive integer order of the Debye function.

    Returns:
        Dimensionless scalar or array with the same shape as the input.

    Raises:
        ValueError: If x is nonfinite or either count is nonpositive.

    Examples:
        ```py
        import numpy as np
        import particula as par

        print(f"{par.particles.get_debye_function(1.0):.9f}")
        # 0.777504634
        print(f"{par.particles.get_debye_function(1.0, n=2):.9f}")
        # 0.707878476
        print(par.particles.get_debye_function(np.array([0., 1., 2., 3.])))
        # [1.         0.77750463 0.60694728 0.48043522]
        ```

    References:
        - [Wolfram MathWorld: Debye Functions](https://mathworld.wolfram.com/DebyeFunctions.html)
    """
    n = index(n)
    integration_points = index(integration_points)
    if n < 1 or integration_points < 1:
        raise ValueError("n and integration_points must be positive.")

    x = np.asarray(variable, dtype=np.float64)
    magnitude = np.abs(x)
    # Beyond this limit the fraction of the complete integral remaining
    # is bounded by the gamma tail since 1/(1-exp(-t)) decreases with t.
    cutoff = gammainccinv(n + 1, np.finfo(float).eps)
    upper = np.minimum(magnitude, cutoff)
    scale = np.divide(
        upper, magnitude, out=np.ones_like(x), where=magnitude != 0
    )

    # Set t = upper * u. The normalized integrand uses 1/exprel(t) =
    # t/expm1(t), including its removable limit at t = 0.
    panels = (integration_points + 7) // 8
    u = (np.arange(panels)[:, None] + (_NODES + 1) / 2) / panels
    weights = n * u ** (n - 1) * _WEIGHTS / (2 * panels)
    integral = np.sum(
        weights.ravel() / exprel(upper[..., None] * u.ravel()), axis=-1
    )
    # D_n(-x) = D_n(x) + nx/(n+1) for positive x.
    result = scale**n * integral - (n / (n + 1)) * np.minimum(x, 0)
    result = np.where(x == 0, 1.0, result)
    return float(result) if np.isscalar(variable) else result
