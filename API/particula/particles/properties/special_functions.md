# particula.particles.properties.special_functions

*module*

Special non-standard functions for aerosol properties.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/special_functions.py#L1-L1)

## particula.particles.properties.special_functions.get_debye_function

*function*

```python
def get_debye_function(variable: Union[float, NDArray[np.float64]], integration_points: int = 1000, n: int = 1) -> Union[float, NDArray[np.float64]]
```

Return the dimensionless Debye function Dₙ(x), with Dₙ(0) = 1.

For nonzero x, Dₙ(x) = (n / xⁿ) ∫₀ˣ tⁿ / (exp(t) − 1) dt.

**Parameters**

- `variable` (`Union[float, NDArray[np.float64]]`) — Finite dimensionless upper limit x, scalar or array.
- `integration_points` (`int`) (default: `1000`) — Positive quadrature point count, rounded up to complete panels of eight Gauss–Legendre nodes.
- `n` (`int`) (default: `1`) — Positive integer order of the Debye function.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Dimensionless scalar or array with the same shape as the input.

**Raises**

- `ValueError` — If x is nonfinite or either count is nonpositive.

**Examples**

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

> **References**
>
> - [Wolfram MathWorld: Debye Functions](https://mathworld.wolfram.com/DebyeFunctions.html)

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/special_functions.py#L15-L83)
