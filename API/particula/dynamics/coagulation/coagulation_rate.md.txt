# particula.dynamics.coagulation.coagulation_rate

*module*

Coagulation rate calculations for particle populations.

This module defines discrete and continuous ways (via summation or
integration) to compute the gain and loss terms in coagulation
processes. Each function isolates specific calculation details,
allowing for easier testing and flexibility in usage.

> **References**
>
> - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric chemistry and
>   physics, Chapter 13, Equation 13.61.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_rate.py#L1-L1)

## particula.dynamics.coagulation.coagulation_rate.get_coagulation_gain_rate_continuous

*function*

```python
def get_coagulation_gain_rate_continuous(radius: Union[float, NDArray[np.float64]], concentration: Union[float, NDArray[np.float64]], kernel: NDArray[np.float64]) -> Union[float, NDArray[np.float64]]
```

Calculate the coagulation gain rate via continuous integration.

This function converts the distribution to a continuous form, then
uses RectBivariateSpline to interpolate and integrate:

- gain_rate(r) = ∫ kernel(r, r') × concentration(r) × concentration(r') dr'

**Parameters**

- `radius` (`Union[float, NDArray[np.float64]]`) — The particle radius array [m].
- `concentration` (`Union[float, NDArray[np.float64]]`) — The particle distribution.
- `kernel` (`NDArray[np.float64]`) — Coagulation kernel matrix.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The coagulation gain rate, in the shape of radius.

**Examples**

```py
import numpy as np
import particula as par

r = np.array([1e-7, 2e-7, 3e-7])
conc = np.array([1.0, 0.5, 0.2])
kern = np.ones((3, 3)) * 1e-9

gain_cont = par.dynamics.get_coagulation_gain_rate_continuous(
    r, conc, kern
)
print(gain_cont)
```

> **References**
>
> - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric chemistry and
>   physics, Chapter 13, Equation 13.61.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_rate.py#L222-L275)

## particula.dynamics.coagulation.coagulation_rate.get_coagulation_gain_rate_discrete

*function*

```python
def get_coagulation_gain_rate_discrete(radius: Union[float, NDArray[np.float64]], concentration: Union[float, NDArray[np.float64]], kernel: NDArray[np.float64]) -> Union[float, NDArray[np.float64]]
```

Calculate the coagulation gain rate (using a quasi-continuous approach).

Though named "discrete," this function converts the discrete distribution
to a PDF and uses interpolation (RectBivariateSpline) to approximate the
gain term. The concept is:

- gain_rate(r) = ∫ kernel(r, r') × PDF(r) × PDF(r') dr'
  (implemented via numeric integration)

**Parameters**

- `radius` (`Union[float, NDArray[np.float64]]`) — The particle radius array [m].
- `concentration` (`Union[float, NDArray[np.float64]]`) — The particle distribution.
- `kernel` (`NDArray[np.float64]`) — Coagulation kernel matrix.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The coagulation gain rate, matched to the shape of radius.

**Examples**

```py
import numpy as np
import particula as par

r = np.array([1e-7, 2e-7, 3e-7])
conc = np.array([1.0, 0.5, 0.2])
kern = np.ones((3, 3)) * 1e-9

gain_val = par.dynamics.get_coagulation_gain_rate_discrete(
    r, conc, kern
)
print(gain_val)
```

> **References**
>
> - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric chemistry and
>   physics, Chapter 13, Equation 13.61.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_rate.py#L76-L149)

## particula.dynamics.coagulation.coagulation_rate.get_coagulation_loss_rate_continuous

*function*

```python
def get_coagulation_loss_rate_continuous(radius: Union[float, NDArray[np.float64]], concentration: Union[float, NDArray[np.float64]], kernel: NDArray[np.float64], *, algorithm_mode: str = 'optimized') -> Union[float, NDArray[np.float64]]
```

Calculate the coagulation loss rate via continuous integration.

This method integrates the product of kernel and concentration over
the radius grid. The equation is:

- loss_rate(r) = concentration(r) × ∫ kernel(r, r') × concentration(r') dr'

**Parameters**

- `radius` (`Union[float, NDArray[np.float64]]`) — The particle radius array [m].
- `concentration` (`Union[float, NDArray[np.float64]]`) — The particle distribution.
- `kernel` (`NDArray[np.float64]`) — Coagulation kernel matrix (NDArray[np.float64]).
- `algorithm_mode` (`str`) (default: `'optimized'`) — Implementation mode: ``"optimized"`` (default, uses trapezoidal quadrature weights with matrix-vector contraction) or ``"reference"`` (original 2D trapezoid array evaluation).

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The coagulation loss rate.

**Examples**

```py
import numpy as np
import particula as par

r = np.array([1e-7, 2e-7, 3e-7])
conc = np.array([1.0, 0.5, 0.2])
kern = np.ones((3, 3)) * 1e-9

loss_cont = par.dynamics.get_coagulation_loss_rate_continuous(
    r, conc, kern
)
print(loss_cont)
```

> **References**
>
> - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric chemistry and
>   physics, Chapter 13, Equation 13.61.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_rate.py#L152-L219)

## particula.dynamics.coagulation.coagulation_rate.get_coagulation_loss_rate_discrete

*function*

```python
def get_coagulation_loss_rate_discrete(concentration: Union[float, NDArray[np.float64]], kernel: NDArray[np.float64], *, algorithm_mode: str = 'optimized') -> Union[float, NDArray[np.float64]]
```

Calculate the coagulation loss rate via a discrete summation approach.

This function computes the loss rate of particles from collisions by
summing over all size classes. The equation is:

- loss_rate = ΣᵢΣⱼ [kernel(i, j) × concentration(i) × concentration(j)]

**Parameters**

- `concentration` (`Union[float, NDArray[np.float64]]`) — The distribution of particles.
- `kernel` (`NDArray[np.float64]`) — The coagulation kernel matrix (NDArray[np.float64]).
- `algorithm_mode` (`str`) (default: `'optimized'`) — Implementation mode: ``"optimized"`` (default, uses matrix-vector contraction without allocating an outer-product matrix) or ``"reference"`` (original outer-product summation).

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The coagulation loss rate (float or NDArray[np.float64]).

**Examples**

```py
import numpy as np
import particula as par

conc = np.array([1.0, 2.0, 3.0])
kern = np.ones((3, 3))
loss = par.dynamics.get_coagulation_loss_rate_discrete(conc, kern)
print(loss)
# Example output: 36.0
```

> **References**
>
> - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric chemistry and
>   physics, Chapter 13, Equation 13.61.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_rate.py#L24-L73)
