# particula.util.chemical.chemical_surface_tension

*module*

Module for calculating the surface tension of pure chemicals.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/chemical_surface_tension.py#L1-L1)

## particula.util.chemical.chemical_surface_tension._evaluate

*function*

```python
def _evaluate(chemical_identifier, temperature)
```

Isolate conversion and backend calls until the whole grid succeeds.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/chemical_surface_tension.py#L57-L73)

## particula.util.chemical.chemical_surface_tension.get_chemical_surface_tension

*function*

```python
def get_chemical_surface_tension(chemical_identifier: str, temperature: Union[float, NDArray[np.float64]]) -> NDArray[np.float64]
```

Calculate the surface tension of a pure chemical in N/m.

The calculation delegates to ``thermo.chemical.Chemical.SurfaceTension``,
evaluated at the requested temperature(s):

- σ = σ(T)
    - σ is the surface tension in newtons per metre (N/m),
    - T is the absolute temperature in kelvin (K).

Check the correlation range and phase before interpreting the
result as the tension of a liquid interface.

**Parameters**

- `chemical_identifier` (`str`) — Identifier accepted by ``thermo.chemical.Chemical`` (name, CAS number, or formula).
- `temperature` (`Union[float, NDArray[np.float64]]`) — Scalar or array of temperatures in kelvin (K).

**Returns**

- (`NDArray[np.float64]`) — Surface tension(s) in N/m with the same shape as ``temperature``. A scalar input returns a 0-d ``numpy.ndarray`` for consistency.

**Examples**

``` py title="Surface tension of water"
import numpy as np
from particula.util import get_chemical_surface_tension

sigma = get_chemical_surface_tension("water", 298.15)
temps = np.array([280.0, 298.15, 320.0])
values = get_chemical_surface_tension("water", temps)
```

> **References**
>
> - [Thermo Chemical](https://thermo.readthedocs.io/thermo.chemical.html)

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/chemical_surface_tension.py#L14-L54)
