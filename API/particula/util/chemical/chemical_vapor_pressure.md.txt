# particula.util.chemical.chemical_vapor_pressure

*module*

Module for retrieving saturation-vapor pressure of chemicals.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/chemical_vapor_pressure.py#L1-L1)

## particula.util.chemical.chemical_vapor_pressure._evaluate

*function*

```python
def _evaluate(chemical_identifier, temperature)
```

Isolate conversion and backend calls until the whole grid succeeds.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/chemical_vapor_pressure.py#L63-L79)

## particula.util.chemical.chemical_vapor_pressure.get_chemical_vapor_pressure

*function*

```python
def get_chemical_vapor_pressure(chemical_identifier: str, temperature: Union[float, NDArray[np.float64]]) -> NDArray[np.float64]
```

Retrieve the saturation-vapor pressure of a chemical at temperature.

The saturation-vapor pressure (Pₛₐₜ) is obtained by calling the correlation
implemented in ``thermo.chemical.Chemical``:

- Pₛₐₜ = Chemical(chemical_identifier).VaporPressure(T)
    - Pₛₐₜ is saturation-vapor pressure in Pascals (Pa),
    - T is temperature in Kelvin.

Thermo may extrapolate. Check the correlation range and phase
before interpreting a finite value as a saturation pressure.

**Parameters**

- `chemical_identifier` (`str`) — Identifier accepted by ``thermo.chemical.Chemical`` (name, CAS number, or formula).
- `temperature` (`Union[float, NDArray[np.float64]]`) — Temperature(s) in Kelvin. May be a scalar or a NumPy array.

**Returns**

- (`NDArray[np.float64]`) — Saturation-vapor pressure(s) in Pascals (Pa). For a scalar temperature, a 0-d NumPy array is returned for consistency.

**Examples**

``` py title="Example Usage – scalar input"
from particula.util import get_chemical_vapor_pressure
p_sat = get_chemical_vapor_pressure("water", 298.15)
# p_sat ≈ 3169.0  # Pa
```

``` py title="Example Usage – vectorised input"
import numpy as np
from particula.util import get_chemical_vapor_pressure
temps = np.array([280.0, 290.0, 300.0])
p_sat = get_chemical_vapor_pressure("water", temps)
# p_sat → array([...])  # Pa
```

> **References**
>
> - [Thermo Chemical](https://thermo.readthedocs.io/thermo.chemical.html)

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/chemical_vapor_pressure.py#L14-L60)
