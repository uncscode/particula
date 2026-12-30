# particula.util.chemical

*module*

Chemical utilities for vapor pressure, surface tension, and search.
Wraps around the `thermo` package for chemical properties.

This module may move up in the package in the future, if it becomes
more widely used.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/__init__.py#L1-L1)

## particula.util.chemical.get_chemical_search

*function*

```python
def get_chemical_search(identifier: str) -> str
```

Re-exported from: `particula.util.chemical.chemical_search`

Check an identifier, then try a close match against indexed names.

**Parameters**

- `identifier` (`str`) — Chemical name, formula, InChI or CAS registry number.

**Returns**

- (`str`) — The original input if ``CAS_from_any`` resolves it. Otherwise,
- (`str`) — ``difflib.get_close_matches`` suggests one name with a similarity
- (`str`) — score of at least 0.6, or the function returns ``"No Match"``.
- (`str`) — Check the suggested identity before using its properties.

**Raises**

- `ImportError` — If the optional chemical packages are unavailable.

**Examples**

``` py title="Check a name and suggest a spelling"
from particula.util import get_chemical_search
assert get_chemical_search("water") == "water"
assert get_chemical_search("watr") == "water"
```

> **References**
>
> - [Chemical metadata](https://chemicals.readthedocs.io/chemicals.identifiers.html)
> - [Sequence matching](https://docs.python.org/3/library/difflib.html)

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/chemical_search.py#L19-L50)

## particula.util.chemical.get_chemical_stp_properties

*function*

```python
def get_chemical_stp_properties(identifier: str) -> Dict[str, float]
```

Re-exported from: `particula.util.chemical.chemical_properties`

Query Thermo at 298.15 K and 101325 Pa.

**Parameters**

- `identifier` (`str`) — Name, formula or CAS number accepted by ``Chemical``.

**Returns**

- (`Dict[str, float]`) — Molar mass (kg/mol), density (kg/m³), surface tension (N/m),
- (`Dict[str, float]`) — vapor pressure (Pa) and identifying metadata. Some properties
- (`Dict[str, float]`) — can be unavailable for the selected chemical.

> **References**
>
> - [Thermo Chemical](https://thermo.readthedocs.io/thermo.chemical.html)

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/chemical_properties.py#L12-L31)

## particula.util.chemical.get_chemical_surface_tension

*function*

```python
def get_chemical_surface_tension(chemical_identifier: str, temperature: Union[float, NDArray[np.float64]]) -> NDArray[np.float64]
```

Re-exported from: `particula.util.chemical.chemical_surface_tension`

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

## particula.util.chemical.get_chemical_vapor_pressure

*function*

```python
def get_chemical_vapor_pressure(chemical_identifier: str, temperature: Union[float, NDArray[np.float64]]) -> NDArray[np.float64]
```

Re-exported from: `particula.util.chemical.chemical_vapor_pressure`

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

**Modules**

- `particula.util.chemical._capture`
- `particula.util.chemical.chemical_properties`
- `particula.util.chemical.chemical_search`
- `particula.util.chemical.chemical_surface_tension`
- `particula.util.chemical.chemical_vapor_pressure`
- `particula.util.chemical.thermo_import`
