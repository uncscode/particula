# particula.gas.properties.mean_free_path

*module*

Viscosity-based molecular mean free path in a dilute gas.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/mean_free_path.py#L1-L1)

## particula.gas.properties.mean_free_path._AIR_MASS

*attribute* · *module attribute*

```python
_AIR_MASS = 'gas.mean_free_path.air_molar_mass'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/mean_free_path.py#L26-L26)

## particula.gas.properties.mean_free_path._DEFAULT_USES

*attribute* · *module attribute*

```python
_DEFAULT_USES = frozenset((_SCOPE, _AIR_MASS))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/mean_free_path.py#L27-L27)

## particula.gas.properties.mean_free_path._NATIVE_VISCOSITY

*attribute* · *module attribute*

```python
_NATIVE_VISCOSITY = get_dynamic_viscosity
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/mean_free_path.py#L28-L28)

## particula.gas.properties.mean_free_path._SCOPE

*attribute* · *module attribute*

```python
_SCOPE = 'gas.mean_free_path.numpy'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/mean_free_path.py#L25-L25)

## particula.gas.properties.mean_free_path._unobserved_path

*attribute* · *module attribute*

```python
_unobserved_path = get_molecule_mean_free_path.__wrapped__
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/mean_free_path.py#L176-L176)

## particula.gas.properties.mean_free_path.logger

*attribute* · *module attribute*

```python
logger = logging.getLogger('particula')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/mean_free_path.py#L23-L23)

## particula.gas.properties.mean_free_path._observed_path

*function*

```python
def _observed_path(calculate, default_air, mass, temperature, pressure, mu)
```

Publish the nested viscosity only after accepting the final length.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/mean_free_path.py#L85-L102)

## particula.gas.properties.mean_free_path._path_query

*function*

```python
def _path_query(calculate)
```

Distinguish an omitted air mass from an equal caller-supplied value.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/mean_free_path.py#L31-L82)

## particula.gas.properties.mean_free_path._unqualified_path

*function*

```python
def _unqualified_path(path)
```

Preserve dynamic dispatch on unreviewed paths.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/mean_free_path.py#L179-L181)

## particula.gas.properties.mean_free_path.get_molecule_mean_free_path

*function*

```python
def get_molecule_mean_free_path(molar_mass: Union[float, NDArray[np.float64]] = MOLECULAR_WEIGHT_AIR, temperature: float = 298.15, pressure: float = 101325, dynamic_viscosity: Optional[float] = None) -> Union[float, NDArray[np.float64]]
```

Calculate the viscosity-based molecular mean free path in a dilute gas.

The specific gas constant is R/M. Changing M alone retains the air
viscosity model unless you supply the gas viscosity separately.

- λ = (μ / P) √(π R T / (2 M))
    - λ is Mean free path [m].
    - μ is Dynamic viscosity [Pa·s].
    - P is Gas pressure [Pa].
    - M is Molar mass [kg/mol].
    - R is Universal gas constant [J/(mol·K)].
    - T is Gas temperature [K].

**Parameters**

- `molar_mass` (`Union[float, NDArray[np.float64]]`) (default: `MOLECULAR_WEIGHT_AIR`) — Positive gas molar mass [kg/mol], scalar or array. Defaults to 0.0289644 kg/mol for dry air.
- `temperature` (`float`) (default: `298.15`) — The temperature of the gas [K].
- `pressure` (`float`) (default: `101325`) — The pressure of the gas [Pa].
- `dynamic_viscosity` (`Optional[float]`) (default: `None`) — The dynamic viscosity of the gas [Pa·s]. If None, it will be calculated based on the temperature.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Mean free path [m], elementwise for an array of molar masses.

**Raises**

- `ValueError` — For nonpositive temperature, pressure or molar mass.

**Examples**

```py title="Example usage"
import particula as par
par.gas.get_molecule_mean_free_path()
# Returns mean free path at ~298K and 101325Pa, ~6.65e-8 m
```

> **References**
>
> - N. G. Hadjiconstantinou (2006), p. 111301-4, Eq. (8).
>   https://doi.org/10.1063/1.2393436
> - U.S. Standard Atmosphere, 1976, §1.2.4, p. 9, after Eq. (21).
>   https://ntrs.nasa.gov/citations/19770009539

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/mean_free_path.py#L105-L172)
