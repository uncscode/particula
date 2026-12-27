# particula.particles.properties.knudsen_number_module

*module*

Module for calculating Knudsen number.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/knudsen_number_module.py#L1-L1)

## particula.particles.properties.knudsen_number_module._SCOPE

*attribute* · *module attribute*

```python
_SCOPE = 'particle.transport.knudsen.numpy'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/knudsen_number_module.py#L13-L13)

## particula.particles.properties.knudsen_number_module.logger

*attribute* · *module attribute*

```python
logger = logging.getLogger('particula')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/knudsen_number_module.py#L12-L12)

## particula.particles.properties.knudsen_number_module._native_quotient

*function*

```python
def _native_quotient(path, radius, result)
```

Whether the returned quotient represents finite native arithmetic.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/knudsen_number_module.py#L97-L110)

## particula.particles.properties.knudsen_number_module._record_native_result

*function*

```python
def _record_native_result(path, radius, result)
```

Credit a nonempty finite native quotient, leaving overloads opaque.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/knudsen_number_module.py#L87-L94)

## particula.particles.properties.knudsen_number_module.get_knudsen_number

*function*

```python
def get_knudsen_number(mean_free_path: Union[float, NDArray[np.float64]], particle_radius: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Calculate Knudsen number (Kn) from mean free path and radius.

The Knudsen number (Kn) indicates whether a flow is in the continuum
regime or the free molecular regime. It is computed by:

- Kn = λ / r = 2λ / D, with particle diameter D = 2r
    - Kn is the Knudsen number (dimensionless),
    - λ is the mean free path in meters (m),
    - r is the particle radius in meters (m).

**Parameters**

- `mean_free_path` (`Union[float, NDArray[np.float64]]`) — Mean free path of the gas molecules in meters (m).
- `particle_radius` (`Union[float, NDArray[np.float64]]`) — Radius of the particle in meters (m).

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Dimensionless ratio of mean free path to radius. A float paired
- (`Union[float, NDArray[np.float64]]`) — with an array applies to every element. For two vectors, equal
- (`Union[float, NDArray[np.float64]]`) — lengths give elementwise ratios and a length-one vector broadcasts.
- (`Union[float, NDArray[np.float64]]`) — Other vector lengths give a matrix with one row per radius and
- (`Union[float, NDArray[np.float64]]`) — one column per mean free path.

**Examples**

``` py title="Example Usage"
import particula as par
par.particles.get_knudsen_number(6.5e-8, 1.0e-7)
# Output: 0.65
```

> **References**
>
> - Mailler et al. (2023), AerSett v1.0, Section 5, Eq. (19).
>   https://doi.org/10.5194/gmd-16-1119-2023

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/knudsen_number_module.py#L16-L84)
