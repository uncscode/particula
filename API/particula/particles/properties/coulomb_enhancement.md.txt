# particula.particles.properties.coulomb_enhancement

*module*

Signed Coulomb contact energy and its two limiting collision factors.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/coulomb_enhancement.py#L1-L1)

## particula.particles.properties.coulomb_enhancement._KINETIC

*attribute* · *module attribute*

```python
_KINETIC = 'particle.coulomb.kinetic.numpy'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/coulomb_enhancement.py#L28-L28)

## particula.particles.properties.coulomb_enhancement._POTENTIAL

*attribute* · *module attribute*

```python
_POTENTIAL = 'particle.coulomb.potential.numpy'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/coulomb_enhancement.py#L27-L27)

## particula.particles.properties.coulomb_enhancement._continuum

*attribute* · *module attribute*

```python
_continuum = _validated_limit(get_coulomb_continuum_limit)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/coulomb_enhancement.py#L341-L341)

## particula.particles.properties.coulomb_enhancement._kinetic

*attribute* · *module attribute*

```python
_kinetic = _validated_limit(get_coulomb_kinetic_limit)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/coulomb_enhancement.py#L340-L340)

## particula.particles.properties.coulomb_enhancement._unobserved_continuum

*attribute* · *module attribute*

```python
_unobserved_continuum = _isolate_callbacks(_continuum)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/coulomb_enhancement.py#L343-L343)

## particula.particles.properties.coulomb_enhancement._unobserved_kinetic

*attribute* · *module attribute*

```python
_unobserved_kinetic = _isolate_callbacks(_kinetic)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/coulomb_enhancement.py#L342-L342)

## particula.particles.properties.coulomb_enhancement._unobserved_potential

*attribute* · *module attribute*

```python
_unobserved_potential = _isolate_callbacks(get_coulomb_enhancement_ratio.__wrapped__)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/coulomb_enhancement.py#L337-L339)

## particula.particles.properties.coulomb_enhancement._coulomb_query

*function*

```python
def _coulomb_query(scope)
```

Observe independent queries, leaving validated owner calls available.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/coulomb_enhancement.py#L104-L157)

## particula.particles.properties.coulomb_enhancement._finite

*function*

```python
def _finite(value)
```

Check both signs without allocating a pair-sized boolean array.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/coulomb_enhancement.py#L31-L35)

## particula.particles.properties.coulomb_enhancement._invoke

*function*

```python
def _invoke(checked, args, kwargs)
```

Leave argument binding and error messages to the original validator.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/coulomb_enhancement.py#L74-L76)

## particula.particles.properties.coulomb_enhancement._isolate_callbacks

*function*

```python
def _isolate_callbacks(calculate)
```

Keep NumPy callbacks and Python warning handlers out of capture.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/coulomb_enhancement.py#L316-L318)

## particula.particles.properties.coulomb_enhancement._observed_query

*function*

```python
def _observed_query(scope, checked, args, kwargs)
```

Isolate validation, arithmetic and any nested calls until success.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/coulomb_enhancement.py#L79-L101)

## particula.particles.properties.coulomb_enhancement._unqualified_coulomb

*function*

```python
def _unqualified_coulomb(law)
```

Keep dynamic dispatch through the particles namespace intact.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/coulomb_enhancement.py#L346-L354)

## particula.particles.properties.coulomb_enhancement._valid_contact

*function*

```python
def _valid_contact(particle_radius, charge=0, temperature=298.15, ratio_lower_limit=-200)
```

Exclude singular contacts and integer wrap before float conversion.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/coulomb_enhancement.py#L38-L59)

## particula.particles.properties.coulomb_enhancement._valid_limit

*function*

```python
def _valid_limit(scope, coulomb_potential)
```

Check the integer operation that precedes the floating-point limit.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/coulomb_enhancement.py#L62-L71)

## particula.particles.properties.coulomb_enhancement._validated_limit

*function*

```python
def _validated_limit(query)
```

Keep the original finite check without rebinding array arguments.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/coulomb_enhancement.py#L321-L333)

## particula.particles.properties.coulomb_enhancement.get_coulomb_continuum_limit

*function*

```python
def get_coulomb_continuum_limit(coulomb_potential: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Return the continuum enhancement for a supplied potential.

The factor is Ψ / [1 − exp(−Ψ)]. The exponential argument is capped
at the logarithm of the largest finite float64. A zero denominator
returns one, including at neutrality and when exp(−Ψ) rounds to one.

**Parameters**

- `coulomb_potential` (`Union[float, NDArray[np.float64]]`) — Finite dimensionless Ψ, positive for attraction.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Dimensionless NumPy array with the input shape, including a
- (`Union[float, NDArray[np.float64]]`) — zero-dimensional array for scalar input.

**Raises**

- `ValueError` — For nonfinite potential.

**Examples**

```py
from particula import particles
particles.get_coulomb_continuum_limit(0.0)  # 1.0
```

> **References**
>
> - Gopalakrishnan and Hogan (2012), accepted manuscript, Eq. (6b).
>   https://doi.org/10.1103/PhysRevE.85.026410

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/coulomb_enhancement.py#L274-L313)

## particula.particles.properties.coulomb_enhancement.get_coulomb_enhancement_ratio

*function*

```python
def get_coulomb_enhancement_ratio(particle_radius: Union[float, NDArray[np.float64]], charge: Union[int, NDArray[np.float64]] = 0, temperature: float = 298.15, ratio_lower_limit: float = -200) -> Union[float, NDArray[np.float64]]
```

Return minus the Coulomb contact energy divided by thermal energy.

Before clipping, Ψ = −zᵢzⱼe² / [4πε(rᵢ + rⱼ)k_B T]. Opposite signs
give positive Ψ, like signs give negative Ψ and a neutral partner
gives zero. The fixed gas permittivity ε = 1.000530569 ε₀ (F/m)
uses the air value at 296.15 K, 101325 Pa and 40% relative humidity.
Changing T changes the thermal energy only.

**Parameters**

- `particle_radius` (`Union[float, NDArray[np.float64]]`) — Nonnegative radius in m or vector of radii. A physical contact requires positive separation.
- `charge` (`Union[int, NDArray[np.float64]]`) (default: `0`) — Signed charge number z in units of elementary charge e. Supply a matching vector for a radius vector.
- `temperature` (`float`) (default: `298.15`) — Gas temperature T in K, physically positive.
- `ratio_lower_limit` (`float`) (default: `-200`) — Numerical floor on Ψ, default −200. The upper bound is the largest finite float64.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Dimensionless self-pair value for scalars or symmetric pair matrix
- (`Union[float, NDArray[np.float64]]`) — for matching vectors.

**Raises**

- `ValueError` — For negative or nonfinite radii.

**Examples**

```py
import numpy as np
from particula import particles
particles.get_coulomb_enhancement_ratio(
    particle_radius=np.array([1e-7, 2e-7]), charge=np.array([1, -1])
)
```

> **References**
>
> - Gopalakrishnan and Hogan (2012), accepted manuscript, Eq. (6f).
>   https://doi.org/10.1103/PhysRevE.85.026410
> - Cular, SAND2014-20536PE, slide 17.
>   https://www.osti.gov/servlets/purl/1504063#page=17

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/coulomb_enhancement.py#L160-L231)

## particula.particles.properties.coulomb_enhancement.get_coulomb_kinetic_limit

*function*

```python
def get_coulomb_kinetic_limit(coulomb_potential: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Return the free molecular enhancement for a supplied potential.

The factor is 1 + Ψ for attraction, exp(Ψ) for repulsion and one
at neutrality. The exponential argument is capped at the logarithm
of the largest finite float64. Strong repulsion can underflow to zero.

**Parameters**

- `coulomb_potential` (`Union[float, NDArray[np.float64]]`) — Finite dimensionless Ψ, positive for attraction.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Dimensionless NumPy array with the input shape, including a
- (`Union[float, NDArray[np.float64]]`) — zero-dimensional array for scalar input.

**Raises**

- `ValueError` — For nonfinite potential.

**Examples**

```py
from particula import particles
particles.get_coulomb_kinetic_limit(0.5)  # 1.5
```

> **References**
>
> - Gopalakrishnan and Hogan (2012), accepted manuscript,
>   Eqs. (6d) and (6e). https://doi.org/10.1103/PhysRevE.85.026410

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/coulomb_enhancement.py#L234-L271)
