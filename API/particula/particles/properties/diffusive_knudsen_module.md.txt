# particula.particles.properties.diffusive_knudsen_module

*module*

Pair diffusion with continuum and kinetic Coulomb enhancements.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/diffusive_knudsen_module.py#L1-L1)

## particula.particles.properties.diffusive_knudsen_module.KINETIC_ENHANCE_MIN

*attribute* · *module attribute*

```python
KINETIC_ENHANCE_MIN = 1e-80
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/diffusive_knudsen_module.py#L15-L15)

## particula.particles.properties.diffusive_knudsen_module._CONTINUUM

*attribute* · *module attribute*

```python
_CONTINUUM = 'particle.coulomb.continuum.numpy'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/diffusive_knudsen_module.py#L19-L19)

## particula.particles.properties.diffusive_knudsen_module._KINETIC

*attribute* · *module attribute*

```python
_KINETIC = 'particle.coulomb.kinetic.numpy'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/diffusive_knudsen_module.py#L18-L18)

## particula.particles.properties.diffusive_knudsen_module._PAIR

*attribute* · *module attribute*

```python
_PAIR = 'particle.coulomb.diffusive_knudsen.numpy'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/diffusive_knudsen_module.py#L17-L17)

## particula.particles.properties.diffusive_knudsen_module._USES

*attribute* · *module attribute*

```python
_USES = frozenset((_PAIR, _KINETIC, _CONTINUUM))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/diffusive_knudsen_module.py#L20-L20)

## particula.particles.properties.diffusive_knudsen_module._checked_callbacks

*attribute* · *module attribute*

```python
_checked_callbacks = coulomb_enhancement._isolate_callbacks(_evaluate)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/diffusive_knudsen_module.py#L83-L83)

## particula.particles.properties.diffusive_knudsen_module._isolated

*attribute* · *module attribute*

```python
_isolated = unqualified(_evaluate)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/diffusive_knudsen_module.py#L82-L82)

## particula.particles.properties.diffusive_knudsen_module._validate

*attribute* · *module attribute*

```python
_validate = validate_inputs({'particle_radius': 'nonnegative', 'particle_mass': 'nonnegative', 'friction_factor': 'nonnegative'})
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/diffusive_knudsen_module.py#L21-L27)

## particula.particles.properties.diffusive_knudsen_module._evaluate

*function*

```python
def _evaluate(particle_radius: Union[float, NDArray[np.float64]], particle_mass: Union[float, NDArray[np.float64]], friction_factor: Union[float, NDArray[np.float64]], coulomb_potential_ratio: Union[float, NDArray[np.float64]], temperature: float) -> tuple[Union[float, NDArray[np.float64]], Union[np.bool_, NDArray[np.bool_]]]
```

Return the numerical result and the mask already used for division.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/diffusive_knudsen_module.py#L30-L78)

## particula.particles.properties.diffusive_knudsen_module._observe

*function*

```python
def _observe(result, selected, radius, mass, friction, potential, temperature)
```

Publish only the dependencies that contributed to a usable result.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/diffusive_knudsen_module.py#L93-L118)

## particula.particles.properties.diffusive_knudsen_module._positive_quantity

*function*

```python
def _positive_quantity(value)
```

Require positive physical inputs and avoid fixed-width pair overflow.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/diffusive_knudsen_module.py#L86-L90)

## particula.particles.properties.diffusive_knudsen_module._unobserved_diffusive_knudsen

*function*

```python
def _unobserved_diffusive_knudsen(particle_radius, particle_mass, friction_factor, coulomb_potential_ratio=0.0, temperature=298.15)
```

Keep unqualified charged owners on the validated numerical path.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/diffusive_knudsen_module.py#L189-L204)

## particula.particles.properties.diffusive_knudsen_module._unqualified_diffusive_knudsen

*function*

```python
def _unqualified_diffusive_knudsen(law)
```

Preserve dynamic strategy dispatch.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/diffusive_knudsen_module.py#L207-L211)

## particula.particles.properties.diffusive_knudsen_module.get_diffusive_knudsen_number

*function*

```python
def get_diffusive_knudsen_number(particle_radius: Union[float, NDArray[np.float64]], particle_mass: Union[float, NDArray[np.float64]], friction_factor: Union[float, NDArray[np.float64]], coulomb_potential_ratio: Union[float, NDArray[np.float64]] = 0.0, temperature: float = 298.15) -> Union[float, NDArray[np.float64]]
```

Return the dimensionless diffusive Knudsen number of each pair.

Kn_D = √(k_B T mᵣ) Γ_c / [fᵣ (rᵢ + rⱼ) Γ_k]. Both reduced mass
and reduced friction use xᵣ = xᵢ xⱼ / (xᵢ + xⱼ). The continuum (Γ_c)
and kinetic (Γ_k) factors equal one at neutrality. The gas mean
free path used for the particle Knudsen number does not enter here.

**Parameters**

- `particle_radius` (`Union[float, NDArray[np.float64]]`) — Particle radii in m, scalar or length N.
- `particle_mass` (`Union[float, NDArray[np.float64]]`) — Mass per particle in kg, scalar or length N.
- `friction_factor` (`Union[float, NDArray[np.float64]]`) — Drag per unit relative speed in kg/s, scalar or length N. Physical pairs require positive radii, masses and friction.
- `coulomb_potential_ratio` (`Union[float, NDArray[np.float64]]`) (default: `0.0`) — Supplied dimensionless potential Ψ, positive for attraction. Supply a scalar or a matrix of pair values. The default zero gives the neutral limit.
- `temperature` (`float`) (default: `298.15`) — Absolute temperature T in K, physically positive.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Self-pair value for scalars or an N × N array for matching
- (`Union[float, NDArray[np.float64]]`) — vectors. Pairs with Γ_k below 1e-80 use an infinite denominator
- (`Union[float, NDArray[np.float64]]`) — and return zero for a finite numerator.

**Raises**

- `ValueError` — For negative radii, masses or friction, nonfinite
values of these inputs or nonfinite potential.

**Examples**

```py
from particula import particles
particles.get_diffusive_knudsen_number(50e-9, 2e-18, 1e-11)
# Approximately 0.1283 for two equal neutral particles.
```

> **References**
>
> - Gopalakrishnan and Hogan (2012), accepted manuscript, Sec. II A,
>   Eqs. (2a,b), (3b), (6b,d,e) and (8b).
>   https://doi.org/10.1103/PhysRevE.85.026410

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/diffusive_knudsen_module.py#L121-L186)
