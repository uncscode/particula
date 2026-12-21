# particula.particles.properties.friction_factor_module

*module*

Scalar friction of a sphere under slip-corrected Stokes drag.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/friction_factor_module.py#L1-L1)

## particula.particles.properties.friction_factor_module._SCOPE

*attribute* · *module attribute*

```python
_SCOPE = 'particle.transport.friction.numpy'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/friction_factor_module.py#L18-L18)

## particula.particles.properties.friction_factor_module._unobserved_friction

*attribute* · *module attribute*

```python
_unobserved_friction = get_friction_factor.__wrapped__
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/friction_factor_module.py#L125-L125)

## particula.particles.properties.friction_factor_module._friction_query

*function*

```python
def _friction_query(checked)
```

Keep the common scalar calculation free of array and binding work.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/friction_factor_module.py#L46-L73)

## particula.particles.properties.friction_factor_module._invoke

*function*

```python
def _invoke(checked, args, kwargs)
```

Bind arguments only at the original validated function.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/friction_factor_module.py#L21-L23)

## particula.particles.properties.friction_factor_module._observed_friction

*function*

```python
def _observed_friction(checked, args, kwargs)
```

Isolate conversions, overloaded arithmetic and NumPy error handlers.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/friction_factor_module.py#L26-L43)

## particula.particles.properties.friction_factor_module._unqualified_friction

*function*

```python
def _unqualified_friction(law)
```

Preserve dynamic dispatch in the coagulation strategy.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/friction_factor_module.py#L128-L130)

## particula.particles.properties.friction_factor_module.get_friction_factor

*function*

```python
def get_friction_factor(particle_radius: Union[float, NDArray[np.float64]], dynamic_viscosity: float, slip_correction: Union[float, NDArray[np.float64]])
```

Return drag force per unit relative speed for a sphere.

At low Reynolds and Mach numbers, the force on the particle is
F_drag = f (u_fluid − u_particle), where the scalar coefficient is
f = 6πμr/C. For positive radius it is the reciprocal of mechanical
mobility under the same conditions.

**Parameters**

- `particle_radius` (`Union[float, NDArray[np.float64]]`) — Nonnegative radius r in m. Zero gives zero friction for finite intermediate values.
- `dynamic_viscosity` (`float`) — Positive fluid dynamic viscosity μ in Pa·s.
- `slip_correction` (`Union[float, NDArray[np.float64]]`) — Supplied positive slip factor C (dimensionless).

**Returns**

- Friction in N·s/m = kg/s, with NumPy broadcasting.

**Raises**

- `ValueError` — For nonfinite inputs or values outside the stated bounds.

**Examples**

```py
from particula import particles
particles.get_friction_factor(100e-9, 1.8e-5, 1.5)
# Approximately 2.26e-11 kg/s.
```

> **References**
>
> - Zhang et al. (2012), Section 1, pp. 1065–1066, Eqs. (1) and (4a).
>   https://doi.org/10.1080/02786826.2012.690543
> - Donnelly and Mulholland (2003), NISTIR 6935, Section 2, Eq. (2).
>   https://doi.org/10.6028/NIST.IR.6935

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/friction_factor_module.py#L76-L121)
