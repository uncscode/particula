# particula.particles.properties.aerodynamic_mobility_module

*module*

Mechanical mobility of a sphere under slip-corrected Stokes drag.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/aerodynamic_mobility_module.py#L1-L1)

## particula.particles.properties.aerodynamic_mobility_module._SCOPE

*attribute* · *module attribute*

```python
_SCOPE = 'particle.transport.mobility.numpy'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/aerodynamic_mobility_module.py#L18-L18)

## particula.particles.properties.aerodynamic_mobility_module._unobserved_mobility

*attribute* · *module attribute*

```python
_unobserved_mobility = get_aerodynamic_mobility.__wrapped__
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/aerodynamic_mobility_module.py#L126-L126)

## particula.particles.properties.aerodynamic_mobility_module._invoke

*function*

```python
def _invoke(checked, args, kwargs)
```

Bind arguments only at the original validated function.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/aerodynamic_mobility_module.py#L21-L23)

## particula.particles.properties.aerodynamic_mobility_module._mobility_query

*function*

```python
def _mobility_query(checked)
```

Keep the common scalar calculation free of array and binding work.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/aerodynamic_mobility_module.py#L46-L73)

## particula.particles.properties.aerodynamic_mobility_module._observed_mobility

*function*

```python
def _observed_mobility(checked, args, kwargs)
```

Isolate conversions, overloaded arithmetic and NumPy error handlers.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/aerodynamic_mobility_module.py#L26-L43)

## particula.particles.properties.aerodynamic_mobility_module.get_aerodynamic_mobility

*function*

```python
def get_aerodynamic_mobility(particle_radius: Union[float, NDArray[np.float64]], slip_correction_factor: Union[float, NDArray[np.float64]], dynamic_viscosity: float) -> Union[float, NDArray[np.float64]]
```

Return steady speed per unit applied force for a sphere.

Assume slip-corrected Stokes drag at low Reynolds number.
With diameter d = 2r, mechanical mobility B = C / (3πμd) = C / (6πμr).
For positive slip factor C, the friction coefficient is 1/B. Electrical
mobility is qB for charge q, and diffusivity is k_B T B in m²/s.

**Parameters**

- `particle_radius` (`Union[float, NDArray[np.float64]]`) — Positive radius r in m.
- `slip_correction_factor` (`Union[float, NDArray[np.float64]]`) — Supplied nonnegative factor C (dimensionless).
- `dynamic_viscosity` (`float`) — Positive dynamic viscosity μ in Pa·s.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Mechanical mobility in m/(N·s) = s/kg, with NumPy broadcasting.

**Raises**

- `ValueError` — For nonfinite inputs or values outside the stated bounds.

**Examples**

```py
from particula import particles
particles.get_aerodynamic_mobility(100e-9, 1.5, 1.8e-5)
# Approximately 4.42e10 s/kg.
```

> **References**
>
> - Donnelly and Mulholland (2003), NISTIR 6935, Section 2, Eq. (2).
>   https://doi.org/10.6028/NIST.IR.6935
> - Song et al. (2022), Section 2.1.1, Eq. (1) and Appendix A.
>   https://doi.org/10.5194/amt-15-3513-2022

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/aerodynamic_mobility_module.py#L76-L122)
