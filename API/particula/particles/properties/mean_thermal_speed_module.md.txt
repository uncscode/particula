# particula.particles.properties.mean_thermal_speed_module

*module*

Mean translational speed of a particle in thermal equilibrium.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/mean_thermal_speed_module.py#L1-L1)

## particula.particles.properties.mean_thermal_speed_module._SCOPE

*attribute* · *module attribute*

```python
_SCOPE = 'particle.transport.mean_thermal_speed.numpy'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/mean_thermal_speed_module.py#L19-L19)

## particula.particles.properties.mean_thermal_speed_module._invoke

*function*

```python
def _invoke(checked, args, kwargs)
```

Bind keyword arguments only at the validated function.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/mean_thermal_speed_module.py#L22-L24)

## particula.particles.properties.mean_thermal_speed_module._observed_speed

*function*

```python
def _observed_speed(checked, args, kwargs)
```

Isolate validation, numeric overloads and NumPy error handlers.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/mean_thermal_speed_module.py#L27-L45)

## particula.particles.properties.mean_thermal_speed_module._speed_query

*function*

```python
def _speed_query(checked)
```

Keep the common two-float calculation free of array reductions.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/mean_thermal_speed_module.py#L48-L74)

## particula.particles.properties.mean_thermal_speed_module.get_mean_thermal_speed

*function*

```python
def get_mean_thermal_speed(particle_mass: Union[float, NDArray[np.float64]], temperature: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Return the mean speed relative to the surrounding fluid at equilibrium.

The Maxwell–Boltzmann mean is √(8 k_B T / (π m)). The most probable
speed is √(2 k_B T / m) and the RMS speed is √(3 k_B T / m).

**Parameters**

- `particle_mass` (`Union[float, NDArray[np.float64]]`) — Mass m of one particle or molecule in kg. Divide a molar mass in kg/mol by the Avogadro constant before calling. A physical speed requires positive mass. Zero passes validation and leads to division by zero.
- `temperature` (`Union[float, NDArray[np.float64]]`) — Positive absolute temperature T in K.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Mean speed in m/s, with NumPy broadcasting.

**Raises**

- `ValueError` — For negative mass, nonpositive temperature or nonfinite
inputs.
- `ZeroDivisionError` — For zero mass in Python float division.

**Examples**

```py
from particula import particles
particles.get_mean_thermal_speed(1e-17, 300.0)
# Approximately 0.03248 m/s.
```

> **References**
>
> - Moebs, Ling and Sanny, University Physics Volume 2, Section 2.4,
>   pp. 90–91, Eqs. (2.16)–(2.17) and intervening RMS expression.
> - Alonso and Alguacil (2008), p. 373, Eq. (6).
>   https://doi.org/10.4209/aaqr.2008.07.0029

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/properties/mean_thermal_speed_module.py#L77-L123)
