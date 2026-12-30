# particula.gas.properties.integral_scale_module

*module*

Calculate a fluids integral scale.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/integral_scale_module.py#L1-L1)

## particula.gas.properties.integral_scale_module.get_eulerian_integral_length

*function*

```python
def get_eulerian_integral_length(fluid_rms_velocity: Union[float, NDArray[np.float64]], turbulent_dissipation: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Calculate the Eulerian integral length scale.

The Eulerian integral length scale is a measure of the size of the largest
turbulent eddies in a fluid flow.

- L_e = 0.5 × (u'³) / ε
    - L_e is Eulerian integral length scale [m].
    - fluid_rms_velocity (u') is Fluid RMS fluctuation velocity [m/s].
    - turbulent_dissipation (ε) is Turbulent energy dissipation rate
        [m²/s³].

**Parameters**

- `fluid_rms_velocity` (`Union[float, NDArray[np.float64]]`) — Fluid RMS fluctuation velocity [m/s].
- `turbulent_dissipation` (`Union[float, NDArray[np.float64]]`) — Turbulent kinetic energy dissipation rate [m²/s³].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Eulerian integral length scale [m].

**Examples**

``` py title="Example"
import particula as par
par.gas.get_eulerian_integral_length(0.3, 1e-4)
# Output: 135.0
```

> **References**
>
> - Ayala, Rosa and Wang (2008), Table 2, p. 39.
>   https://doi.org/10.1088/1367-2630/10/7/075016

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/integral_scale_module.py#L53-L91)

## particula.gas.properties.integral_scale_module.get_lagrangian_integral_time

*function*

```python
def get_lagrangian_integral_time(fluid_rms_velocity: Union[float, NDArray[np.float64]], turbulent_dissipation: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Calculate the Lagrangian integral timescale.

This model estimates the time integral of the normalized velocity
autocorrelation along a fluid trajectory.

- T_L = (u'²) / ε
    - T_L is Lagrangian integral timescale [s].
    - fluid_rms_velocity (u') is Fluid RMS fluctuation velocity [m/s].
    - turbulent_dissipation (ε) is Turbulent energy dissipation rate
        [m²/s³].

**Parameters**

- `fluid_rms_velocity` (`Union[float, NDArray[np.float64]]`) — Fluid RMS fluctuation velocity [m/s].
- `turbulent_dissipation` (`Union[float, NDArray[np.float64]]`) — Turbulent kinetic energy dissipation rate [m²/s³].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Lagrangian integral timescale [s].

**Examples**

``` py title="Example Usage"
import particula as par
par.gas.get_lagrangian_integral_time(0.3, 1e-4)
# Output: 900.0
```

> **References**
>
> - Ayala, Rosa and Wang (2008), Table 2, p. 39.
>   https://doi.org/10.1088/1367-2630/10/7/075016

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/integral_scale_module.py#L12-L50)
