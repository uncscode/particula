# particula.gas.properties.fluid_rms_velocity

*module*

Fluid RMS fluctuation velocity calculation module.

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/fluid_rms_velocity.py#L1-L1)

## particula.gas.properties.fluid_rms_velocity._NATIVE_VELOCITY

*attribute* · *module attribute*

```python
_NATIVE_VELOCITY = get_kolmogorov_velocity
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/fluid_rms_velocity.py#L13-L13)

## particula.gas.properties.fluid_rms_velocity._rms_dispatch

*attribute* · *module attribute*

```python
_rms_dispatch: ContextVar[bool | None] = ContextVar('rms_dispatch', default=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/fluid_rms_velocity.py#L14-L16)

## particula.gas.properties.fluid_rms_velocity.get_fluid_rms_velocity

*function*

```python
def get_fluid_rms_velocity(re_lambda: Union[float, NDArray[np.float64]], kinematic_viscosity: Union[float, NDArray[np.float64]], turbulent_dissipation: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]
```

Calculate the fluid RMS fluctuation velocity.

The fluid root-mean-square (RMS) velocity fluctuation quantifies
turbulence intensity in a fluid flow. It is calculated as:

- u' = (R_λ^(1/2) v_K) / 15^(1/4)
    - u' is Fluid RMS fluctuation velocity [m/s]
    - R_λ (re_lambda) is Taylor-microscale Reynolds number [-]
    - v_K is Kolmogorov velocity scale, computed as v_K = (ν ε)^(1/4) [m/s]
    - ν (kinematic_viscosity) is Kinematic viscosity of the fluid [m²/s]
    - ε (turbulent_dissipation) is Turbulent energy dissipation rate [m²/s³]

**Parameters**

- `re_lambda` (`Union[float, NDArray[np.float64]]`) — Taylor-microscale Reynolds number [-]
- `kinematic_viscosity` (`Union[float, NDArray[np.float64]]`) — Kinematic viscosity of the fluid [m²/s]
- `turbulent_dissipation` (`Union[float, NDArray[np.float64]]`) — Rate of dissipation of turbulent kinetic energy [m²/s³]

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Fluid RMS fluctuation velocity [m/s]

**Examples**

``` py title="Example Usage"
velocity = get_fluid_rms_velocity(500, 1.5e-5, 0.1)
# Output (example): 0.39763536
```

``` py title="Example Usage with Array Input"
velocity = get_fluid_rms_velocity(
    np.array([500, 600]),
    np.array([1.5e-5, 1.7e-5]),
    np.array([0.1, 0.12])
)
# Output (example): array([0.39763536, 0.47039246])
```

> **References**
>
> - Ayala, Rosa and Wang (2008), Table 2, p. 39.
>   https://doi.org/10.1088/1367-2630/10/7/075016

[View source](https://github.com/uncscode/particula/blob/main/particula/gas/properties/fluid_rms_velocity.py#L19-L82)
