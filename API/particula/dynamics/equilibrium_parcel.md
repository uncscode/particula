# particula.dynamics.equilibrium_parcel

*module*

Warm ideal-gas ascent in equilibrium with plane liquid water.

Use the constant heat capacity saturation law of Ambaum (2020), Eqs. 13–15,
doi:10.1002/qj.3899. For reversible and pseudoadiabatic limits, enthalpy
and density see Peters et al. (2022), p. 823 and Appendices A–B,
doi:10.1175/JAS-D-21-0118.1. Divide mass fractions by the dry-air fraction
to obtain mixing ratios. Exported liquid no longer contributes to that mass.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/equilibrium_parcel.py#L1-L1)

## particula.dynamics.equilibrium_parcel._E0

*attribute* · *module attribute*

```python
_E0 = 611.2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/equilibrium_parcel.py#L26-L26)

## particula.dynamics.equilibrium_parcel._L0

*attribute* · *module attribute*

```python
_L0 = 2501000.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/equilibrium_parcel.py#L25-L25)

## particula.dynamics.equilibrium_parcel._REFINE_MARGIN

*attribute* · *module attribute*

```python
_REFINE_MARGIN = 1e-07
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/equilibrium_parcel.py#L27-L27)

## particula.dynamics.equilibrium_parcel._ROUND_OFF

*attribute* · *module attribute*

```python
_ROUND_OFF = 2e-12
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/equilibrium_parcel.py#L28-L28)

## particula.dynamics.equilibrium_parcel.EquilibriumParcel

*class* · *dataclass*

```python
class EquilibriumParcel
```

Warm ascent sampled at the requested pressures, in launch order.

**Attributes**

- `pressure` (`NDArray[np.float64]`) — Total pressure (Pa), copied from the input.
- `temperature` (`NDArray[np.float64]`) — Parcel temperature (K).
- `vapor` (`NDArray[np.float64]`) — Vapor mixing ratio (kg/kg dry air).
- `liquid` (`NDArray[np.float64]`) — Suspended liquid (kg/kg dry air).
- `exported` (`NDArray[np.float64]`) — Cumulative liquid removed (kg/kg dry air).
- `density_temperature` (`NDArray[np.float64]`) — Dry-air temperature at the parcel's pressure and bulk density, including suspended liquid loading (K).
- `saturation_pressure` (`float | None`) — Total pressure at first saturation (Pa), including between levels, or None if never reached.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/equilibrium_parcel.py#L31-L53)

### particula.dynamics.equilibrium_parcel.EquilibriumParcel.density_temperature

*attribute* · *instance attribute*

```python
density_temperature: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/equilibrium_parcel.py#L52-L52)

### particula.dynamics.equilibrium_parcel.EquilibriumParcel.exported

*attribute* · *instance attribute*

```python
exported: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/equilibrium_parcel.py#L51-L51)

### particula.dynamics.equilibrium_parcel.EquilibriumParcel.liquid

*attribute* · *instance attribute*

```python
liquid: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/equilibrium_parcel.py#L50-L50)

### particula.dynamics.equilibrium_parcel.EquilibriumParcel.pressure

*attribute* · *instance attribute*

```python
pressure: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/equilibrium_parcel.py#L47-L47)

### particula.dynamics.equilibrium_parcel.EquilibriumParcel.saturation_pressure

*attribute* · *instance attribute*

```python
saturation_pressure: float | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/equilibrium_parcel.py#L53-L53)

### particula.dynamics.equilibrium_parcel.EquilibriumParcel.temperature

*attribute* · *instance attribute*

```python
temperature: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/equilibrium_parcel.py#L48-L48)

### particula.dynamics.equilibrium_parcel.EquilibriumParcel.vapor

*attribute* · *instance attribute*

```python
vapor: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/equilibrium_parcel.py#L49-L49)

### particula.dynamics.equilibrium_parcel.EquilibriumParcel.__init__

*method*

```python
def __init__(pressure: NDArray[np.float64], temperature: NDArray[np.float64], vapor: NDArray[np.float64], liquid: NDArray[np.float64], exported: NDArray[np.float64], density_temperature: NDArray[np.float64], saturation_pressure: float | None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/equilibrium_parcel.py#L0-L0)

## particula.dynamics.equilibrium_parcel._accumulate

*function*

```python
def _accumulate(value: float, increment: float, correction: float) -> tuple[float, float]
```

Use Kahan summation to retain changes smaller than one output ulp.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/equilibrium_parcel.py#L117-L123)

## particula.dynamics.equilibrium_parcel._launch_water

*function*

```python
def _launch_water(temperature: float, dew_point: float | None, pressure: float) -> float
```

Validate warm, initially liquid-free conditions and return kg/kg.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/equilibrium_parcel.py#L68-L89)

## particula.dynamics.equilibrium_parcel._onset

*function*

```python
def _onset(pressure: NDArray[np.float64], temperature: float, dew_point: float | None, exponent: float) -> float | None
```

Find the first crossing along the unsaturated adiabat.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/equilibrium_parcel.py#L92-L114)

## particula.dynamics.equilibrium_parcel._saturated_ascent

*function*

```python
def _saturated_ascent(pressure: NDArray[np.float64], temperature: NDArray[np.float64], vapor: NDArray[np.float64], onset: float, exponent: float, retain: bool, max_log_step: float = 0.005) -> None
```

Advance T and vapor together from saturation in log pressure.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/equilibrium_parcel.py#L126-L177)

## particula.dynamics.equilibrium_parcel._vapor_pressure

*function*

```python
def _vapor_pressure(temperature: float) -> float
```

Integrate d ln(es)/dT = L(T)/(Rv T²) from T0, returning Pa.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/equilibrium_parcel.py#L56-L65)

## particula.dynamics.equilibrium_parcel.get_equilibrium_parcel

*function*

```python
def get_equilibrium_parcel(pressure: ArrayLike, *, temperature: float, dew_point: float | None, liquid: Literal['retain', 'remove']) -> EquilibriumParcel
```

Lift one kg of dry air with vapor and initially no liquid.

Before saturation the vapor mixing ratio is fixed. At saturation,
condensate either remains suspended (reversible) or leaves immediately
at the local temperature (pseudoadiabatic). Assume ideal gases, no ice,
liquid volume, external heating or entrainment. No aerosol is required.
Saturated ascent uses fourth-order Runge–Kutta steps of at most 0.005
in log pressure, refined near the freezing limit. Temperatures within
2e-12 K below 273.15 K are rounded to the boundary.

**Parameters**

- `pressure` (`ArrayLike`) — Strictly decreasing positive total pressures (Pa), a one-dimensional sequence starting at launch with at least two levels. The output grid need not resolve saturation.
- `temperature` (`float`) — Launch temperature (K), from 273.15 to 308.15.
- `dew_point` (`float | None`) — Launch dew point over liquid (K) in the same range, at most the launch temperature. Use None for zero water.
- `liquid` (`Literal['retain', 'remove']`) — "retain" to carry every drop or "remove" for local export.

**Returns**

- (`EquilibriumParcel`) — EquilibriumParcel with one value per level and the onset pressure.

**Raises**

- `ValueError` — Invalid levels, launch conditions or liquid choice,
or the ascent cools below 273.15 K.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/equilibrium_parcel.py#L180-L267)
