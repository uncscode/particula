# particula.activity.water_activity

*module*

Calculate the activity coefficients at fixed water activity.

This module contains functions to calculates the activity coefficients
at a fixed water activity or the water activity cross point.

Gorkowski, K., Preston, T. C., Zuend, A. (2019).
Relative-humidity-dependent organic aerosol thermodynamics
Via an efficient reduced-complexity model.
Atmospheric Chemistry and Physics
https://doi.org/10.5194/acp-19-13383-2019

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/water_activity.py#L1-L1)

## particula.activity.water_activity._PhaseProperties

*attribute* · *module attribute*

```python
_PhaseProperties = tuple[float | NDArray[np.float64], ...] | NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/water_activity.py#L103-L103)

## particula.activity.water_activity.biphasic_water_activity_point

*attribute* · *module attribute*

```python
biphasic_water_activity_point = _deprecated_alias('biphasic_water_activity_point', get_bat_biphasic_water_activity)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/water_activity.py#L347-L349)

## particula.activity.water_activity.fixed_water_activity

*attribute* · *module attribute*

```python
fixed_water_activity = _deprecated_alias('fixed_water_activity', get_bat_phases_at_water_activity)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/water_activity.py#L350-L352)

## particula.activity.water_activity.FixedWaterActivityResult

*class*

```python
class FixedWaterActivityResult(NamedTuple)
```

Bases: `NamedTuple`

Properties of the water-rich and optional organic-rich liquid branches.

Each phase contains water and organic activities, water and organic mass
fractions, then water and organic activity coefficients, in that order.
The last axis of a sweep follows the requested water activities.

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/water_activity.py#L106-L116)

### particula.activity.water_activity.FixedWaterActivityResult.alpha

*attribute* · *instance attribute*

```python
alpha: _PhaseProperties
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/water_activity.py#L114-L114)

### particula.activity.water_activity.FixedWaterActivityResult.beta

*attribute* · *instance attribute*

```python
beta: _PhaseProperties | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/water_activity.py#L115-L115)

### particula.activity.water_activity.FixedWaterActivityResult.q_alpha

*attribute* · *instance attribute*

```python
q_alpha: float | NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/water_activity.py#L116-L116)

## particula.activity.water_activity._resolve_beta_boundary

*function*

```python
def _resolve_beta_boundary(targets: NDArray[np.float64], lower: float, upper: float, molar_mass_ratio: NDArray[np.float64], oxygen2carbon: NDArray[np.float64], density: NDArray[np.float64]) -> NDArray[np.float64]
```

Invert the last bracket on the organic-rich side by bisection.

Water activity decreases with organic mole fraction here. For strongly
hydrophobic species even the first wet grid sample can exceed unit
activity, making linear interpolation across this cell inaccurate.

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/water_activity.py#L119-L162)

## particula.activity.water_activity.get_bat_biphasic_water_activity

*function*

```python
def get_bat_biphasic_water_activity(oxygen2carbon: Union[float, NDArray[np.float64]], hydrogen2carbon: Union[float, NDArray[np.float64]], molar_mass_ratio: Union[float, NDArray[np.float64]], functional_group: Optional[Union[list[str], str]] = None) -> np.ndarray
```

Return the water activity where the two-phase region ends.

**Parameters**

- `oxygen2carbon` (`Union[float, NDArray[np.float64]]`) — The oxygen to carbon ratio.
- `hydrogen2carbon` (`Union[float, NDArray[np.float64]]`) — The hydrogen to carbon ratio.
- `molar_mass_ratio` (`Union[float, NDArray[np.float64]]`) — The molar mass ratio of water to organic matter.
- `functional_group` (`Optional[Union[list[str], str]]`) (default: `None`) — Optional functional group(s) of the organic compound, if applicable.

**Returns**

- (`np.ndarray`) — Dimensionless crossover activities in [0, 1], with zero for a
- (`np.ndarray`) — fully miscible organic compound.

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/water_activity.py#L32-L100)

## particula.activity.water_activity.get_bat_phases_at_water_activity

*function*

```python
def get_bat_phases_at_water_activity(water_activity: Union[float, NDArray[np.float64]], molar_mass_ratio: Union[float, NDArray[np.float64]], oxygen2carbon: Union[float, NDArray[np.float64]], density: Union[float, NDArray[np.float64]]) -> FixedWaterActivityResult
```

Evaluate binary BAT liquid branches at prescribed water activities.

**Parameters**

- `water_activity` (`Union[float, NDArray[np.float64]]`) — Dimensionless target in [0, 1], scalar or 1-D sweep.
- `molar_mass_ratio` (`Union[float, NDArray[np.float64]]`) — Water molar mass divided by organic molar mass.
- `oxygen2carbon` (`Union[float, NDArray[np.float64]]`) — Organic atomic O:C ratio.
- `density` (`Union[float, NDArray[np.float64]]`) — Organic liquid density in kg/m³.

**Returns**

- (`FixedWaterActivityResult`) — Phase properties and the model's alpha-phase allocation fraction.
- (`FixedWaterActivityResult`) — The result supports tuple unpacking as (alpha, beta, q_alpha).
- (`FixedWaterActivityResult`) — A homogeneous solution has beta equal to None and q_alpha equal to 1.
- (`FixedWaterActivityResult`) — In a split curve, the sigmoid applies within the selected overlap.
- (`FixedWaterActivityResult`) — Below the alpha range, beta receives all organics. If necessary,
- (`FixedWaterActivityResult`) — the last beta interval is solved directly up to the alpha range.
- (`FixedWaterActivityResult`) — An unavailable branch reports its nearest endpoint with zero weight.
- (`FixedWaterActivityResult`) — At saturation the water-rich limit uses the grid's minimum organic
- (`FixedWaterActivityResult`) — mole fraction. These interpolation rules do not determine stability.

**Raises**

- `ValueError` — If a target lies outside [0, 1] or cannot be bracketed
and resolved between the selected BAT interpolation ranges.

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/water_activity.py#L165-L343)
