# particula.activity.phase_separation

*module*

Phase separation utilities for organic–water systems.

Implements BAT (Binary Activity Thermodynamics) phase-separation helpers used
by the activity module to identify liquid–liquid phase separation (LLPS) and
compute transfer functions.

> **Constants**
>
> MIN_SPREAD_IN_AW: Minimum allowed spread in water activity when computing
>     the transition width for :func:`get_bat_alpha_phase_fraction`. This
>     stabilizes the logistic transfer at very small activity ranges.
>     Value: 1e-6 (dimensionless).
> 
> Q_ALPHA_AT_1PHASE_AW: Target :math:`q_\alpha` value at the single-phase
>     activity boundary. Used to calibrate the sigmoid steepness in
>     :func:`get_bat_alpha_phase_fraction`. Value: 0.99 (dimensionless).

> **References**
>
> Gorkowski, K., Preston, T. C., & Zuend, A. (2019).
> Relative-humidity-dependent organic aerosol thermodynamics via an
> efficient reduced-complexity model. Atmospheric Chemistry and Physics.
> https://doi.org/10.5194/acp-19-13383-2019

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/phase_separation.py#L1-L1)

## particula.activity.phase_separation.MIN_SPREAD_IN_AW

*attribute* · *module attribute*

```python
MIN_SPREAD_IN_AW: float = 10 ** -6
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/phase_separation.py#L32-L32)

## particula.activity.phase_separation.Q_ALPHA_AT_1PHASE_AW

*attribute* · *module attribute*

```python
Q_ALPHA_AT_1PHASE_AW: float = 0.99
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/phase_separation.py#L33-L33)

## particula.activity.phase_separation.find_phase_sep_index

*attribute* · *module attribute*

```python
find_phase_sep_index = _deprecated_alias('find_phase_sep_index', get_activity_phase_separation_indices)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/phase_separation.py#L280-L282)

## particula.activity.phase_separation.find_phase_separation

*attribute* · *module attribute*

```python
find_phase_separation = _deprecated_alias('find_phase_separation', get_binary_phase_separation)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/phase_separation.py#L283-L285)

## particula.activity.phase_separation.organic_water_single_phase

*attribute* · *module attribute*

```python
organic_water_single_phase = _deprecated_alias('organic_water_single_phase', get_organic_water_miscibility_threshold)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/phase_separation.py#L277-L279)

## particula.activity.phase_separation.get_activity_phase_separation_indices

*function*

```python
def get_activity_phase_separation_indices(activity_data: NDArray[np.float64]) -> dict[str, int]
```

Screen a sampled activity curve for possible phase separation.

The detector uses at least four samples to check for changes in the
sign of successive differences. A transition to or from a flat segment
counts as a sign change. The flags alone do not establish coexistence.

**Parameters**

- `activity_data` (`NDArray[np.float64]`) — One-dimensional array of dimensionless activities ordered by composition.

**Returns**

- (`dict[str, int]`) — Dictionary with detection flags and zero-based sample indices: phase_sep_activity: 1 if any activity exceeds 1, else 0. phase_sep_curve: 1 if the sign of the differences changes, else 0. index_phase_sep_starts: Start index of the candidate region. index_phase_sep_end: End index of the candidate region.
- (`dict[str, int]`) — When phase_sep_curve is 0, both indices identify the sample closest
- (`dict[str, int]`) — to unit activity.

**Raises**

- `ValueError` — If the input is not a one-dimensional curve with at least
four samples.

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/phase_separation.py#L67-L121)

## particula.activity.phase_separation.get_bat_alpha_phase_fraction

*function*

```python
def get_bat_alpha_phase_fraction(separation_activity: Union[float, NDArray[np.float64]], activities: Union[float, NDArray[np.float64]]) -> np.ndarray
```

Compute :math:`q_\alpha` transition using a squeezed logistic curve.

Maps activity values to a smooth transition between phase-separated and
single-phase regimes. The sigmoid is calibrated so that
:data:`Q_ALPHA_AT_1PHASE_AW` is reached at the single-phase boundary and
the transition width is bounded below by :data:`MIN_SPREAD_IN_AW`.

Gorkowski et al. (2019), Equations 20–21, define the transition width
and sigmoid. A zero separation activity denotes complete miscibility.

**Parameters**

- `separation_activity` (`Union[float, NDArray[np.float64]]`) — Dimensionless activity at which each mixture transitions between phases. Use zero for a fully miscible mixture.
- `activities` (`Union[float, NDArray[np.float64]]`) — Dimensionless water activities to evaluate. Must broadcast with ``separation_activity``.

**Returns**

- (`np.ndarray`) — Fractions of organic mass assigned to the water-rich alpha phase,
- (`np.ndarray`) — with the broadcast input shape.

**Examples**

```pycon
>>> get_bat_alpha_phase_fraction(0.8, np.array([0.7, 0.8, 0.9]))
array(...)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/phase_separation.py#L231-L273)

## particula.activity.phase_separation.get_binary_phase_separation

*function*

```python
def get_binary_phase_separation(activity_water: NDArray[np.float64], activity_org: NDArray[np.float64]) -> Dict[str, Union[int, float]]
```

Check for phase separation across water and organic activity curves.

The water curve determines the detection flag. When it is set, both
curves contribute candidate boundary indices. Otherwise, the three
indices retain the legacy value 2 and the activities report the third
water sample. Only interpret these fields as boundaries when
``phase_sep_check`` is 1.

**Parameters**

- `activity_water` (`NDArray[np.float64]`) — One-dimensional array of dimensionless water activities ordered by composition, with at least four samples.
- `activity_org` (`NDArray[np.float64]`) — Dimensionless organic activities on the same grid.

**Returns**

- (`Dict[str, Union[int, float]]`) — Dictionary containing: phase_sep_check: The water curve's phase_sep_curve flag from     :func:`get_activity_phase_separation_indices`. lower_seperation_index: Lower separation index across both series. upper_seperation_index: Upper separation index across both series. matching_upper_seperation_index: If water activity ends higher     than it starts, the first sample at or after the lower index     above the upper activity. Otherwise, the first sample before     the lower index below the upper activity. Defaults to the     lower index if no sample qualifies. lower_seperation: Water activity at lower separation index. upper_seperation: Water activity at upper separation index. matching_upper_seperation: Water activity at the matched index.

**Raises**

- `ValueError` — If either curve is not one-dimensional, has fewer than
four samples, or the curves differ in length.

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/phase_separation.py#L124-L228)

## particula.activity.phase_separation.get_organic_water_miscibility_threshold

*function*

```python
def get_organic_water_miscibility_threshold(molar_mass_ratio: Union[int, float, list, np.ndarray]) -> np.ndarray
```

Compute single-phase O:C limit for organic–water mixtures.

Converts the molar mass ratio (:math:`MW_{water} / MW_{organic}`) to the
oxygen-to-carbon threshold above which mixtures remain single phase.
Below this threshold, liquid–liquid phase separation (LLPS) is possible.

**Parameters**

- `molar_mass_ratio` (`Union[int, float, list, np.ndarray]`) — Molar mass ratio with respect to water.

**Returns**

- (`np.ndarray`) — Single-phase O:C crossover point as a NumPy array.

**Examples**

```pycon
>>> get_organic_water_miscibility_threshold(molar_mass_ratio=0.1)
array(...)
```

> **References**
>
> Gorkowski et al. (2019).
> https://doi.org/10.5194/acp-19-13383-2019

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/phase_separation.py#L36-L64)

## particula.activity.phase_separation.q_alpha

*function*

```python
def q_alpha(seperation_activity: Union[float, NDArray[np.float64]], activities: Union[float, NDArray[np.float64]]) -> np.ndarray
```

Deprecated alias accepting the original misspelled keyword.

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/phase_separation.py#L288-L294)
