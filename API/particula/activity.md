# particula.activity

*module*

Particula activity sub-package.

Provides Binary Activity Thermodynamics (BAT) helpers for organic–water
thermodynamics. Public APIs cover BAT activity coefficients, Gibbs mixing
weights, ratio conversions, and phase-separation diagnostics derived from
Gorkowski, Preston, and Zuend (2019). The package re-exports constants and
helper routines to simplify imports and keep validation consistent.

> **References**
>
> Gorkowski, K., Preston, T. C., & Zuend, A. (2019).
> Relative-humidity-dependent organic aerosol thermodynamics via an
> efficient reduced-complexity model. Atmospheric Chemistry and Physics.
> https://doi.org/10.5194/acp-19-13383-2019

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/__init__.py#L1-L1)

## particula.activity.G19_FIT_HIGH

*attribute* · *module attribute*

```python
G19_FIT_HIGH = FitValues(a1=[5.92155, -2.528295, -3.883017, -7.898128], a2=[-100.0, -100.0, 1.353916, -11.60145], s=[-0.07868187, 3.65086])
```

Re-exported from: `particula.activity.bat_coefficients`

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/bat_coefficients.py#L38-L42)

## particula.activity.G19_FIT_LOW

*attribute* · *module attribute*

```python
G19_FIT_LOW = FitValues(a1=[7.089476, -7.71186, -38.85941, -100.0], a2=[-0.6226781, -100.0, 3.081244e-09, 61.88812], s=[-5.988895, 6.940689])
```

Re-exported from: `particula.activity.bat_coefficients`

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/bat_coefficients.py#L28-L32)

## particula.activity.G19_FIT_MID

*attribute* · *module attribute*

```python
G19_FIT_MID = FitValues(a1=[5.872214, -4.535007, -5.129327, -28.09232], a2=[-0.9740486, -100.0, 2.109751, -23.67683], s=[-1.219164, 4.742729])
```

Re-exported from: `particula.activity.bat_coefficients`

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/bat_coefficients.py#L33-L37)

## particula.activity.MIN_SPREAD_IN_AW

*attribute* · *module attribute*

```python
MIN_SPREAD_IN_AW: float = 10 ** -6
```

Re-exported from: `particula.activity.phase_separation`

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/phase_separation.py#L33-L33)

## particula.activity.Q_ALPHA_AT_1PHASE_AW

*attribute* · *module attribute*

```python
Q_ALPHA_AT_1PHASE_AW: float = 0.99
```

Re-exported from: `particula.activity.phase_separation`

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/phase_separation.py#L34-L34)

## particula.activity.bat_activity_coefficients

*attribute* · *module attribute*

```python
bat_activity_coefficients = _deprecated_alias('bat_activity_coefficients', get_bat_activity_coefficients)
```

Re-exported from: `particula.activity.activity_coefficients`

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/activity_coefficients.py#L137-L139)

## particula.activity.bat_blending_weights

*attribute* · *module attribute*

```python
bat_blending_weights = _deprecated_alias('bat_blending_weights', get_bat_blending_weights)
```

Re-exported from: `particula.activity.bat_blending`

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/bat_blending.py#L124-L126)

## particula.activity.coefficients_c

*attribute* · *module attribute*

```python
coefficients_c = _deprecated_alias('coefficients_c', get_bat_fit_coefficient)
```

Re-exported from: `particula.activity.bat_coefficients`

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/bat_coefficients.py#L89-L89)

## particula.activity.convert_to_oh_equivalent

*attribute* · *module attribute*

```python
convert_to_oh_equivalent = _deprecated_alias('convert_to_oh_equivalent', get_bat_hydroxyl_equivalent_descriptors)
```

Re-exported from: `particula.activity.convert_functional_group`

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/convert_functional_group.py#L107-L109)

## particula.activity.find_phase_sep_index

*attribute* · *module attribute*

```python
find_phase_sep_index = _deprecated_alias('find_phase_sep_index', get_activity_phase_separation_indices)
```

Re-exported from: `particula.activity.phase_separation`

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/phase_separation.py#L284-L286)

## particula.activity.find_phase_separation

*attribute* · *module attribute*

```python
find_phase_separation = _deprecated_alias('find_phase_separation', get_binary_phase_separation)
```

Re-exported from: `particula.activity.phase_separation`

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/phase_separation.py#L287-L289)

## particula.activity.from_molar_mass_ratio

*attribute* · *module attribute*

```python
from_molar_mass_ratio = _deprecated_alias('from_molar_mass_ratio', get_molar_mass_from_ratio)
```

Re-exported from: `particula.activity.ratio`

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/ratio.py#L93-L95)

## particula.activity.gibbs_free_energy

*attribute* · *module attribute*

```python
gibbs_free_energy = _deprecated_alias('gibbs_free_energy', get_gibbs_free_energy_of_mixing)
```

Re-exported from: `particula.activity.gibbs`

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/gibbs.py#L55-L57)

## particula.activity.gibbs_mix_weight

*attribute* · *module attribute*

```python
gibbs_mix_weight = _deprecated_alias('gibbs_mix_weight', get_blended_bat_excess_gibbs_energy_and_derivative)
```

Re-exported from: `particula.activity.gibbs_mixing`

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/gibbs_mixing.py#L303-L305)

## particula.activity.gibbs_of_mixing

*attribute* · *module attribute*

```python
gibbs_of_mixing = _deprecated_alias('gibbs_of_mixing', get_bat_excess_gibbs_energy_and_derivative)
```

Re-exported from: `particula.activity.gibbs_mixing`

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/gibbs_mixing.py#L300-L302)

## particula.activity.organic_water_single_phase

*attribute* · *module attribute*

```python
organic_water_single_phase = _deprecated_alias('organic_water_single_phase', get_organic_water_miscibility_threshold)
```

Re-exported from: `particula.activity.phase_separation`

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/phase_separation.py#L281-L283)

## particula.activity.to_molar_mass_ratio

*attribute* · *module attribute*

```python
to_molar_mass_ratio = _deprecated_alias('to_molar_mass_ratio', get_molar_mass_ratio)
```

Re-exported from: `particula.activity.ratio`

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/ratio.py#L90-L92)

## particula.activity.FitValues

*class*

```python
class FitValues(NamedTuple)
```

Bases: `NamedTuple`

Re-exported from: `particula.activity.bat_coefficients`

Named tuple for the fit values for the activity model.

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/bat_coefficients.py#L20-L25)

### particula.activity.FitValues.a1

*attribute* · *instance attribute*

```python
a1: List[float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/bat_coefficients.py#L23-L23)

### particula.activity.FitValues.a2

*attribute* · *instance attribute*

```python
a2: List[float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/bat_coefficients.py#L24-L24)

### particula.activity.FitValues.s

*attribute* · *instance attribute*

```python
s: List[float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/bat_coefficients.py#L25-L25)

## particula.activity.get_activity_phase_separation_indices

*function*

```python
def get_activity_phase_separation_indices(activity_data: NDArray[np.float64]) -> dict[str, int]
```

Re-exported from: `particula.activity.phase_separation`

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

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/phase_separation.py#L69-L124)

## particula.activity.get_bat_activity_coefficients

*function*

```python
def get_bat_activity_coefficients(molar_mass_ratio: Union[float, NDArray[np.float64]], organic_mole_fraction: Union[float, NDArray[np.float64]], oxygen2carbon: Union[float, NDArray[np.float64]], density: Union[float, NDArray[np.float64]], functional_group: Optional[Union[str, List[str]]] = None) -> Tuple[Union[float, NDArray[np.float64]], Union[float, NDArray[np.float64]], Union[float, NDArray[np.float64]], Union[float, NDArray[np.float64]], Union[float, NDArray[np.float64]], Union[float, NDArray[np.float64]]]
```

Re-exported from: `particula.activity.activity_coefficients`

Calculate the activity coefficients for water-organic mixtures.

Uses the BAT (Binary Activity Thermodynamics) model to compute activity
coefficients for binary organic-water mixtures based on AIOMFAC-derived
fits. Optionally converts functional groups to OH-equivalent form to align
with the BAT parameterization.

**Parameters**

- `molar_mass_ratio` (`Union[float, NDArray[np.float64]]`) — Ratio of the molecular weight of water to the molecular weight of organic matter (dimensionless).
- `organic_mole_fraction` (`Union[float, NDArray[np.float64]]`) — Molar fraction of organic matter in the mixture. Range: [0, 1].
- `oxygen2carbon` (`Union[float, NDArray[np.float64]]`) — Oxygen-to-carbon ratio in the organic compound.
- `density` (`Union[float, NDArray[np.float64]]`) — Density of the organic component in kg/m³.
- `functional_group` (`Optional[Union[str, List[str]]]`) (default: `None`) — Optional functional group(s) of the organic compound (e.g., "alcohol", "carboxylic_acid", "ether").

**Returns**

- (`Tuple[Union[float, NDArray[np.float64]], Union[float, NDArray[np.float64]], Union[float, NDArray[np.float64]], Union[float, NDArray[np.float64]], Union[float, NDArray[np.float64]], Union[float, NDArray[np.float64]]]`) — Tuple of six values: activity_water: Thermodynamic activity of water (:math:`a_w`).     Range: [0, 1] for stable systems. activity_organic: Thermodynamic activity of the organic component     (:math:`a_{org}`). Range: [0, 1] for stable systems. mass_water: Mass fraction of water in the mixture. Range: [0, 1]. mass_organic: Mass fraction of organic; :math:`1 - mass_water`. gamma_water: Activity coefficient of water (:math:`\gamma_w`). gamma_organic: Activity coefficient of the organic component     (:math:`\gamma_{org}`).

**Examples**

```pycon
>>> from particula.activity import get_bat_activity_coefficients
>>> a_w, a_org, m_w, m_org, g_w, g_org = get_bat_activity_coefficients(
...     molar_mass_ratio=0.09,
...     organic_mole_fraction=0.3,
...     oxygen2carbon=0.4,
...     density=1400.0,
... )
```

> **References**
>
> Gorkowski et al. (2019), Equations 1-6 and SI S1-S2.
> https://doi.org/10.5194/acp-19-13383-2019

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/activity_coefficients.py#L33-L133)

## particula.activity.get_bat_alpha_phase_fraction

*function*

```python
def get_bat_alpha_phase_fraction(separation_activity: Union[float, NDArray[np.float64]], activities: Union[float, NDArray[np.float64]]) -> np.ndarray
```

Re-exported from: `particula.activity.phase_separation`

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

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/phase_separation.py#L235-L277)

## particula.activity.get_bat_blending_weights

*function*

```python
def get_bat_blending_weights(molar_mass_ratio: Union[float, NDArray[np.float64]], oxygen2carbon: Union[float, NDArray[np.float64]]) -> NDArray[np.float64]
```

Re-exported from: `particula.activity.bat_blending`

Estimate BAT blending weights for oxygen-rich regimes.

**Parameters**

- `molar_mass_ratio` (`Union[float, NDArray[np.float64]]`) — Ratio of water to organic matter. Must be positive.
- `oxygen2carbon` (`Union[float, NDArray[np.float64]]`) — Oxygen-to-carbon ratio. Must be nonnegative.

**Returns**

- (`NDArray[np.float64]`) — NDArray[np.float64]: Blending weights for the low, mid, and high oxygen regions. Scalar inputs return shape (3,), array inputs return (n, 3) where n is the length of ``oxygen2carbon``.

**Examples**

```pycon
>>> from particula.activity.bat_blending import get_bat_blending_weights
>>> get_bat_blending_weights(molar_mass_ratio=0.5, oxygen2carbon=0.35)
array([0.00000000e+00, 9.11531178e-05, 9.99908847e-01])
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/bat_blending.py#L21-L65)

## particula.activity.get_bat_excess_gibbs_energy_and_derivative

*function*

```python
def get_bat_excess_gibbs_energy_and_derivative(molar_mass_ratio: Union[float, NDArray[np.float64]], organic_mole_fraction: Union[float, NDArray[np.float64]], oxygen2carbon: Union[float, NDArray[np.float64]], density: Union[float, NDArray[np.float64]], fit_dict: FitValues) -> Tuple[Union[float, NDArray[np.float64]], Union[float, NDArray[np.float64]]]
```

Re-exported from: `particula.activity.gibbs_mixing`

Compute the Gibbs free energy of mixing for a single fit region.

This helper evaluates the Gibbs energy and its derivative for the low,
mid, or high O:C fit indicated by ``fit_dict``. The calculation follows
Gorkowski et al. (2019) with AIOMFAC-derived coefficients and normalizes
by :math:`RT` to remain dimensionless.

**Parameters**

- `molar_mass_ratio` (`Union[float, NDArray[np.float64]]`) — Ratio of water to organic molar mass (:math:`MW_{water} / MW_{organic}`). Dimensionless.
- `organic_mole_fraction` (`Union[float, NDArray[np.float64]]`) — Mole fraction of the organic component. Range: [0, 1].
- `oxygen2carbon` (`Union[float, NDArray[np.float64]]`) — Oxygen-to-carbon ratio for the organic compound.
- `density` (`Union[float, NDArray[np.float64]]`) — Mixture density in kg/m^3 assuming water is the other phase.
- `fit_dict` (`FitValues`) — Fit constants defining the selected O:C region (low, mid, or high) from the BAT parameterization.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — Tuple containing the Gibbs mixing energy and its derivative with
- (`Union[float, NDArray[np.float64]]`) — respect to the organic mole fraction. Both values are normalized by
- (`Tuple[Union[float, NDArray[np.float64]], Union[float, NDArray[np.float64]]]`) — math:`RT` and share the shape of ``organic_mole_fraction``.

**Examples**

```pycon
>>> from particula import activity
>>> g_mix, dg_dx = activity.get_bat_excess_gibbs_energy_and_derivative(
...     molar_mass_ratio=0.09,
...     organic_mole_fraction=0.3,
...     oxygen2carbon=0.4,
...     density=1400.0,
...     fit_dict=G19_FIT_LOW,
... )
```

> **References**
>
> Gorkowski, K., Preston, T. C., & Zuend, A. (2019), Equations 1-6 and
> Supplementary Information S1-S2. https://doi.org/10.5194/acp-19-13383-2019

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/gibbs_mixing.py#L31-L123)

## particula.activity.get_bat_fit_coefficient

*function*

```python
def get_bat_fit_coefficient(molar_mass_ratio: Union[float, NDArray[np.float64]], oxygen2carbon: Union[float, NDArray[np.float64]], fit_values: List[float]) -> FloatArray
```

Re-exported from: `particula.activity.bat_coefficients`

Compute fitted BAT coefficients from published parameters.

**Parameters**

- `molar_mass_ratio` (`Union[float, NDArray[np.float64]]`) — Water-to-organic molar mass ratio.
- `oxygen2carbon` (`Union[float, NDArray[np.float64]]`) — Oxygen-to-carbon ratio.
- `fit_values` (`List[float]`) — Four fit parameters for one coefficient, such as ``FitValues.a1`` or ``FitValues.a2``.

**Returns**

- (`FloatArray`) — Dimensionless coefficient with the broadcast shape of the molar
- (`FloatArray`) — mass and oxygen-to-carbon ratios.

**Examples**

```pycon
>>> from particula.activity.bat_coefficients import (
...     get_bat_fit_coefficient,
...     G19_FIT_MID,
... )
>>> get_bat_fit_coefficient(
...     molar_mass_ratio=0.5,
...     oxygen2carbon=1.2,
...     fit_values=G19_FIT_MID.a1,
... )
0.025427174197017652
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/bat_coefficients.py#L47-L85)

## particula.activity.get_bat_hydroxyl_equivalent_descriptors

*function*

```python
def get_bat_hydroxyl_equivalent_descriptors(oxygen2carbon: FloatArray, molar_mass_ratio: FloatArray, functional_group: Optional[Union[str, Sequence[str]]] = None) -> Tuple[FloatArray, FloatArray]
```

Re-exported from: `particula.activity.convert_functional_group`

Convert oxygen and molar mass ratios for BAT functional groups.

**Parameters**

- `oxygen2carbon` (`FloatArray`) — The oxygen to carbon ratio.
- `molar_mass_ratio` (`FloatArray`) — The molar mass ratio of water to organic matter.
- `functional_group` (`Optional[Union[str, Sequence[str]]]`) (default: `None`) — Optional functional group requiring adjustments. Supported values are ``None``, ``"alcohol"``, ``"ether"``, and ``"carboxylic_acid"``.

**Returns**

- (`FloatArray`) — Tuple containing the converted oxygen2carbon and molar_mass_ratio.
- (`FloatArray`) — Scalar inputs return scalars, array inputs return ``np.ndarray``.

**Raises**

- `ValueError` — If ``functional_group`` is not one of the supported values.

**Examples**

```pycon
>>> from particula.activity.convert_functional_group import (
...     get_bat_hydroxyl_equivalent_descriptors,
... )
>>> get_bat_hydroxyl_equivalent_descriptors(
...     oxygen2carbon=0.3,
...     molar_mass_ratio=0.1,
...     functional_group="carboxylic_acid",
... )
(2.3, 45.1)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/convert_functional_group.py#L53-L103)

## particula.activity.get_binary_phase_separation

*function*

```python
def get_binary_phase_separation(activity_water: NDArray[np.float64], activity_org: NDArray[np.float64]) -> Dict[str, Union[int, float]]
```

Re-exported from: `particula.activity.phase_separation`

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

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/phase_separation.py#L127-L232)

## particula.activity.get_blended_bat_excess_gibbs_energy_and_derivative

*function*

```python
def get_blended_bat_excess_gibbs_energy_and_derivative(molar_mass_ratio: Union[float, NDArray[np.float64]], organic_mole_fraction: Union[float, NDArray[np.float64]], oxygen2carbon: Union[float, NDArray[np.float64]], density: Union[float, NDArray[np.float64]], functional_group: Optional[str] = None) -> Tuple[Union[float, NDArray[np.float64]], Union[float, NDArray[np.float64]]]
```

Re-exported from: `particula.activity.gibbs_mixing`

Blend Gibbs mixing energies across O:C regimes for BAT activity.

The BAT model interpolates between Gorkowski et al. (2019) fits for low,
mid, and high oxygen-to-carbon ratios. :func:`get_bat_blending_weights`
gives smooth transitions so downstream activity coefficient
calculations remain continuous regardless of single-compound inputs or
vectorized batches.

**Parameters**

- `molar_mass_ratio` (`Union[float, NDArray[np.float64]]`) — Ratio of water to organic molar mass (:math:`MW_{water} / MW_{organic}`). Dimensionless.
- `organic_mole_fraction` (`Union[float, NDArray[np.float64]]`) — Mole fraction of the organic component. Range: [0, 1].
- `oxygen2carbon` (`Union[float, NDArray[np.float64]]`) — Oxygen-to-carbon atomic ratio of the organic compound.
- `density` (`Union[float, NDArray[np.float64]]`) — Density of the organic compound in kg/m^3.
- `functional_group` (`Optional[str]`) (default: `None`) — Optional functional group for OH-equivalent conversion (e.g., "alcohol", "carboxylic_acid", "ether").

**Returns**

- (`Tuple[Union[float, NDArray[np.float64]], Union[float, NDArray[np.float64]]]`) — Tuple containing: gibbs_mix: Gibbs energy of mixing normalized by :math:`RT`     (dimensionless). derivative_gibbs: Derivative of Gibbs energy with respect to the     organic mole fraction, normalized by :math:`RT`.

**Examples**

```pycon
>>> from particula import activity
>>> evaluate = (
...     activity.get_blended_bat_excess_gibbs_energy_and_derivative
... )
>>> result = evaluate(
...     molar_mass_ratio=0.09,
...     organic_mole_fraction=0.3,
...     oxygen2carbon=0.4,
...     density=1400.0,
... )
```

> **References**
>
> Gorkowski et al. (2019), Section 2.2 and SI S2.
> https://doi.org/10.5194/acp-19-13383-2019

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/gibbs_mixing.py#L127-L210)

## particula.activity.get_gibbs_free_energy_of_mixing

*function*

```python
def get_gibbs_free_energy_of_mixing(organic_mole_fraction: NDArray[np.float64], gibbs_mix: NDArray[np.float64]) -> Tuple[NDArray[np.float64], NDArray[np.float64]]
```

Re-exported from: `particula.activity.gibbs`

Compute dimensionless molar Gibbs energies of mixing for one liquid.

The reference states are the pure liquids at the same temperature and
pressure. Multiply either result by RT to recover joules per mole of
mixture, with R in J/(mol K) and T in kelvin.

**Parameters**

- `organic_mole_fraction` (`NDArray[np.float64]`) — Organic mole fraction from 0 to 1.
- `gibbs_mix` (`NDArray[np.float64]`) — Excess molar Gibbs energy divided by RT (dimensionless). Its shape must broadcast with the organic mole fraction.

**Returns**

- (`NDArray[np.float64]`) — The ideal mixing energy at each input composition and the total
- (`NDArray[np.float64]`) — mixing energy (ideal plus excess) at the broadcast shape, both
- (`Tuple[NDArray[np.float64], NDArray[np.float64]]`) — divided by RT.

> **References**
>
> DeVoe, H. (2020). Thermodynamics and Chemistry, 2nd ed., version 10,
> Eqs. 11.1.8 and 11.1.14.

**Examples**

```pycon
>>> import numpy as np
>>> from particula.activity.gibbs import get_gibbs_free_energy_of_mixing
>>> x_org = np.array([0.2, 0.5, 0.8])
>>> g_mix = np.array([0.1, 0.2, 0.1])
>>> g_ideal, g_real = get_gibbs_free_energy_of_mixing(x_org, g_mix)
>>> g_ideal.shape, g_real.shape
((3,), (3,))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/gibbs.py#L13-L51)

## particula.activity.get_molar_mass_from_ratio

*function*

```python
def get_molar_mass_from_ratio(molar_mass_ratio: Union[float, Iterable[float], NDArray[np.float64]], other_molar_mass: float = 18.01528) -> FloatArray
```

Re-exported from: `particula.activity.ratio`

Convert molar mass ratio to organic molar mass.

**Parameters**

- `molar_mass_ratio` (`Union[float, Iterable[float], NDArray[np.float64]]`) — Molar mass ratio (MW water / MW organic). Must be positive.
- `other_molar_mass` (`float`) (default: `18.01528`) — Reference molar mass (default water, 18.01528 g/mol). Must be positive.

**Returns**

- (`FloatArray`) — Organic molar mass. Float for scalar input; ndarray for list/array
- (`FloatArray`) — input.

**Raises**

- `ValueError` — If molar_mass_ratio or other_molar_mass is not positive.

**Examples**

```pycon
>>> get_molar_mass_from_ratio(0.5)
36.03056
>>> get_molar_mass_from_ratio([0.5, 1.0])
array([36.03056, 18.01528])
>>> get_molar_mass_from_ratio(np.array([0.25]))
array([72.06112])
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/ratio.py#L47-L86)

## particula.activity.get_molar_mass_ratio

*function*

```python
def get_molar_mass_ratio(molar_mass: Union[float, Iterable[float], NDArray[np.float64]], other_molar_mass: float = 18.01528) -> FloatArray
```

Re-exported from: `particula.activity.ratio`

Convert to molar mass ratio (MW water / MW organic).

**Parameters**

- `molar_mass` (`Union[float, Iterable[float], NDArray[np.float64]]`) — Organic molar mass, in the same units as the reference.
- `other_molar_mass` (`float`) (default: `18.01528`) — Reference molar mass (default water, 18.01528 g/mol). Must be positive.

**Returns**

- (`FloatArray`) — Molar mass ratio. Float for scalar input; ndarray for list/array input.

**Raises**

- `ValueError` — If molar_mass or other_molar_mass is not positive.

**Examples**

```pycon
>>> get_molar_mass_ratio(36.03)
0.5
>>> get_molar_mass_ratio([36.03, 18.01528])
array([0.5, 1. ])
>>> get_molar_mass_ratio(np.array([72.06]))
array([0.25])
```

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/ratio.py#L14-L44)

## particula.activity.get_organic_water_miscibility_threshold

*function*

```python
def get_organic_water_miscibility_threshold(molar_mass_ratio: Union[int, float, list, np.ndarray]) -> np.ndarray
```

Re-exported from: `particula.activity.phase_separation`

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

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/phase_separation.py#L37-L66)

## particula.activity.q_alpha

*function*

```python
def q_alpha(seperation_activity: Union[float, NDArray[np.float64]], activities: Union[float, NDArray[np.float64]]) -> np.ndarray
```

Re-exported from: `particula.activity.phase_separation`

Deprecated alias accepting the original misspelled keyword.

[View source](https://github.com/uncscode/particula/blob/main/particula/activity/phase_separation.py#L292-L298)

**Modules**

- `particula.activity._capture`
- `particula.activity._compat`
- `particula.activity.activity_coefficients`
- `particula.activity.bat_blending`
- `particula.activity.bat_coefficients`
- `particula.activity.convert_functional_group`
- `particula.activity.gibbs`
- `particula.activity.gibbs_mixing`
- `particula.activity.phase_separation`
- `particula.activity.ratio`
- `particula.activity.water_activity`
