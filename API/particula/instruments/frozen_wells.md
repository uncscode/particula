# particula.instruments.frozen_wells

*module*

Cumulative immersion activity from reported frozen-well counts.

Vali (2019), Eq. 4, gives the cumulative liquid transform
(https://doi.org/10.5194/amt-12-1219-2019). Creamean et al. (2025), Eq. 1,
normalize to sampled air (https://doi.org/10.5194/essd-17-6943-2025).
The matched-blank subtraction and count intervals are separate choices here.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L1-L1)

## particula.instruments.frozen_wells._Count

*attribute* · *module attribute*

```python
_Count = int | np.integer | Literal['censored'] | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L17-L17)

## particula.instruments.frozen_wells._Status

*attribute* · *module attribute*

```python
_Status = Literal['missing', 'censored', 'zero', 'partial', 'saturated']
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L18-L18)

## particula.instruments.frozen_wells.ImmersionActivity

*class* · *dataclass*

```python
class ImmersionActivity
```

Signed result at one temperature, with air at 0 °C and 101.32 kPa.

**Attributes**

- `sample_status` (`_Status`) — "missing", "censored", "zero", "partial" or "saturated".
- `blank_status` (`_Status`) — Same flags for the independent matched blank. A saturated blank leaves the comparison unresolved.
- `gross_mean_per_well` (`float | None`) — Sample equivalents per well, including background.
- `blank_mean_per_well` (`float | None`) — Background equivalents per well.
- `standard_l_per_well` (`float`) — Sampled standard liters represented by one well.
- `equivalents_per_standard_l` (`float | None`) — Signed excess per standard liter.
- `lower_per_standard_l` (`float | None`) — Lower pointwise count limit in the same units.
- `upper_per_standard_l` (`float | None`) — Upper limit, infinite for a saturated sample with an unsaturated measured blank.
- `compatible_with_zero` (`bool | None`) — Whether the signed interval contains zero.

Unavailable values are None, including means at saturation. A missing or
censored report on either side, or a saturated blank, leaves both limits
and compatibility unavailable.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L21-L51)

### particula.instruments.frozen_wells.ImmersionActivity.blank_mean_per_well

*attribute* · *instance attribute*

```python
blank_mean_per_well: float | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L46-L46)

### particula.instruments.frozen_wells.ImmersionActivity.blank_status

*attribute* · *instance attribute*

```python
blank_status: _Status
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L44-L44)

### particula.instruments.frozen_wells.ImmersionActivity.compatible_with_zero

*attribute* · *instance attribute*

```python
compatible_with_zero: bool | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L51-L51)

### particula.instruments.frozen_wells.ImmersionActivity.equivalents_per_standard_l

*attribute* · *instance attribute*

```python
equivalents_per_standard_l: float | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L48-L48)

### particula.instruments.frozen_wells.ImmersionActivity.gross_mean_per_well

*attribute* · *instance attribute*

```python
gross_mean_per_well: float | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L45-L45)

### particula.instruments.frozen_wells.ImmersionActivity.lower_per_standard_l

*attribute* · *instance attribute*

```python
lower_per_standard_l: float | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L49-L49)

### particula.instruments.frozen_wells.ImmersionActivity.sample_status

*attribute* · *instance attribute*

```python
sample_status: _Status
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L43-L43)

### particula.instruments.frozen_wells.ImmersionActivity.standard_l_per_well

*attribute* · *instance attribute*

```python
standard_l_per_well: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L47-L47)

### particula.instruments.frozen_wells.ImmersionActivity.upper_per_standard_l

*attribute* · *instance attribute*

```python
upper_per_standard_l: float | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L50-L50)

### particula.instruments.frozen_wells.ImmersionActivity.__init__

*method*

```python
def __init__(sample_status: _Status, blank_status: _Status, gross_mean_per_well: float | None, blank_mean_per_well: float | None, standard_l_per_well: float, equivalents_per_standard_l: float | None, lower_per_standard_l: float | None, upper_per_standard_l: float | None, compatible_with_zero: bool | None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L0-L0)

## particula.instruments.frozen_wells._Wells

*class*

```python
class _Wells(NamedTuple)
```

Bases: `NamedTuple`

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L54-L57)

### particula.instruments.frozen_wells._Wells.limits

*attribute* · *instance attribute*

```python
limits: tuple[float, float] | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L57-L57)

### particula.instruments.frozen_wells._Wells.mean

*attribute* · *instance attribute*

```python
mean: float | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L56-L56)

### particula.instruments.frozen_wells._Wells.status

*attribute* · *instance attribute*

```python
status: _Status
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L55-L55)

## particula.instruments.frozen_wells._integer

*function*

```python
def _integer(value: int | np.integer, name: str) -> int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L60-L65)

## particula.instruments.frozen_wells._positive

*function*

```python
def _positive(value: float, name: str) -> float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L100-L106)

## particula.instruments.frozen_wells._wells

*function*

```python
def _wells(frozen: _Count, total: int | np.integer | None, name: str) -> _Wells
```

Transform a 97.5% equal-tailed Clopper-Pearson interval to means.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L68-L97)

## particula.instruments.frozen_wells.infer_immersion_activity

*function*

```python
def infer_immersion_activity(sample_frozen: _Count, sample_wells: int | np.integer | None, blank_frozen: _Count, blank_wells: int | np.integer | None, well_volume_ul: float, suspension_volume_ml: float, air_volume_standard_l: float, dilution_factor: float = 1.0) -> ImmersionActivity
```

Infer cumulative immersion-active equivalents at one temperature.

Use independent, equal-volume wells with Poisson allocation and a matched
additive background under the same dilution and temperature history.
Transform each frozen fraction f to -ln(1-f) before subtraction. Negative
differences diagnose excess blank activity. No aerosol state is involved.

Subtracting opposite endpoints of two exact 97.5% binomial intervals
bounds the chance of reporting an interval that misses the true
difference at 5% across all repeats at one temperature. This bound need
not hold conditional on an unsaturated blank. It covers counting alone,
excluding volume, recovery and blank variability across filters.

**Parameters**

- `sample_frozen` (`_Count`) — Cumulative frozen count, None for missing or "censored" for a report without an exact count.
- `sample_wells` (`int | np.integer | None`) — Positive integer total, optional for unavailable counts.
- `blank_frozen` (`_Count`) — Matched blank count with the same reporting conventions.
- `blank_wells` (`int | np.integer | None`) — Independent blank total, which may differ from the sample.
- `well_volume_ul` (`float`) — Liquid volume of one well in microliters.
- `suspension_volume_ml` (`float`) — Represented suspension before dilution in mL.
- `air_volume_standard_l` (`float`) — Air sampled in standard liters at 0 °C and 101.32 kPa. Convert ambient volumes before calling.
- `dilution_factor` (`float`) (default: `1.0`) — Final liquid volume divided by original volume.

**Returns**

- (`ImmersionActivity`) — Separate means and signed excess per standard liter.

**Raises**

- `ValueError` — For invalid counts, totals or nonpositive or nonfinite
volumes or dilution factor, or unrepresentable results.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/frozen_wells.py#L109-L186)
