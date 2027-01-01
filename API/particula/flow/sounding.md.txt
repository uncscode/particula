# particula.flow.sounding

*module*

Atmospheric soundings on a common physical height datum.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L1-L1)

## particula.flow.sounding.SOUNDING_COLUMNS

*attribute* · *module attribute*

```python
SOUNDING_COLUMNS = ('height_m', 'temperature_K', 'pressure_Pa', 'vapor_kg_per_kg_dry_air', 'east_m_s', 'north_m_s')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L8-L15)

## particula.flow.sounding.Sounding

*class* · *dataclass*

```python
class Sounding
```

Height above a common datum (m), T (K), p (Pa), vapor (kg/kg dry air)
and east/north wind components (m/s) at each level.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L18-L72)

### particula.flow.sounding.Sounding.east

*attribute* · *instance attribute*

```python
east: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L28-L28)

### particula.flow.sounding.Sounding.height

*attribute* · *instance attribute*

```python
height: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L24-L24)

### particula.flow.sounding.Sounding.north

*attribute* · *instance attribute*

```python
north: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L29-L29)

### particula.flow.sounding.Sounding.pressure

*attribute* · *instance attribute*

```python
pressure: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L26-L26)

### particula.flow.sounding.Sounding.temperature

*attribute* · *instance attribute*

```python
temperature: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L25-L25)

### particula.flow.sounding.Sounding.vapor

*attribute* · *instance attribute*

```python
vapor: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L27-L27)

### particula.flow.sounding.Sounding.__init__

*method*

```python
def __init__(height: np.ndarray, temperature: np.ndarray, pressure: np.ndarray, vapor: np.ndarray, east: np.ndarray, north: np.ndarray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L0-L0)

### particula.flow.sounding.Sounding.__post_init__

*method*

```python
def __post_init__()
```

Own a finite sorted column and reject invalid thermodynamics.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L31-L51)

### particula.flow.sounding.Sounding.from_csv

*method* · *classmethod*

```python
def from_csv(path)
```

Read a normalized radiosonde table with named SI columns.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L53-L59)

### particula.flow.sounding.Sounding.thermodynamics

*method*

```python
def thermodynamics(z)
```

Interpolate T, p and vapor at geometric heights in metres.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L61-L72)

## particula.flow.sounding.SoundingSequence

*class* · *dataclass*

```python
class SoundingSequence
```

Profiles on a common height datum, timed in seconds since time_origin.

Profiles may have different vertical sampling. All queries use the
intersection of their height ranges. The public profiles share a
height grid and retain original measurements for each unchanged wind
component when reused. Editing heights replaces both wind segments.
The caller supplies the common height datum and measurement or
synthetic origin in the provenance.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L95-L370)

### particula.flow.sounding.SoundingSequence.profiles

*attribute* · *instance attribute*

```python
profiles: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L108-L108)

### particula.flow.sounding.SoundingSequence.provenance

*attribute* · *instance attribute*

```python
provenance: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L110-L110)

### particula.flow.sounding.SoundingSequence.time_origin

*attribute* · *instance attribute*

```python
time_origin: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L109-L109)

### particula.flow.sounding.SoundingSequence.times

*attribute* · *instance attribute*

```python
times: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L107-L107)

### particula.flow.sounding.SoundingSequence.__init__

*method*

```python
def __init__(times: tuple, profiles: tuple, time_origin: str, provenance: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L0-L0)

### particula.flow.sounding.SoundingSequence.__post_init__

*method*

```python
def __post_init__()
```

Check that every profile shares a nonempty height/time domain.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L112-L173)

### particula.flow.sounding.SoundingSequence._at

*method*

```python
def _at(time, levels=None)
```

Require representable wind only at the requested sample heights.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L282-L293)

### particula.flow.sounding.SoundingSequence._blend_wind

*method* · *staticmethod*

```python
def _blend_wind(left, right, w)
```

Flag small means that a rounded time fraction could erase.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L303-L313)

### particula.flow.sounding.SoundingSequence._exact_weight

*method*

```python
def _exact_weight(i, times)
```

Return the fraction at a point or the exact midpoint of a frame.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L295-L301)

### particula.flow.sounding.SoundingSequence._interpolate

*method*

```python
def _interpolate(i, w, *, times, from_right=False, levels=None)
```

Blend aligned columns, retaining small wind residuals at times.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L315-L342)

### particula.flow.sounding.SoundingSequence._layer_profile

*method*

```python
def _layer_profile(profile, i, levels, times, underflow=None)
```

Resolve winds at the requested heights before spatial sampling.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L344-L370)

### particula.flow.sounding.SoundingSequence._mean_wind

*method*

```python
def _mean_wind(i, field, height, weight, underflow=None)
```

Round once, deferring underflow checks for intermediate knots.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L218-L228)

### particula.flow.sounding.SoundingSequence._thermodynamics

*method*

```python
def _thermodynamics(time, height)
```

Sample parcel thermodynamics independently of the wind field.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L263-L272)

### particula.flow.sounding.SoundingSequence._time_scale

*method*

```python
def _time_scale(i)
```

Halve times if the finite knots could overflow on subtraction.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L200-L205)

### particula.flow.sounding.SoundingSequence._vertical_wind

*method*

```python
def _vertical_wind(i, field, heights, profile=None, times=None, *, lost=None)
```

Resolve small vertical residuals from the original measurements.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L230-L261)

### particula.flow.sounding.SoundingSequence._wind_at

*method*

```python
def _wind_at(i, field, height)
```

Interpolate an original wind segment without rounding.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L207-L216)

### particula.flow.sounding.SoundingSequence.at

*method*

```python
def at(time)
```

Return the interpolated SI column at one time in seconds.

Preserve small residuals when opposing winds nearly cancel. Raise
ValueError if a nonzero residual rounds to zero in the profile.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L274-L280)

### particula.flow.sounding.SoundingSequence.bracket

*method*

```python
def bracket(time)
```

Return the lower interval index, including at the last record.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L191-L198)

### particula.flow.sounding.SoundingSequence.from_csv

*method* · *classmethod*

```python
def from_csv(path, *, time_origin, provenance)
```

Read profiles grouped by increasing time_s using named SI columns.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L175-L189)

## particula.flow.sounding._AlignedSounding

*class* · *dataclass*

```python
class _AlignedSounding(Sounding)
```

Bases: `particula.flow.sounding.Sounding`

Carry measured wind segments through edits to unrelated columns.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L75-L92)

### particula.flow.sounding._AlignedSounding.east

*attribute* · *instance attribute*

```python
east: np.ndarray
```

Inherited from: `particula.flow.sounding.Sounding`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L28-L28)

### particula.flow.sounding._AlignedSounding.height

*attribute* · *instance attribute*

```python
height: np.ndarray
```

Inherited from: `particula.flow.sounding.Sounding`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L24-L24)

### particula.flow.sounding._AlignedSounding.north

*attribute* · *instance attribute*

```python
north: np.ndarray
```

Inherited from: `particula.flow.sounding.Sounding`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L29-L29)

### particula.flow.sounding._AlignedSounding.pressure

*attribute* · *instance attribute*

```python
pressure: np.ndarray
```

Inherited from: `particula.flow.sounding.Sounding`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L26-L26)

### particula.flow.sounding._AlignedSounding.temperature

*attribute* · *instance attribute*

```python
temperature: np.ndarray
```

Inherited from: `particula.flow.sounding.Sounding`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L25-L25)

### particula.flow.sounding._AlignedSounding.vapor

*attribute* · *instance attribute*

```python
vapor: np.ndarray
```

Inherited from: `particula.flow.sounding.Sounding`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L27-L27)

### particula.flow.sounding._AlignedSounding.__init__

*method*

```python
def __init__(height: np.ndarray, temperature: np.ndarray, pressure: np.ndarray, vapor: np.ndarray, east: np.ndarray, north: np.ndarray, _segments: InitVar[dict | None] = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L0-L0)

### particula.flow.sounding._AlignedSounding.__post_init__

*method*

```python
def __post_init__(_segments)
```

Discard only segments affected by an edit after alignment.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L83-L92)

### particula.flow.sounding._AlignedSounding.from_csv

*method* · *classmethod*

```python
def from_csv(path)
```

Inherited from: `particula.flow.sounding.Sounding`

Read a normalized radiosonde table with named SI columns.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L53-L59)

### particula.flow.sounding._AlignedSounding.thermodynamics

*method*

```python
def thermodynamics(z)
```

Inherited from: `particula.flow.sounding.Sounding`

Interpolate T, p and vapor at geometric heights in metres.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L61-L72)
