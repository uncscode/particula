# particula.flow.sounding

*module*

Atmospheric soundings on a common physical height datum.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L1-L1)

## particula.flow.sounding.SOUNDING_COLUMNS

*attribute* · *module attribute*

```python
SOUNDING_COLUMNS = ('height_m', 'temperature_K', 'pressure_Pa', 'vapor_kg_per_kg_dry_air', 'east_m_s', 'north_m_s')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L7-L14)

## particula.flow.sounding.Sounding

*class* · *dataclass*

```python
class Sounding
```

Height above a common datum (m), T (K), p (Pa), vapor (kg/kg dry air)
and east/north wind components (m/s) at each level.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L17-L70)

### particula.flow.sounding.Sounding.east

*attribute* · *instance attribute*

```python
east: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L27-L27)

### particula.flow.sounding.Sounding.height

*attribute* · *instance attribute*

```python
height: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L23-L23)

### particula.flow.sounding.Sounding.north

*attribute* · *instance attribute*

```python
north: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L28-L28)

### particula.flow.sounding.Sounding.pressure

*attribute* · *instance attribute*

```python
pressure: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L25-L25)

### particula.flow.sounding.Sounding.temperature

*attribute* · *instance attribute*

```python
temperature: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L24-L24)

### particula.flow.sounding.Sounding.vapor

*attribute* · *instance attribute*

```python
vapor: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L26-L26)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L30-L49)

### particula.flow.sounding.Sounding.from_csv

*method* · *classmethod*

```python
def from_csv(path)
```

Read a normalized radiosonde table with named SI columns.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L51-L57)

### particula.flow.sounding.Sounding.thermodynamics

*method*

```python
def thermodynamics(z)
```

Interpolate T, p and vapor at geometric heights in metres.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L59-L70)

## particula.flow.sounding.SoundingSequence

*class* · *dataclass*

```python
class SoundingSequence
```

Profiles on a common height datum, timed in seconds since time_origin.

Profiles may have different vertical sampling. All queries use the
intersection of their height ranges. The caller supplies the common
height datum and measurement or synthetic origin in the provenance.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L73-L174)

### particula.flow.sounding.SoundingSequence.profiles

*attribute* · *instance attribute*

```python
profiles: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L83-L83)

### particula.flow.sounding.SoundingSequence.provenance

*attribute* · *instance attribute*

```python
provenance: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L85-L85)

### particula.flow.sounding.SoundingSequence.time_origin

*attribute* · *instance attribute*

```python
time_origin: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L84-L84)

### particula.flow.sounding.SoundingSequence.times

*attribute* · *instance attribute*

```python
times: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L82-L82)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L87-L132)

### particula.flow.sounding.SoundingSequence.at

*method*

```python
def at(time)
```

Return the interpolated SI column at one time in seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L159-L174)

### particula.flow.sounding.SoundingSequence.bracket

*method*

```python
def bracket(time)
```

Return the lower interval index, including at the last record.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L150-L157)

### particula.flow.sounding.SoundingSequence.from_csv

*method* · *classmethod*

```python
def from_csv(path, *, time_origin, provenance)
```

Read profiles grouped by increasing time_s using named SI columns.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/sounding.py#L134-L148)
