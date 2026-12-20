# particula.dynamics.chemistry.catalog.gas_forcing

*module*

Validated, right-continuous gas targets for native CPU chemistry.

All series share elapsed seconds and the box's absolute concentration units.
Intervals are closed on the left. The incoming RK23 trial uses the left
limit at the far end, including for the fourth (error-estimating) stage.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L1-L1)

## particula.dynamics.chemistry.catalog.gas_forcing._Forcing

*class* · *dataclass*

```python
class _Forcing
```

Immutable input shared by staged CPU cycles and process copies.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L230-L279)

### particula.dynamics.chemistry.catalog.gas_forcing._Forcing.record

*attribute* · *instance attribute*

```python
record: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L234-L234)

### particula.dynamics.chemistry.catalog.gas_forcing._Forcing.targets

*attribute* · *instance attribute*

```python
targets: Mapping[str, _Target]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L236-L236)

### particula.dynamics.chemistry.catalog.gas_forcing._Forcing.times

*attribute* · *instance attribute*

```python
times: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L235-L235)

### particula.dynamics.chemistry.catalog.gas_forcing._Forcing.__deepcopy__

*method*

```python
def __deepcopy__(memo)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L238-L239)

### particula.dynamics.chemistry.catalog.gas_forcing._Forcing.__init__

*method*

```python
def __init__(record: str, times: tuple[float, ...], targets: Mapping[str, _Target]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L0-L0)

### particula.dynamics.chemistry.catalog.gas_forcing._Forcing.at

*method*

```python
def at(time, origin)
```

Yield right-continuous amounts and signed baseline shifts.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L241-L249)

### particula.dynamics.chemistry.catalog.gas_forcing._Forcing.segments

*method*

```python
def segments(start, stop)
```

Split at every knot and express stage offsets in local seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L264-L279)

### particula.dynamics.chemistry.catalog.gas_forcing._Forcing.validate_volume

*method*

```python
def validate_volume(volume)
```

Check every future sample at the actual represented air volume.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L251-L262)

## particula.dynamics.chemistry.catalog.gas_forcing._Target

*class* · *dataclass*

```python
class _Target
```

One series, indexed in bound gas order, in its original units.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L105-L199)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.index

*attribute* · *instance attribute*

```python
index: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L109-L109)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.linear

*attribute* · *instance attribute*

```python
linear: bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L112-L112)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.mass

*attribute* · *instance attribute*

```python
mass: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L113-L113)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.prefix

*attribute* · *class attribute* · *instance attribute*

```python
prefix: tuple[Fraction, ...] = field(init=False, repr=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L116-L116)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.scale

*attribute* · *instance attribute*

```python
scale: float | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L114-L114)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.times

*attribute* · *instance attribute*

```python
times: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L110-L110)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.values

*attribute* · *instance attribute*

```python
values: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L111-L111)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.__init__

*method*

```python
def __init__(index: int, times: tuple[float, ...], values: tuple[float, ...], linear: bool, mass: float, scale: float | None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L0-L0)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.__post_init__

*method*

```python
def __post_init__()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L118-L126)

### particula.dynamics.chemistry.catalog.gas_forcing._Target._area

*method*

```python
def _area(i, start, end)
```

Preserve the original trapezoid, including extreme partial areas.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L175-L184)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.change

*method*

```python
def change(delta)
```

Defer rounding subnormal shifts until each ledger scale is known.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L135-L145)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.exposure

*method*

```python
def exposure(origin, stop)
```

Sum full intervals and up to two partial intervals in mol s/m³.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L186-L199)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.native

*method*

```python
def native(value)
```

Match the box conversion, retaining supplied kg/m³ exactly.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L128-L133)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.sample

*method*

```python
def sample(value)
```

Require a resolved conversion at knots and requested stops.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L147-L157)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.value

*method*

```python
def value(i, time)
```

Evaluate inside interval i, using its incoming limit at the end.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L159-L173)

## particula.dynamics.chemistry.catalog.gas_forcing._interpolate

*function*

```python
def _interpolate(a, b, time, start, end)
```

Measure from the lower concentration's original endpoint.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L202-L227)

## particula.dynamics.chemistry.catalog.gas_forcing._read_forcing

*function*

```python
def _read_forcing(data, bound, names)
```

Validate the entire schedule, including any future continuation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L290-L355)

## particula.dynamics.chemistry.catalog.gas_forcing._series

*function*

```python
def _series(row, times, longest, name, column)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L73-L102)

## particula.dynamics.chemistry.catalog.gas_forcing._stage_targets

*function*

```python
def _stage_targets(endpoints, span)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L282-L287)

## particula.dynamics.chemistry.catalog.gas_forcing._time_axis

*function*

```python
def _time_axis(data, duration)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L53-L70)

## particula.dynamics.chemistry.catalog.gas_forcing._valid_origin

*function*

```python
def _valid_origin(origin)
```

Check optional provenance without shifting the simulation clock.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L44-L50)

## particula.dynamics.chemistry.catalog.gas_forcing._vector

*function*

```python
def _vector(values, field)
```

Detach real vectors only after checking masks and individual types.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L33-L41)
