# particula.dynamics.chemistry.catalog.gas_forcing

*module*

Validated, right-continuous gas targets for the CPU catalog box.

All series share elapsed seconds and the box's absolute concentration units.
Intervals are closed on the left. The incoming RK23 trial uses the left
limit at the far end, including for the fourth (error-estimating) stage.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L1-L1)

## particula.dynamics.chemistry.catalog.gas_forcing._Forcing

*class* · *dataclass*

```python
class _Forcing
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L196-L224)

### particula.dynamics.chemistry.catalog.gas_forcing._Forcing.record

*attribute* · *instance attribute*

```python
record: dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L198-L198)

### particula.dynamics.chemistry.catalog.gas_forcing._Forcing.targets

*attribute* · *instance attribute*

```python
targets: dict[str, _Target]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L199-L199)

### particula.dynamics.chemistry.catalog.gas_forcing._Forcing.__init__

*method*

```python
def __init__(record: dict, targets: dict[str, _Target]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L0-L0)

### particula.dynamics.chemistry.catalog.gas_forcing._Forcing.at

*method*

```python
def at(time)
```

Yield right-continuous amounts and signed baseline shifts.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L201-L208)

### particula.dynamics.chemistry.catalog.gas_forcing._Forcing.segments

*method*

```python
def segments(start, stop)
```

Split at every knot and express stage offsets in local seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L210-L224)

## particula.dynamics.chemistry.catalog.gas_forcing._Target

*class* · *dataclass*

```python
class _Target
```

One series, indexed in bound gas order, in its original units.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L97-L173)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.index

*attribute* · *instance attribute*

```python
index: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L101-L101)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.linear

*attribute* · *instance attribute*

```python
linear: bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L104-L104)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.mass

*attribute* · *instance attribute*

```python
mass: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L105-L105)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.scale

*attribute* · *instance attribute*

```python
scale: float | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L106-L106)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.times

*attribute* · *instance attribute*

```python
times: list[float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L102-L102)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.values

*attribute* · *instance attribute*

```python
values: list[float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L103-L103)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.__init__

*method*

```python
def __init__(index: int, times: list[float], values: list[float], linear: bool, mass: float, scale: float | None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L0-L0)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.change

*method*

```python
def change(delta)
```

Defer rounding subnormal shifts until each ledger scale is known.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L115-L125)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.exposure

*method*

```python
def exposure(stop)
```

Integrate the target alone in mol s/m³ through the report time.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L153-L173)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.native

*method*

```python
def native(value)
```

Match the box conversion, retaining supplied kg/m³ exactly.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L108-L113)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.sample

*method*

```python
def sample(value)
```

Require a resolved conversion at knots and requested stops.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L127-L135)

### particula.dynamics.chemistry.catalog.gas_forcing._Target.value

*method*

```python
def value(i, time)
```

Evaluate inside interval i, using its incoming limit at the end.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L137-L151)

## particula.dynamics.chemistry.catalog.gas_forcing._interpolate

*function*

```python
def _interpolate(a, b, time, start, end)
```

Measure from the lower concentration's original endpoint.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L176-L193)

## particula.dynamics.chemistry.catalog.gas_forcing._read_forcing

*function*

```python
def _read_forcing(data, box, names, volume)
```

Validate the entire schedule, including any future continuation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L235-L304)

## particula.dynamics.chemistry.catalog.gas_forcing._series

*function*

```python
def _series(row, times, longest, column)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L66-L94)

## particula.dynamics.chemistry.catalog.gas_forcing._stage_targets

*function*

```python
def _stage_targets(endpoints, span)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L227-L232)

## particula.dynamics.chemistry.catalog.gas_forcing._time_axis

*function*

```python
def _time_axis(data, duration)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L41-L63)

## particula.dynamics.chemistry.catalog.gas_forcing._vector

*function*

```python
def _vector(values, field)
```

Detach real vectors only after checking masks and individual types.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/gas_forcing.py#L30-L38)
