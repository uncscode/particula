# particula.dynamics._parcel_events

*module*

Activation histories at accepted warm parcel boundaries.

The equilibrium is Eq. 6 of Petters and Kreidenweis (2007),
doi:10.5194/acp-7-1961-2007, with the Kelvin length expressed as a radius.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L1-L1)

## particula.dynamics._parcel_events.ActivationEvent

*class* · *dataclass*

```python
class ActivationEvent
```

A sign change in one class, numbered from one across both directions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L17-L27)

### particula.dynamics._parcel_events.ActivationEvent.cell_id

*attribute* · *instance attribute*

```python
cell_id: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L21-L21)

### particula.dynamics._parcel_events.ActivationEvent.class_id

*attribute* · *instance attribute*

```python
class_id: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L22-L22)

### particula.dynamics._parcel_events.ActivationEvent.count

*attribute* · *instance attribute*

```python
count: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L26-L26)

### particula.dynamics._parcel_events.ActivationEvent.count_per_kg

*attribute* · *instance attribute*

```python
count_per_kg: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L27-L27)

### particula.dynamics._parcel_events.ActivationEvent.direction

*attribute* · *instance attribute*

```python
direction: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L23-L23)

### particula.dynamics._parcel_events.ActivationEvent.ordinal

*attribute* · *instance attribute*

```python
ordinal: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L24-L24)

### particula.dynamics._parcel_events.ActivationEvent.time_s

*attribute* · *instance attribute*

```python
time_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L25-L25)

### particula.dynamics._parcel_events.ActivationEvent.__init__

*method*

```python
def __init__(cell_id: int, class_id: int, direction: str, ordinal: int, time_s: float, count: int, count_per_kg: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L0-L0)

## particula.dynamics._parcel_events.ActivationSample

*class* · *dataclass*

```python
class ActivationSample
```

Class diagnostics and cumulative represented counts at one boundary.

Radii are in m. Critical supersaturation is the fractional excess over
saturation. All per-kg counts use dry air mass. A pending equality is
inactive. From above this includes a provisional downward count, subject
to confirmation by the next strict sample. A touch from above invalidates
the trace because replaying crossings alone cannot recover that count.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L30-L55)

### particula.dynamics._parcel_events.ActivationSample.active_count

*attribute* · *instance attribute*

```python
active_count: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L50-L50)

### particula.dynamics._parcel_events.ActivationSample.active_ids

*attribute* · *instance attribute*

```python
active_ids: tuple[int, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L48-L48)

### particula.dynamics._parcel_events.ActivationSample.active_per_kg

*attribute* · *instance attribute*

```python
active_per_kg: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L51-L51)

### particula.dynamics._parcel_events.ActivationSample.cell_id

*attribute* · *instance attribute*

```python
cell_id: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L41-L41)

### particula.dynamics._parcel_events.ActivationSample.class_id

*attribute* · *instance attribute*

```python
class_id: tuple[int, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L43-L43)

### particula.dynamics._parcel_events.ActivationSample.counts

*attribute* · *instance attribute*

```python
counts: tuple[int, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L44-L44)

### particula.dynamics._parcel_events.ActivationSample.critical_radius

*attribute* · *instance attribute*

```python
critical_radius: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L46-L46)

### particula.dynamics._parcel_events.ActivationSample.critical_supersaturation

*attribute* · *instance attribute*

```python
critical_supersaturation: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L47-L47)

### particula.dynamics._parcel_events.ActivationSample.down_count

*attribute* · *instance attribute*

```python
down_count: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L53-L53)

### particula.dynamics._parcel_events.ActivationSample.down_per_kg

*attribute* · *instance attribute*

```python
down_per_kg: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L55-L55)

### particula.dynamics._parcel_events.ActivationSample.pending_ids

*attribute* · *instance attribute*

```python
pending_ids: tuple[int, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L49-L49)

### particula.dynamics._parcel_events.ActivationSample.time_s

*attribute* · *instance attribute*

```python
time_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L42-L42)

### particula.dynamics._parcel_events.ActivationSample.up_count

*attribute* · *instance attribute*

```python
up_count: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L52-L52)

### particula.dynamics._parcel_events.ActivationSample.up_per_kg

*attribute* · *instance attribute*

```python
up_per_kg: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L54-L54)

### particula.dynamics._parcel_events.ActivationSample.wet_radius

*attribute* · *instance attribute*

```python
wet_radius: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L45-L45)

### particula.dynamics._parcel_events.ActivationSample.__init__

*method*

```python
def __init__(cell_id: int, time_s: float, class_id: tuple[int, ...], counts: tuple[int, ...], wet_radius: tuple[float, ...], critical_radius: tuple[float, ...], critical_supersaturation: tuple[float, ...], active_ids: tuple[int, ...], pending_ids: tuple[int, ...], active_count: int, active_per_kg: float, up_count: int, down_count: int, up_per_kg: float, down_per_kg: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L0-L0)

## particula.dynamics._parcel_events.EventState

*class* · *dataclass*

```python
class EventState
```

Detached continuation in ascending occupied class ID order.

Resume with exactly the same clock, represented counts, dry air mass
(kg), radii (m), κ and temperature (K). A pending equality occurred at
time_s. A zero history distance means the trace began at equality.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L74-L92)

### particula.dynamics._parcel_events.EventState.cell_id

*attribute* · *instance attribute*

```python
cell_id: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L83-L83)

### particula.dynamics._parcel_events.EventState.class_id

*attribute* · *instance attribute*

```python
class_id: tuple[int, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L85-L85)

### particula.dynamics._parcel_events.EventState.counts

*attribute* · *instance attribute*

```python
counts: tuple[int, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L86-L86)

### particula.dynamics._parcel_events.EventState.dry

*attribute* · *instance attribute*

```python
dry: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L88-L88)

### particula.dynamics._parcel_events.EventState.dry_mass

*attribute* · *instance attribute*

```python
dry_mass: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L87-L87)

### particula.dynamics._parcel_events.EventState.history

*attribute* · *instance attribute*

```python
history: tuple[_History, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L92-L92)

### particula.dynamics._parcel_events.EventState.kappa

*attribute* · *instance attribute*

```python
kappa: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L89-L89)

### particula.dynamics._parcel_events.EventState.temperature

*attribute* · *instance attribute*

```python
temperature: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L90-L90)

### particula.dynamics._parcel_events.EventState.time_s

*attribute* · *instance attribute*

```python
time_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L84-L84)

### particula.dynamics._parcel_events.EventState.wet

*attribute* · *instance attribute*

```python
wet: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L91-L91)

### particula.dynamics._parcel_events.EventState.__init__

*method*

```python
def __init__(cell_id: int, time_s: float, class_id: tuple[int, ...], counts: tuple[int, ...], dry_mass: float, dry: tuple[float, ...], kappa: float, temperature: float, wet: tuple[float, ...], history: tuple[_History, ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L0-L0)

## particula.dynamics._parcel_events._History

*class* · *dataclass*

```python
class _History
```

Last strict radius difference (m), clock and confirmed transitions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L58-L71)

### particula.dynamics._parcel_events._History.distance

*attribute* · *instance attribute*

```python
distance: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L62-L62)

### particula.dynamics._parcel_events._History.down

*attribute* · *class attribute* · *instance attribute*

```python
down: int = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L66-L66)

### particula.dynamics._parcel_events._History.pending

*attribute* · *class attribute* · *instance attribute*

```python
pending: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L64-L64)

### particula.dynamics._parcel_events._History.time_s

*attribute* · *instance attribute*

```python
time_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L63-L63)

### particula.dynamics._parcel_events._History.up

*attribute* · *class attribute* · *instance attribute*

```python
up: int = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L65-L65)

### particula.dynamics._parcel_events._History.ordinal

*property*

```python
ordinal: int
```

Return the last confirmed ordinal, zero before the first event.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L69-L71)

### particula.dynamics._parcel_events._History.__init__

*method*

```python
def __init__(distance: float, time_s: float, pending: bool = False, up: int = 0, down: int = 0) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L0-L0)

## particula.dynamics._parcel_events._advance

*function*

```python
def _advance(old: _History, start: float, end: float, distance: float) -> tuple[_History, float | None]
```

Resolve adjacent signs, returning the crossing clock if confirmed.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L154-L180)

## particula.dynamics._parcel_events._check_previous

*function*

```python
def _check_previous(old: EventState, row: EventState) -> None
```

Check the cell binding and exact initial state at a resumed clock.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L219-L238)

## particula.dynamics._parcel_events._maximum

*function*

```python
def _maximum(dry: float, temperature: float, kappa: float) -> tuple[float, float]
```

Find the global maximum of the full equilibrium in log water volume.

Write y = (r/d)³ − 1 and a = Kelvin radius / d. The slope of log E
changes from positive to negative when H = 3κ(1+y)^(4/3)/(y(y+κ))
crosses a from above. H' has the sign of −2y² + (κ−6)y − 3κ.
At high κ both decreasing branches can contain a maximum.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L100-L151)

## particula.dynamics._parcel_events._softplus

*function*

```python
def _softplus(value: float) -> float
```

Evaluate log(1 + exp(value)) without overflow.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L95-L97)

## particula.dynamics._parcel_events._specific

*function*

```python
def _specific(count: int, mass: float) -> float
```

Return a finite represented number per kg dry air.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L270-L278)

## particula.dynamics._parcel_events._transition

*function*

```python
def _transition(previous: EventState | None, i: int, time_s: float, distance: float) -> tuple[_History, float | None]
```

Initialize, resume exactly at a boundary, or advance a class.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L241-L267)

## particula.dynamics._parcel_events._validate

*function*

```python
def _validate(time_s, cell_id, class_id, counts, dry_mass, dry, wet, temperature, kappa) -> None
```

Require a well-formed occupied row, including the empty case.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L183-L216)

## particula.dynamics._parcel_events.observe

*function*

```python
def observe(previous: EventState | None, time_s: float, cell_id: int, class_id: NDArray[np.int64], counts: NDArray[np.float64], dry_mass: float, dry: NDArray[np.float64], wet: NDArray[np.float64], temperature: float, kappa: float) -> tuple[EventState, ActivationSample, tuple[ActivationEvent, ...]]
```

Sample one accepted cell boundary without modifying caller state.

Supply ascending occupied class IDs, represented integer counts and
radii in m as equal-length 1D arrays. The dry air mass (kg) and κ
remain fixed. Temperature (K) sets the local equilibrium maximum.
Repeating the exact last sample on continuation emits no events.

**Returns**

- (`EventState`) — Detached continuation, sampled diagnostics and newly confirmed
- (`ActivationSample`) — crossings in chronological order, including any resolved equality.

**Raises**

- `ValueError` — Invalid data, ambiguous transition or unresolved order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_events.py#L281-L388)
