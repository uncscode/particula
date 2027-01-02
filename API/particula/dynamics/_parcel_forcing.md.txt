# particula.dynamics._parcel_forcing

*module*

Read-only CPU inputs for a fixed-density, forced warm parcel interval.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L1-L1)

## particula.dynamics._parcel_forcing.IntervalControls

*class* · *dataclass*

```python
class IntervalControls
```

Step limits, required stage checks and output clocks.

All clocks and step sizes are in seconds. Supply audit records in
manifest order as (stage ID, time, segment), and output times in
strictly increasing order. RK23 absolute tolerances are in kg per
particle, kg/kg dry and K, respectively. Relative tolerance is unitless.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L86-L109)

### particula.dynamics._parcel_forcing.IntervalControls.atol_q

*attribute* · *class attribute* · *instance attribute*

```python
atol_q: float = 1e-13
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L107-L107)

### particula.dynamics._parcel_forcing.IntervalControls.atol_temperature

*attribute* · *class attribute* · *instance attribute*

```python
atol_temperature: float = 1e-09
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L108-L108)

### particula.dynamics._parcel_forcing.IntervalControls.atol_water

*attribute* · *class attribute* · *instance attribute*

```python
atol_water: float = 1e-25
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L106-L106)

### particula.dynamics._parcel_forcing.IntervalControls.end_s

*attribute* · *instance attribute*

```python
end_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L96-L96)

### particula.dynamics._parcel_forcing.IntervalControls.max_records

*attribute* · *class attribute* · *instance attribute*

```python
max_records: int = 100000
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L104-L104)

### particula.dynamics._parcel_forcing.IntervalControls.max_step_s

*attribute* · *instance attribute*

```python
max_step_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L97-L97)

### particula.dynamics._parcel_forcing.IntervalControls.max_trials

*attribute* · *class attribute* · *instance attribute*

```python
max_trials: int = 100000
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L103-L103)

### particula.dynamics._parcel_forcing.IntervalControls.method

*attribute* · *class attribute* · *instance attribute*

```python
method: str = 'fixed_relaxed'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L98-L98)

### particula.dynamics._parcel_forcing.IntervalControls.min_step_s

*attribute* · *class attribute* · *instance attribute*

```python
min_step_s: float = 1e-12
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L102-L102)

### particula.dynamics._parcel_forcing.IntervalControls.output_s

*attribute* · *class attribute* · *instance attribute*

```python
output_s: tuple[float, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L101-L101)

### particula.dynamics._parcel_forcing.IntervalControls.phase_exchange

*attribute* · *class attribute* · *instance attribute*

```python
phase_exchange: bool = True
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L99-L99)

### particula.dynamics._parcel_forcing.IntervalControls.policy_version

*attribute* · *class attribute* · *instance attribute*

```python
policy_version: int = 1
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L109-L109)

### particula.dynamics._parcel_forcing.IntervalControls.rtol

*attribute* · *class attribute* · *instance attribute*

```python
rtol: float = 1e-05
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L105-L105)

### particula.dynamics._parcel_forcing.IntervalControls.stage_manifest

*attribute* · *class attribute* · *instance attribute*

```python
stage_manifest: tuple[tuple[int, float, int], ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L100-L100)

### particula.dynamics._parcel_forcing.IntervalControls.__init__

*method*

```python
def __init__(end_s: float, max_step_s: float, method: str = 'fixed_relaxed', phase_exchange: bool = True, stage_manifest: tuple[tuple[int, float, int], ...] = (), output_s: tuple[float, ...] = (), min_step_s: float = 1e-12, max_trials: int = 100000, max_records: int = 100000, rtol: float = 1e-05, atol_water: float = 1e-25, atol_q: float = 1e-13, atol_temperature: float = 1e-09, policy_version: int = 1) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L0-L0)

## particula.dynamics._parcel_forcing.IntervalForcing

*class* · *dataclass*

```python
class IntervalForcing
```

Source-free air history on the original piecewise linear segments.

Volume (m³) and dry air mass (kg) are per cell. On the strictly
increasing time axis (s), each (knot, cell) supplies temperature (K),
vapor mixing ratio q (kg/kg dry), constant dry density (kg/m³), and
an equation-of-state pressure check (Pa). All physical arrays are
binary64. Only temperature and q are interpolated.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L63-L83)

### particula.dynamics._parcel_forcing.IntervalForcing.cell_id

*attribute* · *instance attribute*

```python
cell_id: NDArray[np.int64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L75-L75)

### particula.dynamics._parcel_forcing.IntervalForcing.density

*attribute* · *instance attribute*

```python
density: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L81-L81)

### particula.dynamics._parcel_forcing.IntervalForcing.dry_mass

*attribute* · *instance attribute*

```python
dry_mass: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L77-L77)

### particula.dynamics._parcel_forcing.IntervalForcing.epoch

*attribute* · *instance attribute*

```python
epoch: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L74-L74)

### particula.dynamics._parcel_forcing.IntervalForcing.pressure

*attribute* · *instance attribute*

```python
pressure: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L82-L82)

### particula.dynamics._parcel_forcing.IntervalForcing.q

*attribute* · *instance attribute*

```python
q: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L80-L80)

### particula.dynamics._parcel_forcing.IntervalForcing.stages

*attribute* · *class attribute* · *instance attribute*

```python
stages: tuple[StageCheck, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L83-L83)

### particula.dynamics._parcel_forcing.IntervalForcing.temperature

*attribute* · *instance attribute*

```python
temperature: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L79-L79)

### particula.dynamics._parcel_forcing.IntervalForcing.time_s

*attribute* · *instance attribute*

```python
time_s: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L78-L78)

### particula.dynamics._parcel_forcing.IntervalForcing.volume

*attribute* · *instance attribute*

```python
volume: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L76-L76)

### particula.dynamics._parcel_forcing.IntervalForcing.__init__

*method*

```python
def __init__(epoch: int, cell_id: NDArray[np.int64], volume: FloatArray, dry_mass: FloatArray, time_s: FloatArray, temperature: FloatArray, q: FloatArray, density: FloatArray, pressure: FloatArray, stages: tuple[StageCheck, ...] = ()) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L0-L0)

## particula.dynamics._parcel_forcing.ParcelBatch

*class* · *dataclass*

```python
class ParcelBatch
```

Borrowed native state at an accepted boundary in seconds.

Cell IDs index boxes. The Boolean occupied mask and integer class IDs
follow the native (box, slot) axes. IDs need only be unique within each
cell's occupied slots. Padding has no class identity. For continuous
event tracking, carry one history per cell with the accepted particles
after the first interval. Independent host calls require event_state=None.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L25-L42)

### particula.dynamics._parcel_forcing.ParcelBatch.cell_id

*attribute* · *instance attribute*

```python
cell_id: NDArray[np.int64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L39-L39)

### particula.dynamics._parcel_forcing.ParcelBatch.class_id

*attribute* · *instance attribute*

```python
class_id: NDArray[np.int64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L41-L41)

### particula.dynamics._parcel_forcing.ParcelBatch.epoch

*attribute* · *instance attribute*

```python
epoch: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L37-L37)

### particula.dynamics._parcel_forcing.ParcelBatch.event_state

*attribute* · *class attribute* · *instance attribute*

```python
event_state: tuple[EventState, ...] | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L42-L42)

### particula.dynamics._parcel_forcing.ParcelBatch.occupied

*attribute* · *instance attribute*

```python
occupied: NDArray[np.bool_]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L40-L40)

### particula.dynamics._parcel_forcing.ParcelBatch.state

*attribute* · *instance attribute*

```python
state: Aerosol
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L36-L36)

### particula.dynamics._parcel_forcing.ParcelBatch.time_s

*attribute* · *instance attribute*

```python
time_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L38-L38)

### particula.dynamics._parcel_forcing.ParcelBatch.__init__

*method*

```python
def __init__(state: Aerosol, epoch: int, time_s: float, cell_id: NDArray[np.int64], occupied: NDArray[np.bool_], class_id: NDArray[np.int64], event_state: tuple[EventState, ...] | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L0-L0)

## particula.dynamics._parcel_forcing.StageCheck

*class* · *dataclass*

```python
class StageCheck
```

Audit sample on one zero-based original segment, including its ends.

Vectors follow forcing cell order and use the same SI units. Distinct
stage IDs may share a time and must then agree on T and q exactly.
Stages never subdivide a segment.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L45-L60)

### particula.dynamics._parcel_forcing.StageCheck.density

*attribute* · *instance attribute*

```python
density: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L59-L59)

### particula.dynamics._parcel_forcing.StageCheck.pressure

*attribute* · *instance attribute*

```python
pressure: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L60-L60)

### particula.dynamics._parcel_forcing.StageCheck.q

*attribute* · *instance attribute*

```python
q: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L58-L58)

### particula.dynamics._parcel_forcing.StageCheck.segment

*attribute* · *instance attribute*

```python
segment: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L56-L56)

### particula.dynamics._parcel_forcing.StageCheck.stage_id

*attribute* · *instance attribute*

```python
stage_id: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L54-L54)

### particula.dynamics._parcel_forcing.StageCheck.temperature

*attribute* · *instance attribute*

```python
temperature: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L57-L57)

### particula.dynamics._parcel_forcing.StageCheck.time_s

*attribute* · *instance attribute*

```python
time_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L55-L55)

### particula.dynamics._parcel_forcing.StageCheck.__init__

*method*

```python
def __init__(stage_id: int, time_s: float, segment: int, temperature: FloatArray, q: FloatArray, density: FloatArray, pressure: FloatArray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L0-L0)

## particula.dynamics._parcel_forcing._array

*function*

```python
def _array(values: np.ndarray, shape: tuple[int, ...], dtype: type = np.float64) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L195-L207)

## particula.dynamics._parcel_forcing._check_clocks

*function*

```python
def _check_clocks(controls: IntervalControls, start: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L175-L192)

## particula.dynamics._parcel_forcing._check_controls

*function*

```python
def _check_controls(controls: IntervalControls) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L147-L172)

## particula.dynamics._parcel_forcing._check_fields

*function*

```python
def _check_fields(data: IntervalForcing | StageCheck, shape: tuple[int, ...], density: FloatArray, process: _WaterParcel) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L248-L268)

## particula.dynamics._parcel_forcing._check_history

*function*

```python
def _check_history(batch: ParcelBatch, forcing: IntervalForcing, process: _WaterParcel, controls: IntervalControls) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L271-L303)

## particula.dynamics._parcel_forcing._check_ids

*function*

```python
def _check_ids(batch: ParcelBatch, forcing: IntervalForcing) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L210-L239)

## particula.dynamics._parcel_forcing._check_stages

*function*

```python
def _check_stages(forcing: IntervalForcing, process: _WaterParcel, controls: IntervalControls) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L318-L346)

## particula.dynamics._parcel_forcing._finite

*function*

```python
def _finite(value: float) -> bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L139-L144)

## particula.dynamics._parcel_forcing._match

*function*

```python
def _match(actual: FloatArray, expected: FloatArray, name: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L242-L245)

## particula.dynamics._parcel_forcing._stage_key

*function*

```python
def _stage_key(key: tuple[int, float, int]) -> tuple[int, float, int]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L306-L315)

## particula.dynamics._parcel_forcing.background

*function*

```python
def background(forcing: IntervalForcing, segment: int, time_s: float) -> tuple[FloatArray, FloatArray]
```

Return blank T (K) and q (kg/kg dry) for each box on one segment.

The result may borrow an original knot. Never modify the returned arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L112-L136)

## particula.dynamics._parcel_forcing.validate

*function*

```python
def validate(batch: ParcelBatch, forcing: IntervalForcing, process: _WaterParcel, controls: IntervalControls, *, host: bool = False) -> None
```

Reject invalid or stale inputs with ValueError before any trial.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L349-L380)
