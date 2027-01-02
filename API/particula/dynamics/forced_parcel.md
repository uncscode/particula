# particula.dynamics.forced_parcel

*module*

Advance warm droplets in a prescribed fixed-density air history.

Use this concrete module when the carrier owns expansion and transport.
Particula integrates water growth and latent feedback, returning a trial
that the caller can discard. See dynamics.parcel for the κ-Köhler law.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L1-L1)

## particula.dynamics.forced_parcel.HostIntervalTrial

*class* · *dataclass*

```python
class HostIntervalTrial
```

Detached proposal for one independent CPU microphysics interval.

Times are in seconds. Particles retain their native representation and
slot order. Both transfers are whole-interval totals in cell_id order.
Positive vapor_kg adds vapor to the air. Positive heat_net_J warms it.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L114-L128)

### particula.dynamics.forced_parcel.HostIntervalTrial.cell_id

*attribute* · *instance attribute*

```python
cell_id: NDArray[np.int64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L125-L125)

### particula.dynamics.forced_parcel.HostIntervalTrial.end_s

*attribute* · *instance attribute*

```python
end_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L124-L124)

### particula.dynamics.forced_parcel.HostIntervalTrial.heat_net_J

*attribute* · *instance attribute*

```python
heat_net_J: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L128-L128)

### particula.dynamics.forced_parcel.HostIntervalTrial.particles

*attribute* · *instance attribute*

```python
particles: ParticleData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L126-L126)

### particula.dynamics.forced_parcel.HostIntervalTrial.start_s

*attribute* · *instance attribute*

```python
start_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L123-L123)

### particula.dynamics.forced_parcel.HostIntervalTrial.vapor_kg

*attribute* · *instance attribute*

```python
vapor_kg: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L127-L127)

### particula.dynamics.forced_parcel.HostIntervalTrial.__init__

*method*

```python
def __init__(start_s: float, end_s: float, cell_id: NDArray[np.int64], particles: ParticleData, vapor_kg: FloatArray, heat_net_J: FloatArray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L0-L0)

## particula.dynamics.forced_parcel.IntervalControls

*class* · *dataclass*

```python
class IntervalControls
```

Re-exported from: `particula.dynamics._parcel_forcing`

Step limits, required stage checks and output clocks.

All clocks and step sizes are in seconds. Supply audit records in
manifest order as (stage ID, time, segment), and output times in
strictly increasing order. RK23 absolute tolerances are in kg per
particle, kg/kg dry and K, respectively. Relative tolerance is unitless.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L86-L109)

### particula.dynamics.forced_parcel.IntervalControls.atol_q

*attribute* · *class attribute* · *instance attribute*

```python
atol_q: float = 1e-13
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L107-L107)

### particula.dynamics.forced_parcel.IntervalControls.atol_temperature

*attribute* · *class attribute* · *instance attribute*

```python
atol_temperature: float = 1e-09
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L108-L108)

### particula.dynamics.forced_parcel.IntervalControls.atol_water

*attribute* · *class attribute* · *instance attribute*

```python
atol_water: float = 1e-25
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L106-L106)

### particula.dynamics.forced_parcel.IntervalControls.end_s

*attribute* · *instance attribute*

```python
end_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L96-L96)

### particula.dynamics.forced_parcel.IntervalControls.max_records

*attribute* · *class attribute* · *instance attribute*

```python
max_records: int = 100000
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L104-L104)

### particula.dynamics.forced_parcel.IntervalControls.max_step_s

*attribute* · *instance attribute*

```python
max_step_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L97-L97)

### particula.dynamics.forced_parcel.IntervalControls.max_trials

*attribute* · *class attribute* · *instance attribute*

```python
max_trials: int = 100000
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L103-L103)

### particula.dynamics.forced_parcel.IntervalControls.method

*attribute* · *class attribute* · *instance attribute*

```python
method: str = 'fixed_relaxed'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L98-L98)

### particula.dynamics.forced_parcel.IntervalControls.min_step_s

*attribute* · *class attribute* · *instance attribute*

```python
min_step_s: float = 1e-12
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L102-L102)

### particula.dynamics.forced_parcel.IntervalControls.output_s

*attribute* · *class attribute* · *instance attribute*

```python
output_s: tuple[float, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L101-L101)

### particula.dynamics.forced_parcel.IntervalControls.phase_exchange

*attribute* · *class attribute* · *instance attribute*

```python
phase_exchange: bool = True
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L99-L99)

### particula.dynamics.forced_parcel.IntervalControls.policy_version

*attribute* · *class attribute* · *instance attribute*

```python
policy_version: int = 1
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L109-L109)

### particula.dynamics.forced_parcel.IntervalControls.rtol

*attribute* · *class attribute* · *instance attribute*

```python
rtol: float = 1e-05
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L105-L105)

### particula.dynamics.forced_parcel.IntervalControls.stage_manifest

*attribute* · *class attribute* · *instance attribute*

```python
stage_manifest: tuple[tuple[int, float, int], ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L100-L100)

### particula.dynamics.forced_parcel.IntervalControls.__init__

*method*

```python
def __init__(end_s: float, max_step_s: float, method: str = 'fixed_relaxed', phase_exchange: bool = True, stage_manifest: tuple[tuple[int, float, int], ...] = (), output_s: tuple[float, ...] = (), min_step_s: float = 1e-12, max_trials: int = 100000, max_records: int = 100000, rtol: float = 1e-05, atol_water: float = 1e-25, atol_q: float = 1e-13, atol_temperature: float = 1e-09, policy_version: int = 1) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L0-L0)

## particula.dynamics.forced_parcel.IntervalFailure

*class*

```python
class IntervalFailure(RuntimeError)
```

Bases: `RuntimeError`

Failure of the whole interval, including any earlier successful steps.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L81-L92)

### particula.dynamics.forced_parcel.IntervalFailure.attempts

*attribute* · *instance attribute*

```python
attempts = tuple(attempts)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L88-L88)

### particula.dynamics.forced_parcel.IntervalFailure.epoch

*attribute* · *instance attribute*

```python
epoch = epoch
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L87-L87)

### particula.dynamics.forced_parcel.IntervalFailure.__init__

*method*

```python
def __init__(reason, epoch, attempts)
```

Keep the borrowed epoch and attempted steps for diagnosis.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L84-L88)

### particula.dynamics.forced_parcel.IntervalFailure.__reduce__

*method*

```python
def __reduce__()
```

Reconstruct the complete diagnostic across process boundaries.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L90-L92)

## particula.dynamics.forced_parcel.IntervalForcing

*class* · *dataclass*

```python
class IntervalForcing
```

Re-exported from: `particula.dynamics._parcel_forcing`

Source-free air history on the original piecewise linear segments.

Volume (m³) and dry air mass (kg) are per cell. On the strictly
increasing time axis (s), each (knot, cell) supplies temperature (K),
vapor mixing ratio q (kg/kg dry), constant dry density (kg/m³), and
an equation-of-state pressure check (Pa). All physical arrays are
binary64. Only temperature and q are interpolated.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L63-L83)

### particula.dynamics.forced_parcel.IntervalForcing.cell_id

*attribute* · *instance attribute*

```python
cell_id: NDArray[np.int64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L75-L75)

### particula.dynamics.forced_parcel.IntervalForcing.density

*attribute* · *instance attribute*

```python
density: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L81-L81)

### particula.dynamics.forced_parcel.IntervalForcing.dry_mass

*attribute* · *instance attribute*

```python
dry_mass: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L77-L77)

### particula.dynamics.forced_parcel.IntervalForcing.epoch

*attribute* · *instance attribute*

```python
epoch: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L74-L74)

### particula.dynamics.forced_parcel.IntervalForcing.pressure

*attribute* · *instance attribute*

```python
pressure: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L82-L82)

### particula.dynamics.forced_parcel.IntervalForcing.q

*attribute* · *instance attribute*

```python
q: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L80-L80)

### particula.dynamics.forced_parcel.IntervalForcing.stages

*attribute* · *class attribute* · *instance attribute*

```python
stages: tuple[StageCheck, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L83-L83)

### particula.dynamics.forced_parcel.IntervalForcing.temperature

*attribute* · *instance attribute*

```python
temperature: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L79-L79)

### particula.dynamics.forced_parcel.IntervalForcing.time_s

*attribute* · *instance attribute*

```python
time_s: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L78-L78)

### particula.dynamics.forced_parcel.IntervalForcing.volume

*attribute* · *instance attribute*

```python
volume: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L76-L76)

### particula.dynamics.forced_parcel.IntervalForcing.__init__

*method*

```python
def __init__(epoch: int, cell_id: NDArray[np.int64], volume: FloatArray, dry_mass: FloatArray, time_s: FloatArray, temperature: FloatArray, q: FloatArray, density: FloatArray, pressure: FloatArray, stages: tuple[StageCheck, ...] = ()) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L0-L0)

## particula.dynamics.forced_parcel.IntervalTrial

*class* · *dataclass*

```python
class IntervalTrial
```

Detached CPU proposal. Only success returns this record.

Cell vectors follow cell_id. Class vectors are packed by box then
increasing class_id, with class_box and slot indexing native storage.
Vapor is positive for release, heat positive for condensation.
Gross cooling is signed negative. Net transfers follow the change
in particle water, so rounded gross heats can sum to a slightly
different value than heat_net_J. samples contains the initial state
and every accepted endpoint. Its air fields are diagnostic only.
Each activation row contains one record per cell in input order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L131-L173)

### particula.dynamics.forced_parcel.IntervalTrial.activation

*attribute* · *instance attribute*

```python
activation: tuple[tuple[ActivationSample, ...], ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L167-L167)

### particula.dynamics.forced_parcel.IntervalTrial.attempts

*attribute* · *instance attribute*

```python
attempts: tuple[Attempt, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L165-L165)

### particula.dynamics.forced_parcel.IntervalTrial.cell_id

*attribute* · *instance attribute*

```python
cell_id: NDArray[np.int64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L148-L148)

### particula.dynamics.forced_parcel.IntervalTrial.class_box

*attribute* · *instance attribute*

```python
class_box: NDArray[np.intp]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L149-L149)

### particula.dynamics.forced_parcel.IntervalTrial.class_gain_kg

*attribute* · *instance attribute*

```python
class_gain_kg: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L161-L161)

### particula.dynamics.forced_parcel.IntervalTrial.class_heat_neg_J

*attribute* · *instance attribute*

```python
class_heat_neg_J: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L163-L163)

### particula.dynamics.forced_parcel.IntervalTrial.class_heat_pos_J

*attribute* · *instance attribute*

```python
class_heat_pos_J: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L162-L162)

### particula.dynamics.forced_parcel.IntervalTrial.class_id

*attribute* · *instance attribute*

```python
class_id: NDArray[np.int64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L151-L151)

### particula.dynamics.forced_parcel.IntervalTrial.controls

*attribute* · *instance attribute*

```python
controls: IntervalControls
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L153-L153)

### particula.dynamics.forced_parcel.IntervalTrial.device

*attribute* · *class attribute* · *instance attribute*

```python
device: str = 'cpu'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L170-L170)

### particula.dynamics.forced_parcel.IntervalTrial.end_s

*attribute* · *instance attribute*

```python
end_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L147-L147)

### particula.dynamics.forced_parcel.IntervalTrial.epoch

*attribute* · *instance attribute*

```python
epoch: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L145-L145)

### particula.dynamics.forced_parcel.IntervalTrial.event_state

*attribute* · *instance attribute*

```python
event_state: tuple[EventState, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L169-L169)

### particula.dynamics.forced_parcel.IntervalTrial.events

*attribute* · *instance attribute*

```python
events: tuple[ActivationEvent, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L168-L168)

### particula.dynamics.forced_parcel.IntervalTrial.forcing_id

*attribute* · *instance attribute*

```python
forcing_id: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L154-L154)

### particula.dynamics.forced_parcel.IntervalTrial.heat_neg_J

*attribute* · *instance attribute*

```python
heat_neg_J: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L159-L159)

### particula.dynamics.forced_parcel.IntervalTrial.heat_net_J

*attribute* · *instance attribute*

```python
heat_net_J: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L160-L160)

### particula.dynamics.forced_parcel.IntervalTrial.heat_pos_J

*attribute* · *instance attribute*

```python
heat_pos_J: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L158-L158)

### particula.dynamics.forced_parcel.IntervalTrial.operations

*attribute* · *class attribute* · *instance attribute*

```python
operations: tuple = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L173-L173)

### particula.dynamics.forced_parcel.IntervalTrial.particles

*attribute* · *instance attribute*

```python
particles: ParticleData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L156-L156)

### particula.dynamics.forced_parcel.IntervalTrial.process

*attribute* · *instance attribute*

```python
process: WaterParcel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L152-L152)

### particula.dynamics.forced_parcel.IntervalTrial.revision

*attribute* · *class attribute* · *instance attribute*

```python
revision: str = 'forced-water-cpu/1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L171-L171)

### particula.dynamics.forced_parcel.IntervalTrial.samples

*attribute* · *instance attribute*

```python
samples: tuple[TrialState, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L166-L166)

### particula.dynamics.forced_parcel.IntervalTrial.slot

*attribute* · *instance attribute*

```python
slot: NDArray[np.intp]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L150-L150)

### particula.dynamics.forced_parcel.IntervalTrial.stages

*attribute* · *instance attribute*

```python
stages: tuple[StageCheck, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L155-L155)

### particula.dynamics.forced_parcel.IntervalTrial.start_s

*attribute* · *instance attribute*

```python
start_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L146-L146)

### particula.dynamics.forced_parcel.IntervalTrial.status

*attribute* · *class attribute* · *instance attribute*

```python
status: str = 'success'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L172-L172)

### particula.dynamics.forced_parcel.IntervalTrial.steps

*attribute* · *instance attribute*

```python
steps: tuple[AcceptedStep, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L164-L164)

### particula.dynamics.forced_parcel.IntervalTrial.vapor_kg

*attribute* · *instance attribute*

```python
vapor_kg: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L157-L157)

### particula.dynamics.forced_parcel.IntervalTrial.__init__

*method*

```python
def __init__(epoch: int, start_s: float, end_s: float, cell_id: NDArray[np.int64], class_box: NDArray[np.intp], slot: NDArray[np.intp], class_id: NDArray[np.int64], process: WaterParcel, controls: IntervalControls, forcing_id: str, stages: tuple[StageCheck, ...], particles: ParticleData, vapor_kg: FloatArray, heat_pos_J: FloatArray, heat_neg_J: FloatArray, heat_net_J: FloatArray, class_gain_kg: FloatArray, class_heat_pos_J: FloatArray, class_heat_neg_J: FloatArray, steps: tuple[AcceptedStep, ...], attempts: tuple[Attempt, ...], samples: tuple[TrialState, ...], activation: tuple[tuple[ActivationSample, ...], ...], events: tuple[ActivationEvent, ...], event_state: tuple[EventState, ...], device: str = 'cpu', revision: str = 'forced-water-cpu/1', status: str = 'success', operations: tuple = ()) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L0-L0)

## particula.dynamics.forced_parcel.ParcelBatch

*class* · *dataclass*

```python
class ParcelBatch
```

Re-exported from: `particula.dynamics._parcel_forcing`

Borrowed native state at an accepted boundary in seconds.

Cell IDs index boxes. The Boolean occupied mask and integer class IDs
follow the native (box, slot) axes. IDs need only be unique within each
cell's occupied slots. Padding has no class identity. For continuous
event tracking, carry one history per cell with the accepted particles
after the first interval. Independent host calls require event_state=None.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L25-L42)

### particula.dynamics.forced_parcel.ParcelBatch.cell_id

*attribute* · *instance attribute*

```python
cell_id: NDArray[np.int64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L39-L39)

### particula.dynamics.forced_parcel.ParcelBatch.class_id

*attribute* · *instance attribute*

```python
class_id: NDArray[np.int64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L41-L41)

### particula.dynamics.forced_parcel.ParcelBatch.epoch

*attribute* · *instance attribute*

```python
epoch: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L37-L37)

### particula.dynamics.forced_parcel.ParcelBatch.event_state

*attribute* · *class attribute* · *instance attribute*

```python
event_state: tuple[EventState, ...] | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L42-L42)

### particula.dynamics.forced_parcel.ParcelBatch.occupied

*attribute* · *instance attribute*

```python
occupied: NDArray[np.bool_]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L40-L40)

### particula.dynamics.forced_parcel.ParcelBatch.state

*attribute* · *instance attribute*

```python
state: Aerosol
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L36-L36)

### particula.dynamics.forced_parcel.ParcelBatch.time_s

*attribute* · *instance attribute*

```python
time_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L38-L38)

### particula.dynamics.forced_parcel.ParcelBatch.__init__

*method*

```python
def __init__(state: Aerosol, epoch: int, time_s: float, cell_id: NDArray[np.int64], occupied: NDArray[np.bool_], class_id: NDArray[np.int64], event_state: tuple[EventState, ...] | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L0-L0)

## particula.dynamics.forced_parcel.StageCheck

*class* · *dataclass*

```python
class StageCheck
```

Re-exported from: `particula.dynamics._parcel_forcing`

Audit sample on one zero-based original segment, including its ends.

Vectors follow forcing cell order and use the same SI units. Distinct
stage IDs may share a time and must then agree on T and q exactly.
Stages never subdivide a segment.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L45-L60)

### particula.dynamics.forced_parcel.StageCheck.density

*attribute* · *instance attribute*

```python
density: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L59-L59)

### particula.dynamics.forced_parcel.StageCheck.pressure

*attribute* · *instance attribute*

```python
pressure: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L60-L60)

### particula.dynamics.forced_parcel.StageCheck.q

*attribute* · *instance attribute*

```python
q: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L58-L58)

### particula.dynamics.forced_parcel.StageCheck.segment

*attribute* · *instance attribute*

```python
segment: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L56-L56)

### particula.dynamics.forced_parcel.StageCheck.stage_id

*attribute* · *instance attribute*

```python
stage_id: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L54-L54)

### particula.dynamics.forced_parcel.StageCheck.temperature

*attribute* · *instance attribute*

```python
temperature: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L57-L57)

### particula.dynamics.forced_parcel.StageCheck.time_s

*attribute* · *instance attribute*

```python
time_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L55-L55)

### particula.dynamics.forced_parcel.StageCheck.__init__

*method*

```python
def __init__(stage_id: int, time_s: float, segment: int, temperature: FloatArray, q: FloatArray, density: FloatArray, pressure: FloatArray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_forcing.py#L0-L0)

## particula.dynamics.forced_parcel.WaterParcel

*class* · *dataclass*

```python
class WaterParcel(_WaterParcel)
```

Bases: `particula.dynamics._forced_parcel._WaterParcel`

Re-exported from: `particula.dynamics._parcel_exchange`

Bind a water process to native lanes and a carrier gas.

Supply dimensionless kappa, dry material density in kg/m³, distinct
dry_lane and liquid_lane, full ordered gas_names and the index
vapor_lane of partitioning 'water'. Carrier gas constants rd, rv and
dry heat capacity cp use J/(kg K) on their respective mass bases.
The carrier uses constant-pressure cp for latent temperature feedback
even at fixed dry density. The particle law retains its own water
vapor constant.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L29-L53)

### particula.dynamics.forced_parcel.WaterParcel.cp

*attribute* · *instance attribute*

```python
cp: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L42-L42)

### particula.dynamics.forced_parcel.WaterParcel.dry_density

*attribute* · *instance attribute*

```python
dry_density: float
```

Inherited from: `particula.dynamics._forced_parcel._WaterParcel`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L40-L40)

### particula.dynamics.forced_parcel.WaterParcel.dry_lane

*attribute* · *instance attribute*

```python
dry_lane: int
```

Inherited from: `particula.dynamics._forced_parcel._WaterParcel`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L41-L41)

### particula.dynamics.forced_parcel.WaterParcel.gas_names

*attribute* · *instance attribute*

```python
gas_names: tuple[str, ...]
```

Inherited from: `particula.dynamics._forced_parcel._WaterParcel`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L43-L43)

### particula.dynamics.forced_parcel.WaterParcel.kappa

*attribute* · *instance attribute*

```python
kappa: float
```

Inherited from: `particula.dynamics._forced_parcel._WaterParcel`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L39-L39)

### particula.dynamics.forced_parcel.WaterParcel.liquid_lane

*attribute* · *instance attribute*

```python
liquid_lane: int
```

Inherited from: `particula.dynamics._forced_parcel._WaterParcel`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L42-L42)

### particula.dynamics.forced_parcel.WaterParcel.rd

*attribute* · *instance attribute*

```python
rd: float
```

Inherited from: `particula.dynamics._forced_parcel._WaterParcel`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L45-L45)

### particula.dynamics.forced_parcel.WaterParcel.rv

*attribute* · *instance attribute*

```python
rv: float
```

Inherited from: `particula.dynamics._forced_parcel._WaterParcel`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L46-L46)

### particula.dynamics.forced_parcel.WaterParcel.vapor_lane

*attribute* · *instance attribute*

```python
vapor_lane: int
```

Inherited from: `particula.dynamics._forced_parcel._WaterParcel`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L44-L44)

### particula.dynamics.forced_parcel.WaterParcel.__init__

*method*

```python
def __init__(kappa: float, dry_density: float, dry_lane: int, liquid_lane: int, gas_names: tuple[str, ...], vapor_lane: int, rd: float, rv: float, cp: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L0-L0)

### particula.dynamics.forced_parcel.WaterParcel.__post_init__

*method*

```python
def __post_init__() -> None
```

Require a physical carrier heat capacity.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L44-L53)

## particula.dynamics.forced_parcel.advance_forced_interval

*function*

```python
def advance_forced_interval(batch: ParcelBatch | CudaParcelBatch, forcing: IntervalForcing, *, process: WaterParcel, controls: IntervalControls, device: str) -> IntervalTrial | CudaIntervalTrial
```

Propose one complete interval for a batch of warm discrete aerosols.

**Parameters**

- `batch` (`ParcelBatch | CudaParcelBatch`) — Native boxes and IDs, or their explicit CUDA snapshot.
- `forcing` (`IntervalForcing`) — Source-free carrier knots and mandatory stage observations.
- `process` (`WaterParcel`) — Single-water κ law and carrier constants.
- `controls` (`IntervalControls`) — Fixed relaxed or adaptive RK23 stepping and resource limits.
- `device` (`str`) — "cpu" for NumPy or "warp:cpu" for Warp kernels on CPU views of packed classes. Both use native host containers. The controller, air feedback and diagnostics run on the host. For "cuda:0" supply a snapshot from to_cuda_batch. Only its readback() result is eligible for host acceptance.

**Returns**

- (`IntervalTrial | CudaIntervalTrial`) — CUDA returns a provisional device result. Call its readback()
- (`IntervalTrial | CudaIntervalTrial`) — to get the detached trial returned directly on CPU. On
- (`IntervalTrial | CudaIntervalTrial`) — acceptance the caller adopts the particles
- (`IntervalTrial | CudaIntervalTrial`) — and event state, and adds vapor_kg / dry_mass and heat_net_J /
- (`IntervalTrial | CudaIntervalTrial`) — (dry_mass * cp) once to the source-free endpoint. On veto discard
- (`IntervalTrial | CudaIntervalTrial`) — the trial. No state owned by the caller is written.

**Raises**

- `ValueError` — Invalid binding, history, controls or device.
- `IntervalFailure` — A failed trial, ambiguous event or exceeded limit
prevents a complete proposal for every box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L756-L792)

## particula.dynamics.forced_parcel.advance_host_interval

*function*

```python
def advance_host_interval(batch: ParcelBatch, forcing: IntervalForcing, *, process: WaterParcel, controls: IntervalControls) -> HostIntervalTrial
```

Propose warm water exchange after transport on the NumPy CPU.

Each call starts independently. No activation history is read or built.
The host owns transport and any change in dry density or volume between
calls. During growth each box retains its dry density and volume.

**Parameters**

- `batch` (`ParcelBatch`) — Post-transport air and neutral discrete or particle_resolved particles with event_state=None. Positive counts may be fractional. Supply dry core and water masses in kg per particle.
- `forcing` (`IntervalForcing`) — Blank air history starting at the supplied air state. Repeat that state for a pure split step. All supplied knots are honored.
- `process` (`WaterParcel`) — Water binding and carrier constants. The warm law requires 273.15–308.15 K and wet radii at most 30 µm throughout.
- `controls` (`IntervalControls`) — Fixed relaxed or adaptive RK23 stepping and resource limits.

**Returns**

- (`HostIntervalTrial`) — Detached particles and signed vapor (kg) and heat (J) per box.
- (`HostIntervalTrial`) — Apply both once to the blank endpoint on acceptance. Caller data
- (`HostIntervalTrial`) — remain unchanged on success and failure.

**Raises**

- `ValueError` — Invalid opening state, history, binding or controls.
- `IntervalFailure` — Growth or the interval checks failed in any box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L697-L731)

## particula.dynamics.forced_parcel.to_cuda_batch

*function*

```python
def to_cuda_batch(batch: ParcelBatch, *, device: str = 'cuda:0', max_device_bytes: int = 256 << 20) -> CudaParcelBatch
```

Upload a detached native snapshot, including validation mirrors.

The byte limit covers the upload and one interval's cumulative device
allocations. Keep the mirrors unchanged for the duration of the call.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/forced_parcel.py#L676-L694)
