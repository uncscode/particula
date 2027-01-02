# particula.dynamics._parcel_exchange

*module*

Trial calculations for warm parcels at fixed dry density.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L1-L1)

## particula.dynamics._parcel_exchange.Evaluation

*class* · *dataclass*

```python
class Evaluation
```

Raw growth with donor checks relative to the accepted step start.

delta_kg is signed per class. gross_kg and release_kg are nonnegative
magnitudes per box. Saturation pressure is Pa per box. Growth factors
and water_rate (kg/s per particle) use packed class order.
liquid_mixing_rate is the sum in kg/(kg dry s) per box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L115-L134)

### particula.dynamics._parcel_exchange.Evaluation.background_change_kg

*attribute* · *instance attribute*

```python
background_change_kg: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L129-L129)

### particula.dynamics._parcel_exchange.Evaluation.delta_kg

*attribute* · *instance attribute*

```python
delta_kg: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L126-L126)

### particula.dynamics._parcel_exchange.Evaluation.gross_kg

*attribute* · *instance attribute*

```python
gross_kg: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L127-L127)

### particula.dynamics._parcel_exchange.Evaluation.growth

*attribute* · *instance attribute*

```python
growth: parcel._WaterGrowth
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L132-L132)

### particula.dynamics._parcel_exchange.Evaluation.liquid_mixing_rate

*attribute* · *instance attribute*

```python
liquid_mixing_rate: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L134-L134)

### particula.dynamics._parcel_exchange.Evaluation.release_kg

*attribute* · *instance attribute*

```python
release_kg: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L128-L128)

### particula.dynamics._parcel_exchange.Evaluation.remaining_kg

*attribute* · *instance attribute*

```python
remaining_kg: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L130-L130)

### particula.dynamics._parcel_exchange.Evaluation.saturation

*attribute* · *instance attribute*

```python
saturation: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L131-L131)

### particula.dynamics._parcel_exchange.Evaluation.state

*attribute* · *instance attribute*

```python
state: TrialState
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L125-L125)

### particula.dynamics._parcel_exchange.Evaluation.water_rate

*attribute* · *instance attribute*

```python
water_rate: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L133-L133)

### particula.dynamics._parcel_exchange.Evaluation.__init__

*method*

```python
def __init__(state: TrialState, delta_kg: FloatArray, gross_kg: FloatArray, release_kg: FloatArray, background_change_kg: FloatArray, remaining_kg: FloatArray, saturation: FloatArray, growth: parcel._WaterGrowth, water_rate: FloatArray, liquid_mixing_rate: FloatArray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L0-L0)

## particula.dynamics._parcel_exchange.TrialState

*class* · *dataclass*

```python
class TrialState
```

Provisional air per box in K, kg/kg dry, Pa and saturation ratio.

Water is kg per particle and radii are m in packed class order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L99-L112)

### particula.dynamics._parcel_exchange.TrialState.pressure

*attribute* · *instance attribute*

```python
pressure: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L109-L109)

### particula.dynamics._parcel_exchange.TrialState.q

*attribute* · *instance attribute*

```python
q: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L108-L108)

### particula.dynamics._parcel_exchange.TrialState.rh

*attribute* · *instance attribute*

```python
rh: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L110-L110)

### particula.dynamics._parcel_exchange.TrialState.temperature

*attribute* · *instance attribute*

```python
temperature: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L107-L107)

### particula.dynamics._parcel_exchange.TrialState.time_s

*attribute* · *instance attribute*

```python
time_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L106-L106)

### particula.dynamics._parcel_exchange.TrialState.water_kg

*attribute* · *instance attribute*

```python
water_kg: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L111-L111)

### particula.dynamics._parcel_exchange.TrialState.wet_radius

*attribute* · *instance attribute*

```python
wet_radius: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L112-L112)

### particula.dynamics._parcel_exchange.TrialState.__init__

*method*

```python
def __init__(time_s: float, temperature: FloatArray, q: FloatArray, pressure: FloatArray, rh: FloatArray, water_kg: FloatArray, wet_radius: FloatArray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L0-L0)

## particula.dynamics._parcel_exchange.WaterParcel

*class* · *dataclass*

```python
class WaterParcel(_WaterParcel)
```

Bases: `particula.dynamics._forced_parcel._WaterParcel`

Bind a water process to native lanes and a carrier gas.

Supply dimensionless kappa, dry material density in kg/m³, distinct
dry_lane and liquid_lane, full ordered gas_names and the index
vapor_lane of partitioning 'water'. Carrier gas constants rd, rv and
dry heat capacity cp use J/(kg K) on their respective mass bases.
The carrier uses constant-pressure cp for latent temperature feedback
even at fixed dry density. The particle law retains its own water
vapor constant.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L29-L53)

### particula.dynamics._parcel_exchange.WaterParcel.cp

*attribute* · *instance attribute*

```python
cp: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L42-L42)

### particula.dynamics._parcel_exchange.WaterParcel.dry_density

*attribute* · *instance attribute*

```python
dry_density: float
```

Inherited from: `particula.dynamics._forced_parcel._WaterParcel`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L40-L40)

### particula.dynamics._parcel_exchange.WaterParcel.dry_lane

*attribute* · *instance attribute*

```python
dry_lane: int
```

Inherited from: `particula.dynamics._forced_parcel._WaterParcel`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L41-L41)

### particula.dynamics._parcel_exchange.WaterParcel.gas_names

*attribute* · *instance attribute*

```python
gas_names: tuple[str, ...]
```

Inherited from: `particula.dynamics._forced_parcel._WaterParcel`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L43-L43)

### particula.dynamics._parcel_exchange.WaterParcel.kappa

*attribute* · *instance attribute*

```python
kappa: float
```

Inherited from: `particula.dynamics._forced_parcel._WaterParcel`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L39-L39)

### particula.dynamics._parcel_exchange.WaterParcel.liquid_lane

*attribute* · *instance attribute*

```python
liquid_lane: int
```

Inherited from: `particula.dynamics._forced_parcel._WaterParcel`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L42-L42)

### particula.dynamics._parcel_exchange.WaterParcel.rd

*attribute* · *instance attribute*

```python
rd: float
```

Inherited from: `particula.dynamics._forced_parcel._WaterParcel`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L45-L45)

### particula.dynamics._parcel_exchange.WaterParcel.rv

*attribute* · *instance attribute*

```python
rv: float
```

Inherited from: `particula.dynamics._forced_parcel._WaterParcel`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L46-L46)

### particula.dynamics._parcel_exchange.WaterParcel.vapor_lane

*attribute* · *instance attribute*

```python
vapor_lane: int
```

Inherited from: `particula.dynamics._forced_parcel._WaterParcel`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_forced_parcel.py#L44-L44)

### particula.dynamics._parcel_exchange.WaterParcel.__init__

*method*

```python
def __init__(kappa: float, dry_density: float, dry_lane: int, liquid_lane: int, gas_names: tuple[str, ...], vapor_lane: int, rd: float, rv: float, cp: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L0-L0)

### particula.dynamics._parcel_exchange.WaterParcel.__post_init__

*method*

```python
def __post_init__() -> None
```

Require a physical carrier heat capacity.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L44-L53)

## particula.dynamics._parcel_exchange._Classes

*class* · *dataclass*

```python
class _Classes
```

Occupied classes in box order then increasing class ID.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L56-L96)

### particula.dynamics._parcel_exchange._Classes.box

*attribute* · *instance attribute*

```python
box: NDArray[np.intp]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L60-L60)

### particula.dynamics._parcel_exchange._Classes.counts

*attribute* · *instance attribute*

```python
counts: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L63-L63)

### particula.dynamics._parcel_exchange._Classes.dry

*attribute* · *instance attribute*

```python
dry: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L66-L66)

### particula.dynamics._parcel_exchange._Classes.dry_r3

*attribute* · *instance attribute*

```python
dry_r3: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L65-L65)

### particula.dynamics._parcel_exchange._Classes.groups

*attribute* · *instance attribute*

```python
groups: tuple[slice, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L67-L67)

### particula.dynamics._parcel_exchange._Classes.ids

*attribute* · *instance attribute*

```python
ids: NDArray[np.int64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L62-L62)

### particula.dynamics._parcel_exchange._Classes.initial

*attribute* · *instance attribute*

```python
initial: FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L64-L64)

### particula.dynamics._parcel_exchange._Classes.slot

*attribute* · *instance attribute*

```python
slot: NDArray[np.intp]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L61-L61)

### particula.dynamics._parcel_exchange._Classes.__init__

*method*

```python
def __init__(box: NDArray[np.intp], slot: NDArray[np.intp], ids: NDArray[np.int64], counts: FloatArray, initial: FloatArray, dry_r3: FloatArray, dry: FloatArray, groups: tuple[slice, ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L0-L0)

### particula.dynamics._parcel_exchange._Classes.pack

*method* · *classmethod*

```python
def pack(batch: ParcelBatch, process: WaterParcel)
```

Select occupied slots without touching padding.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L69-L92)

### particula.dynamics._parcel_exchange._Classes.totals

*method*

```python
def totals(values: FloatArray) -> FloatArray
```

Reduce extensive values in stable class order with compensation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L94-L96)

## particula.dynamics._parcel_exchange._Step

*class* · *dataclass*

```python
class _Step
```

Shared accepted boundary for all stages and retries of one step.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L194-L338)

### particula.dynamics._parcel_exchange._Step.classes

*attribute* · *instance attribute*

```python
classes: _Classes
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L198-L198)

### particula.dynamics._parcel_exchange._Step.controls

*attribute* · *instance attribute*

```python
controls: IntervalControls
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L201-L201)

### particula.dynamics._parcel_exchange._Step.device

*attribute* · *class attribute*

```python
device: str = 'cpu'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L204-L204)

### particula.dynamics._parcel_exchange._Step.forcing

*attribute* · *instance attribute*

```python
forcing: IntervalForcing
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L200-L200)

### particula.dynamics._parcel_exchange._Step.launches

*attribute* · *class attribute* · *instance attribute*

```python
launches: int = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L205-L205)

### particula.dynamics._parcel_exchange._Step.process

*attribute* · *instance attribute*

```python
process: WaterParcel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L199-L199)

### particula.dynamics._parcel_exchange._Step.segment

*attribute* · *instance attribute*

```python
segment: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L202-L202)

### particula.dynamics._parcel_exchange._Step.start

*attribute* · *instance attribute*

```python
start: TrialState
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L203-L203)

### particula.dynamics._parcel_exchange._Step.__init__

*method*

```python
def __init__(classes: _Classes, process: WaterParcel, forcing: IntervalForcing, controls: IntervalControls, segment: int, start: TrialState, launches: int = 0) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L0-L0)

### particula.dynamics._parcel_exchange._Step.advance

*method*

```python
def advance(h, end, evaluations)
```

Advance the populated batch with NumPy and the native RK stages.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L321-L338)

### particula.dynamics._parcel_exchange._Step.check_donors

*method*

```python
def check_donors(water)
```

Require remaining donors in kg and in the carrier mixing ratio.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L207-L225)

### particula.dynamics._parcel_exchange._Step.error

*method*

```python
def error(end, defect)
```

Control the same water defect in particle, vapor and heat units.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L285-L311)

### particula.dynamics._parcel_exchange._Step.evaluate

*method*

```python
def evaluate(time, water)
```

Evaluate all occupied classes against the same provisional air.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L239-L256)

### particula.dynamics._parcel_exchange._Step.propose

*method*

```python
def propose(time, water)
```

Reject excess gross condensation before crediting evaporation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L227-L237)

### particula.dynamics._parcel_exchange._Step.record

*method*

```python
def record(state, delta, gross, es, growth, rate)
```

Check the actual rate used by either backend before reduction.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L258-L283)

### particula.dynamics._parcel_exchange._Step.trial

*method*

```python
def trial(h, end, evaluations)
```

Attempt a synchronized batch with no writes to accepted data.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L313-L319)

## particula.dynamics._parcel_exchange._air

*function*

```python
def _air(process, forcing, time, water, radius, temp, q) -> TrialState
```

Close the carrier EOS for a trial stage or published boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L156-L165)

## particula.dynamics._parcel_exchange._relaxed

*function*

```python
def _relaxed(evaluation: Evaluation, classes: _Classes, process: WaterParcel, h: float) -> FloatArray
```

Match the restoring slope in gpu.kernels.parcel._grown_radius.

Factor the difference of squares to obtain Δr, then update shell mass.
This preserves a carried film when the increment is zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L168-L191)

## particula.dynamics._parcel_exchange._state

*function*

```python
def _state(classes, process, forcing, segment, time, water) -> TrialState
```

Apply cumulative phase feedback to prescribed air at one clock.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L137-L153)
