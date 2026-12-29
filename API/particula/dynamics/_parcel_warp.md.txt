# particula.dynamics._parcel_warp

*module*

Synchronous Warp CPU stages for a host-owned warm parcel batch.

Each kernel sees packed, contiguous float64 views and writes only private
outputs. The host checks air, donor budgets and errors before acceptance.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_warp.py#L1-L1)

## particula.dynamics._parcel_warp.WarpStep

*class* · *dataclass*

```python
class WarpStep(_Step)
```

Bases: `particula.dynamics._parcel_exchange._Step`

Run the active particle stages on Warp CPU.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_warp.py#L33-L137)

### particula.dynamics._parcel_warp.WarpStep.device

*attribute* · *class attribute* · *instance attribute*

```python
device = 'warp:cpu'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_warp.py#L36-L36)

### particula.dynamics._parcel_warp.WarpStep.classes

*attribute* · *instance attribute*

```python
classes: _Classes
```

Inherited from: `particula.dynamics._parcel_exchange._Step`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L198-L198)

### particula.dynamics._parcel_warp.WarpStep.controls

*attribute* · *instance attribute*

```python
controls: IntervalControls
```

Inherited from: `particula.dynamics._parcel_exchange._Step`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L201-L201)

### particula.dynamics._parcel_warp.WarpStep.forcing

*attribute* · *instance attribute*

```python
forcing: IntervalForcing
```

Inherited from: `particula.dynamics._parcel_exchange._Step`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L200-L200)

### particula.dynamics._parcel_warp.WarpStep.launches

*attribute* · *class attribute* · *instance attribute*

```python
launches: int = 0
```

Inherited from: `particula.dynamics._parcel_exchange._Step`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L205-L205)

### particula.dynamics._parcel_warp.WarpStep.process

*attribute* · *instance attribute*

```python
process: WaterParcel
```

Inherited from: `particula.dynamics._parcel_exchange._Step`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L199-L199)

### particula.dynamics._parcel_warp.WarpStep.segment

*attribute* · *instance attribute*

```python
segment: int
```

Inherited from: `particula.dynamics._parcel_exchange._Step`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L202-L202)

### particula.dynamics._parcel_warp.WarpStep.start

*attribute* · *instance attribute*

```python
start: TrialState
```

Inherited from: `particula.dynamics._parcel_exchange._Step`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L203-L203)

### particula.dynamics._parcel_warp.WarpStep._launch

*method*

```python
def _launch(kernel, inputs, outputs)
```

Keep owners alive for the synchronous launch, outside any tape.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_warp.py#L38-L54)

### particula.dynamics._parcel_warp.WarpStep._norm

*method*

```python
def _norm(final, water, h, k1, k2, k3, k4)
```

Reduce the embedded water error on the selected device.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_warp.py#L131-L137)

### particula.dynamics._parcel_warp.WarpStep._probe

*method*

```python
def _probe(time, water, evaluations, fixed_h=0.0)
```

Evaluate the native drive and optionally the relaxed water mass.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_warp.py#L56-L104)

### particula.dynamics._parcel_warp.WarpStep._stage

*method*

```python
def _stage(h, k1, k2, k3, a, b, c)
```

Form a distinct stage from the accepted water inventory.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_warp.py#L106-L111)

### particula.dynamics._parcel_warp.WarpStep.advance

*method*

```python
def advance(h, end, evaluations)
```

Use the native Warp relaxed increment or all four RK23 rates.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_warp.py#L113-L129)

### particula.dynamics._parcel_warp.WarpStep.__init__

*method*

```python
def __init__(classes: _Classes, process: WaterParcel, forcing: IntervalForcing, controls: IntervalControls, segment: int, start: TrialState, launches: int = 0) -> None
```

Inherited from: `particula.dynamics._parcel_exchange._Step`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L0-L0)

### particula.dynamics._parcel_warp.WarpStep.check_donors

*method*

```python
def check_donors(water)
```

Inherited from: `particula.dynamics._parcel_exchange._Step`

Require remaining donors in kg and in the carrier mixing ratio.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L207-L225)

### particula.dynamics._parcel_warp.WarpStep.error

*method*

```python
def error(end, defect)
```

Inherited from: `particula.dynamics._parcel_exchange._Step`

Control the same water defect in particle, vapor and heat units.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L285-L311)

### particula.dynamics._parcel_warp.WarpStep.evaluate

*method*

```python
def evaluate(time, water)
```

Inherited from: `particula.dynamics._parcel_exchange._Step`

Evaluate all occupied classes against the same provisional air.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L239-L256)

### particula.dynamics._parcel_warp.WarpStep.propose

*method*

```python
def propose(time, water)
```

Inherited from: `particula.dynamics._parcel_exchange._Step`

Reject excess gross condensation before crediting evaporation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L227-L237)

### particula.dynamics._parcel_warp.WarpStep.record

*method*

```python
def record(state, delta, gross, es, growth, rate)
```

Inherited from: `particula.dynamics._parcel_exchange._Step`

Check the actual rate used by either backend before reduction.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L258-L283)

### particula.dynamics._parcel_warp.WarpStep.trial

*method*

```python
def trial(h, end, evaluations)
```

Inherited from: `particula.dynamics._parcel_exchange._Step`

Attempt a synchronized batch with no writes to accepted data.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_exchange.py#L313-L319)

## particula.dynamics._parcel_warp._view

*function*

```python
def _view(values)
```

Bind one packed host vector without a conversion or device transfer.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_warp.py#L17-L30)
