# particula.gpu.statistical_pipeline

*module*

Bind fixed-capacity statistical event operations on the prepared stream.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L1-L1)

## particula.gpu.statistical_pipeline.StatisticalWorkspace

*class*

```python
class StatisticalWorkspace
```

Fixed event scratch shared by one owner’s split operators.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L43-L1023)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.device

*attribute* · *instance attribute*

```python
device = owner.device.native
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L49-L49)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.duration

*attribute* · *instance attribute*

```python
duration = owner.time_step
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L51-L51)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.effective

*attribute* · *instance attribute*

```python
effective = self.zeros(self.shape)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L77-L77)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.environment

*attribute* · *instance attribute*

```python
environment = session.environment
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L52-L52)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.failure

*attribute* · *instance attribute*

```python
failure = owner._device_failure
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L50-L50)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.gas

*attribute* · *instance attribute*

```python
gas = session.gas
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L53-L53)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.live

*attribute* · *instance attribute*

```python
live = kernels.Edges()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L54-L54)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.point

*attribute* · *instance attribute*

```python
point = self.zeros(self.shape, wp.bool)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L75-L75)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.radius

*attribute* · *instance attribute*

```python
radius = self.zeros(self.shape)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L76-L76)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.shape

*attribute* · *instance attribute*

```python
shape = self.live.labels.shape[:2]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L64-L64)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.state

*attribute* · *instance attribute*

```python
state = collision.Cohorts()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L67-L67)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.status

*attribute* · *instance attribute*

```python
status = self.zeros(self.boxes, wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L66-L66)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.trial

*attribute* · *instance attribute*

```python
trial = _scratch(self.live)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L63-L63)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.__init__

*method*

```python
def __init__(owner, side)
```

Bind endpoints and counters on the owner stream.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L46-L77)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.bind

*method*

```python
def bind(processes, state, coupling)
```

Construct one launch sequence per native event or transport stage.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L984-L1023)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.collide

*method*

```python
def collide(process)
```

Bind the exact weighted full-pair law and per-parcel work bounds.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L494-L905)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.ion_events

*method*

```python
def ion_events(coupling)
```

Advance explicit LF2013 events on the same weighted cohorts.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L907-L982)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.operation

*method*

```python
def operation(name, launches, *, reset=(), transport=False, role=1)
```

Freeze array references for uncaptured and graph execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L87-L154)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.sink

*method*

```python
def sink(process)
```

Apply member survival and co-dilute gas and free ion inventories.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L289-L492)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.source

*method*

```python
def source(process, gas, particles)
```

Plan gas-limited production and activate matching or idle points.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L156-L287)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.upload

*method*

```python
def upload(values)
```

Copy immutable operator constants on the owning device.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L83-L85)

### particula.gpu.statistical_pipeline.StatisticalWorkspace.zeros

*method*

```python
def zeros(shape, dtype=wp.float64)
```

Reserve physical or integer work arrays at bind time.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L79-L81)

## particula.gpu.statistical_pipeline._fields

*function*

```python
def _fields(edges)
```

Return writable endpoint arrays in a stable copy order.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L33-L40)

## particula.gpu.statistical_pipeline._scratch

*function*

```python
def _scratch(live)
```

Allocate separate buffers for compaction and exchange.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_pipeline.py#L18-L30)
