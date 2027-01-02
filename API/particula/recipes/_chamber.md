# particula.recipes._chamber

*module*

Ordered discrete CPU chamber steps and their per-air-volume budgets.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_chamber.py#L1-L1)

## particula.recipes._chamber.ChamberRecorder

*class*

```python
class ChamberRecorder(Recorder)
```

Bases: `particula.execution.recording.Recorder`

Accumulate only wall losses between complete outer observations.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_chamber.py#L127-L180)

### particula.recipes._chamber.ChamberRecorder.deposits

*attribute* · *instance attribute*

```python
deposits: list[tuple[float, float]] = []
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_chamber.py#L141-L141)

### particula.recipes._chamber.ChamberRecorder.mass

*attribute* · *instance attribute*

```python
mass = 0.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_chamber.py#L140-L140)

### particula.recipes._chamber.ChamberRecorder.number

*attribute* · *instance attribute*

```python
number = 0.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_chamber.py#L139-L139)

### particula.recipes._chamber.ChamberRecorder._bytes

*attribute* · *instance attribute*

```python
_bytes = 0
```

Inherited from: `particula.execution.recording.Recorder`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L110-L110)

### particula.recipes._chamber.ChamberRecorder._metadata

*attribute* · *instance attribute*

```python
_metadata = None
```

Inherited from: `particula.execution.recording.Recorder`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L109-L109)

### particula.recipes._chamber.ChamberRecorder._rows

*attribute* · *instance attribute*

```python
_rows: dict[str, list[np.ndarray]] = {name: [] for name in self.variables}
```

Inherited from: `particula.execution.recording.Recorder`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L106-L108)

### particula.recipes._chamber.ChamberRecorder._times

*attribute* · *instance attribute*

```python
_times: list[float] = []
```

Inherited from: `particula.execution.recording.Recorder`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L105-L105)

### particula.recipes._chamber.ChamberRecorder.variables

*attribute* · *instance attribute*

```python
variables = tuple(variables)
```

Inherited from: `particula.execution.recording.Recorder`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L90-L90)

### particula.recipes._chamber.ChamberRecorder.metadata

*property*

```python
metadata
```

Extend the detached native metadata with the wall budget axes.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_chamber.py#L159-L168)

### particula.recipes._chamber.ChamberRecorder.last_time

*property*

```python
last_time
```

Inherited from: `particula.execution.recording.Recorder`

Return the last observation time or None for an empty history.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L118-L120)

### particula.recipes._chamber.ChamberRecorder.__init__

*method*

```python
def __init__(fields, *, max_records, max_bytes)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_chamber.py#L130-L141)

### particula.recipes._chamber.ChamberRecorder.accumulate

*method*

```python
def accumulate(particles, before)
```

Measure removed counts per bin at fixed particle mass and volume.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_chamber.py#L143-L149)

### particula.recipes._chamber.ChamberRecorder.arrays

*method*

```python
def arrays()
```

Return the budget and signed mass discrepancy at recorded times.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_chamber.py#L170-L180)

### particula.recipes._chamber.ChamberRecorder.record

*method*

```python
def record(time, state)
```

Retain cumulative losses only alongside accepted native rows.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_chamber.py#L151-L156)

### particula.recipes._chamber.ChamberRecorder._append

*method*

```python
def _append(time, metadata, row)
```

Inherited from: `particula.execution.recording.Recorder`

Append native/reduced values through one atomic boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L201-L230)

### particula.recipes._chamber.ChamberRecorder._get_metadata

*method*

```python
def _get_metadata(state)
```

Inherited from: `particula.execution.recording.Recorder`

Check layout and record stable material and physical box order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L149-L199)

## particula.recipes._chamber._wall

*function*

```python
def _wall(processes)
```

Require the exact ordered pair before indexing either process.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_chamber.py#L16-L28)

## particula.recipes._chamber.bind_chamber

*function*

```python
def bind_chamber(processes)
```

Check process order and bind wall setters without building a strategy.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_chamber.py#L48-L74)

## particula.recipes._chamber.build_wall

*function*

```python
def build_wall(process)
```

Construct the factory-bound native runnable only after admission.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_chamber.py#L119-L124)

## particula.recipes._chamber.chamber_source

*function*

```python
def chamber_source(config)
```

Undo only the derived fields in a detached resolved v2 document.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_chamber.py#L31-L45)

## particula.recipes._chamber.check_wall

*function*

```python
def check_wall(state, parameters, time_step)
```

Check Euler stability on the fixed grid, including empty bins.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_chamber.py#L84-L116)

## particula.recipes._chamber.include_budget

*function*

```python
def include_budget(fields)
```

Record both airborne totals and diagnostics at every observation.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_chamber.py#L77-L81)
