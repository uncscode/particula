# particula.execution.chamber_fitting

*module*

Device-resident bounded fits of differentiable seeded chamber experiments.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L1-L1)

## particula.execution.chamber_fitting.ChamberFitExperiment

*class* · *dataclass*

```python
class ChamberFitExperiment
```

Map a fixed replay's local rate/calibration slots into a shared fit.

Each `(group, slot)` in controls is paired with a global parameter index.
Reusing an index across experiments shares the parameter. Distinct indices
permit separate instrument calibrations. The replay must own observations.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L100-L177)

### particula.execution.chamber_fitting.ChamberFitExperiment.controls

*attribute* · *instance attribute*

```python
controls: tuple[tuple[str, int], ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L110-L110)

### particula.execution.chamber_fitting.ChamberFitExperiment.parameter_indices

*attribute* · *instance attribute*

```python
parameter_indices: tuple[int, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L111-L111)

### particula.execution.chamber_fitting.ChamberFitExperiment.replay

*attribute* · *instance attribute*

```python
replay: ChamberReplay
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L109-L109)

### particula.execution.chamber_fitting.ChamberFitExperiment.__init__

*method*

```python
def __init__(replay: ChamberReplay, controls: tuple[tuple[str, int], ...], parameter_indices: tuple[int, ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L0-L0)

### particula.execution.chamber_fitting.ChamberFitExperiment.__post_init__

*method*

```python
def __post_init__()
```

Validate all local-to-global control bindings.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L113-L133)

### particula.execution.chamber_fitting.ChamberFitExperiment.evaluate

*method*

```python
def evaluate(parameters, gradient)
```

Evaluate one held-out or reference experiment.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L144-L177)

### particula.execution.chamber_fitting.ChamberFitExperiment.fit_joint

*method* · *staticmethod*

```python
def fit_joint(experiments, bounds, starts, **budget)
```

Use the resident optimizer for a compatible set of experiments.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L135-L142)

## particula.execution.chamber_fitting._bind

*function*

```python
def _bind(x: FloatVector, lower: FloatVector, width: FloatVector, i: int, destination: FloatVector, j: int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L14-L23)

## particula.execution.chamber_fitting._collect

*function*

```python
def _collect(source: FloatVector, j: int, i: int, width: FloatVector, gradient: FloatVector)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L26-L34)

## particula.execution.chamber_fitting._collect_loss

*function*

```python
def _collect_loss(source: FloatVector, bad: IntVector, loss: FloatVector)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L37-L42)

## particula.execution.chamber_fitting._joint_loss

*function*

```python
def _joint_loss(experiments, launch, x, low, scale, loss, grad)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L212-L228)

## particula.execution.chamber_fitting._repeat_iterations

*function*

```python
def _repeat_iterations(device, budget, done, iteration, graph)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L196-L209)

## particula.execution.chamber_fitting._update

*function*

```python
def _update(x: FloatVector, loss: FloatVector, grad: FloatVector, best: FloatVector, anchor: FloatVector, anchor_grad: FloatVector, step: FloatVector, done: IntVector, evaluations: IntVector)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L45-L97)

## particula.execution.chamber_fitting._validate_experiments

*function*

```python
def _validate_experiments(experiments, bounds, device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L180-L193)

## particula.execution.chamber_fitting.fit_chamber_experiments

*function*

```python
def fit_chamber_experiments(experiments, bounds, starts, *, max_iterations, max_evaluations)
```

Fit shared parameters by projected spectral gradient with Armijo search.

Each start receives at most min(max_iterations,max_evaluations) trajectory
evaluations. Read final estimates and convergence flags once per start.
Warp CPU and CUDA run the same updates. CUDA captures and replays the
iteration on private chamber buffers with no intermediate host transfers.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L231-L317)
