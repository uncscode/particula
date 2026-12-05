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

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L99-L174)

### particula.execution.chamber_fitting.ChamberFitExperiment.controls

*attribute* · *instance attribute*

```python
controls: tuple[tuple[str, int], ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L109-L109)

### particula.execution.chamber_fitting.ChamberFitExperiment.parameter_indices

*attribute* · *instance attribute*

```python
parameter_indices: tuple[int, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L110-L110)

### particula.execution.chamber_fitting.ChamberFitExperiment.replay

*attribute* · *instance attribute*

```python
replay: ChamberReplay
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L108-L108)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L112-L132)

### particula.execution.chamber_fitting.ChamberFitExperiment.evaluate

*method*

```python
def evaluate(parameters, gradient)
```

Evaluate one held-out or reference experiment.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L143-L174)

### particula.execution.chamber_fitting.ChamberFitExperiment.fit_joint

*method* · *staticmethod*

```python
def fit_joint(experiments, bounds, starts, **budget)
```

Use the resident optimizer for a compatible set of experiments.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L134-L141)

## particula.execution.chamber_fitting._bind

*function*

```python
def _bind(x: FloatVector, lower: FloatVector, width: FloatVector, i: int, destination: FloatVector, j: int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L13-L22)

## particula.execution.chamber_fitting._collect

*function*

```python
def _collect(source: FloatVector, j: int, i: int, width: FloatVector, gradient: FloatVector)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L25-L33)

## particula.execution.chamber_fitting._collect_loss

*function*

```python
def _collect_loss(source: FloatVector, bad: IntVector, loss: FloatVector)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L36-L41)

## particula.execution.chamber_fitting._joint_loss

*function*

```python
def _joint_loss(experiments, launch, x, low, scale, loss, grad)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L209-L223)

## particula.execution.chamber_fitting._repeat_iterations

*function*

```python
def _repeat_iterations(device, budget, done, iteration, graph)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L193-L206)

## particula.execution.chamber_fitting._update

*function*

```python
def _update(x: FloatVector, loss: FloatVector, grad: FloatVector, best: FloatVector, anchor: FloatVector, anchor_grad: FloatVector, step: FloatVector, done: IntVector, evaluations: IntVector)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L44-L96)

## particula.execution.chamber_fitting._validate_experiments

*function*

```python
def _validate_experiments(experiments, bounds, device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L177-L190)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/chamber_fitting.py#L226-L311)
