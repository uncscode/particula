# particula.dynamics.chemistry.inference

*module*

Fit mechanism candidates to experiments with shared or local parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L1-L1)

## particula.dynamics.chemistry.inference.Loss

*attribute* · *module attribute*

```python
Loss = Callable[[Vector, bool], tuple[float, Vector | None]]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L19-L19)

## particula.dynamics.chemistry.inference.Vector

*attribute* · *module attribute*

```python
Vector = NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L18-L18)

## particula.dynamics.chemistry.inference.CandidateFit

*class* · *dataclass*

```python
class CandidateFit
```

Calibration and held-out experiments for one candidate.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L196-L203)

### particula.dynamics.chemistry.inference.CandidateFit.bounds

*attribute* · *instance attribute*

```python
bounds: Sequence[tuple[float, float]]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L201-L201)

### particula.dynamics.chemistry.inference.CandidateFit.experiments

*attribute* · *instance attribute*

```python
experiments: Sequence[ExperimentLoss | ChamberFitExperiment]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L200-L200)

### particula.dynamics.chemistry.inference.CandidateFit.held_out

*attribute* · *class attribute* · *instance attribute*

```python
held_out: Sequence[ExperimentLoss | ChamberFitExperiment] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L203-L203)

### particula.dynamics.chemistry.inference.CandidateFit.starts

*attribute* · *instance attribute*

```python
starts: Sequence[Vector]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L202-L202)

### particula.dynamics.chemistry.inference.CandidateFit.__init__

*method*

```python
def __init__(experiments: Sequence[ExperimentLoss | ChamberFitExperiment], bounds: Sequence[tuple[float, float]], starts: Sequence[Vector], held_out: Sequence[ExperimentLoss | ChamberFitExperiment] = ()) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L0-L0)

## particula.dynamics.chemistry.inference.ExperimentLoss

*class* · *dataclass*

```python
class ExperimentLoss
```

Experiment objective and its mapping into the global parameter vector.

Reusing an index across experiments shares the corresponding physical
parameter. Using a distinct index makes it experiment-specific. The
objective receives local physical values and a gradient request.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L22-L32)

### particula.dynamics.chemistry.inference.ExperimentLoss.evaluate

*attribute* · *instance attribute*

```python
evaluate: Loss
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L32-L32)

### particula.dynamics.chemistry.inference.ExperimentLoss.parameter_indices

*attribute* · *instance attribute*

```python
parameter_indices: tuple[int, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L31-L31)

### particula.dynamics.chemistry.inference.ExperimentLoss.__init__

*method*

```python
def __init__(parameter_indices: tuple[int, ...], evaluate: Loss) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L0-L0)

## particula.dynamics.chemistry.inference.FitResult

*class* · *dataclass*

```python
class FitResult
```

Physical parameters, loss and diagnostics for each start.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L35-L43)

### particula.dynamics.chemistry.inference.FitResult.best_start

*attribute* · *class attribute* · *instance attribute*

```python
best_start: int = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L43-L43)

### particula.dynamics.chemistry.inference.FitResult.converged

*attribute* · *instance attribute*

```python
converged: tuple[bool, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L41-L41)

### particula.dynamics.chemistry.inference.FitResult.evaluations

*attribute* · *instance attribute*

```python
evaluations: tuple[int, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L42-L42)

### particula.dynamics.chemistry.inference.FitResult.loss

*attribute* · *instance attribute*

```python
loss: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L40-L40)

### particula.dynamics.chemistry.inference.FitResult.parameters

*attribute* · *instance attribute*

```python
parameters: Vector
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L39-L39)

### particula.dynamics.chemistry.inference.FitResult.__init__

*method*

```python
def __init__(parameters: Vector, loss: float, converged: tuple[bool, ...], evaluations: tuple[int, ...], best_start: int = 0) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L0-L0)

## particula.dynamics.chemistry.inference.RankedNetwork

*class* · *dataclass*

```python
class RankedNetwork
```

Mechanism and fit, with score gap measured from the best candidate.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L206-L214)

### particula.dynamics.chemistry.inference.RankedNetwork.competitive

*attribute* · *instance attribute*

```python
competitive: bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L214-L214)

### particula.dynamics.chemistry.inference.RankedNetwork.delta

*attribute* · *instance attribute*

```python
delta: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L213-L213)

### particula.dynamics.chemistry.inference.RankedNetwork.fit

*attribute* · *instance attribute*

```python
fit: FitResult
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L211-L211)

### particula.dynamics.chemistry.inference.RankedNetwork.network

*attribute* · *instance attribute*

```python
network: Network
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L210-L210)

### particula.dynamics.chemistry.inference.RankedNetwork.score

*attribute* · *instance attribute*

```python
score: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L212-L212)

### particula.dynamics.chemistry.inference.RankedNetwork.__init__

*method*

```python
def __init__(network: Network, fit: FitResult, score: float, delta: float, competitive: bool) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L0-L0)

## particula.dynamics.chemistry.inference._minimize

*function*

```python
def _minimize(objective, initial, gradient, max_iterations, max_evaluations)
```

Enforce the same objective-call ceiling for AD and finite differences.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L71-L98)

## particula.dynamics.chemistry.inference._parameter_domain

*function*

```python
def _parameter_domain(bounds, starts)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L46-L68)

## particula.dynamics.chemistry.inference.fit_experiments

*function*

```python
def fit_experiments(experiments: Sequence[ExperimentLoss | ChamberFitExperiment], bounds: Sequence[tuple[float, float]], starts: Sequence[Vector], *, gradient: bool = True, max_iterations: int = 100, max_evaluations: int = 1000) -> FitResult
```

Fit finite box-bounded parameters in normalized linear coordinates.

Zero-valued rates are feasible when the supplied lower bound is zero.
Set the bounds equal to fix a parameter for a rate profile or channel
deletion control. Finite-difference fits use the same bounds and starts.

A gradient fit of chamber experiments on a common Warp device keeps
optimizer iterations on that device. Mixed host and chamber experiments
use the host optimizer, as do all finite-difference fits. Each chamber
evaluation then transfers its loss and any requested gradient to the host.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L101-L193)

## particula.dynamics.chemistry.inference.fit_networks

*function*

```python
def fit_networks(search: SearchResult, prepare: Callable[[Network], CandidateFit], *, criterion: str, tolerance: float, gradient=True, max_iterations=100, max_evaluations=1000) -> tuple[RankedNetwork, ...]
```

Rank every enumerated candidate using matched fitting budgets.

For 'aic', each fit objective must be a negative log likelihood for the
same observations and noise model. Count all free fitted parameters.
For 'held_out', score untouched experiments at training estimates.
The tolerance is in the selected score's units. All candidates within
it remain competitive, including simpler parents. Search completeness
and its stopping reason remain available on the supplied SearchResult.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/inference.py#L217-L284)
