# particula.experimental_design.inference

*module*

Bounded Gaussian fits and held-out comparisons of aerosol processes.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L1-L1)

## particula.experimental_design.inference.CandidateFit

*class* · *dataclass*

```python
class CandidateFit
```

One converged model fit; scores are half squared whitened residuals.

parameter_covariance is a local linear approximation conditional on the
specified measurement covariance. It is unavailable for active bounds or
a deficient Jacobian. Predictions and residuals follow the observed
schedule, channel order and units. Residuals are predicted minus observed
and are NaN wherever the observation is missing.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L13-L30)

### particula.experimental_design.inference.CandidateFit.converged_starts

*attribute* · *instance attribute*

```python
converged_starts: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L30-L30)

### particula.experimental_design.inference.CandidateFit.heldout_score

*attribute* · *instance attribute*

```python
heldout_score: float | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L29-L29)

### particula.experimental_design.inference.CandidateFit.parameter_covariance

*attribute* · *instance attribute*

```python
parameter_covariance: np.ndarray | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L25-L25)

### particula.experimental_design.inference.CandidateFit.parameters

*attribute* · *instance attribute*

```python
parameters: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L24-L24)

### particula.experimental_design.inference.CandidateFit.predicted

*attribute* · *instance attribute*

```python
predicted: Signals
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L26-L26)

### particula.experimental_design.inference.CandidateFit.residuals

*attribute* · *instance attribute*

```python
residuals: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L27-L27)

### particula.experimental_design.inference.CandidateFit.train_score

*attribute* · *instance attribute*

```python
train_score: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L28-L28)

### particula.experimental_design.inference.CandidateFit.__init__

*method*

```python
def __init__(parameters: np.ndarray, parameter_covariance: np.ndarray | None, predicted: Signals, residuals: np.ndarray, train_score: float, heldout_score: float | None, converged_starts: int) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L0-L0)

## particula.experimental_design.inference._CovarianceBlock

*class*

```python
class _CovarianceBlock
```

Factor a joint Gaussian over the observed entries of one block.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L33-L68)

### particula.experimental_design.inference._CovarianceBlock.cross_factor

*attribute* · *instance attribute*

```python
cross_factor = factor[cut:, :cut]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L55-L55)

### particula.experimental_design.inference._CovarianceBlock.heldout_factor

*attribute* · *instance attribute*

```python
heldout_factor = factor[cut:, cut:]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L56-L56)

### particula.experimental_design.inference._CovarianceBlock.test

*attribute* · *instance attribute*

```python
test = np.flatnonzero(present & heldout)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L38-L38)

### particula.experimental_design.inference._CovarianceBlock.train

*attribute* · *instance attribute*

```python
train = np.flatnonzero(present & ~heldout)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L37-L37)

### particula.experimental_design.inference._CovarianceBlock.training_factor

*attribute* · *instance attribute*

```python
training_factor = factor[:cut, :cut]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L54-L54)

### particula.experimental_design.inference._CovarianceBlock.__init__

*method*

```python
def __init__(cov, present, heldout, offset)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L36-L56)

### particula.experimental_design.inference._CovarianceBlock.score_test

*method*

```python
def score_test(residual, white)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L63-L68)

### particula.experimental_design.inference._CovarianceBlock.whiten

*method*

```python
def whiten(residual)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L58-L61)

## particula.experimental_design.inference._GaussianBlocks

*class*

```python
class _GaussianBlocks
```

Keep time-local covariance block diagonal without dense expansion.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L71-L113)

### particula.experimental_design.inference._GaussianBlocks.blocks

*attribute* · *instance attribute*

```python
blocks = [_CovarianceBlock(cov[t], present[t], heldout[t], t * channels) for t in range(rows) if present[t].any()]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L90-L94)

### particula.experimental_design.inference._GaussianBlocks.__init__

*method*

```python
def __init__(observed, covariance, heldout)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L74-L100)

### particula.experimental_design.inference._GaussianBlocks.score_test

*method*

```python
def score_test(residual, white)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L105-L113)

### particula.experimental_design.inference._GaussianBlocks.whiten

*method*

```python
def whiten(residual)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L102-L103)

## particula.experimental_design.inference._fit_one

*function*

```python
def _fit_one(predictor, observed, blocks, starts, bounds, max_nfev)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L130-L169)

## particula.experimental_design.inference._local_covariance

*function*

```python
def _local_covariance(result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L116-L127)

## particula.experimental_design.inference.fit_observations

*function*

```python
def fit_observations(observed: Signals, candidates: Mapping[str, Callable], *, covariance, starts, bounds=(-np.inf, np.inf), heldout=None, max_nfev=500)
```

Refit each candidate with shared nuisance bounds, starts and budget.

Each candidate maps a parameter vector to Signals. Use starts=[[]] for
fixed predictions. Covariance follows observed.names and is shared across
models. Supply a channel matrix, a matrix per time, or a full joint matrix
in row-major time/channel order. Missing readings (NaN) drop out. A
detection limit is informative censoring; use a censored likelihood or
calibrate the entire missing-value rule in independent simulated campaigns.
heldout marks observations scored conditionally on the training residuals
with the same fixed covariance, without fitting to their values.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L172-L207)

## particula.experimental_design.inference.rank_candidates

*function*

```python
def rank_candidates(losses, *, minimum_gap)
```

Return the best candidate or None when its runner-up is too close.

Use comparable losses evaluated on the same data. Calibrate minimum_gap
with the entire fitting/search procedure, including the unresolved call.
Exact ties always remain unresolved.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L210-L231)
