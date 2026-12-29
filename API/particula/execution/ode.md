# particula.execution.ode

*module*

Concrete deterministic ODE stepping, separate from runnable finite-step maps.

Rates have units of state per second. Callbacks receive detached read-only
arrays and must be pure: no RNG, observation, or external mutation. The caller
owns state scaling, physical admissibility and linear conservation invariants.
Bogacki-Shampine RK3(2) is for nonstiff rates; ROS-2/3 use the KPP coefficients:
https://kpp.readthedocs.io/en/stable/num_methods/rosenbrock-methods.html
These names are concrete implementation APIs, not package-root exports.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L1-L1)

## particula.execution.ode.Array

*attribute* · *module attribute*

```python
Array = np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L21-L21)

## particula.execution.ode.Jacobian

*attribute* · *module attribute*

```python
Jacobian = Callable[[float, Array], Array | spmatrix | sparray]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L23-L23)

## particula.execution.ode.Rate

*attribute* · *module attribute*

```python
Rate = Callable[[float, Array], Array]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L22-L22)

## particula.execution.ode.AdaptiveSolver

*class*

```python
class AdaptiveSolver
```

Own accepted ODE state and advance one error-controlled step at a time.

Errors use max(abs(error)/(atol + rtol*max(abs(old),abs(new)))). Scalars
or per-component tolerances use the state units, with strictly positive
atol. Domain rejection reduces the step without clipping inventories.
A failed call preserves the last accepted state/time, but retains work
counters. Earlier accepted steps are never rolled back. Output/restart
orchestration observes this owner only between successful step() calls.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L98-L438)

### particula.execution.ode.AdaptiveSolver._fsal

*attribute* · *instance attribute*

```python
_fsal = bool(fsal)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L160-L160)

### particula.execution.ode.AdaptiveSolver._fsal_k1

*attribute* · *instance attribute*

```python
_fsal_k1: Array | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L161-L161)

### particula.execution.ode.AdaptiveSolver._state

*attribute* · *instance attribute*

```python
_state = value
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L141-L141)

### particula.execution.ode.AdaptiveSolver._time

*attribute* · *instance attribute*

```python
_time = self._scalar(time, 'time', positive=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L142-L142)

### particula.execution.ode.AdaptiveSolver._trial_k4

*attribute* · *instance attribute*

```python
_trial_k4: Array | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L162-L162)

### particula.execution.ode.AdaptiveSolver.atol

*attribute* · *instance attribute*

```python
atol = self._tolerance(atol, value.shape, 'atol', True)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L156-L156)

### particula.execution.ode.AdaptiveSolver.last_error

*attribute* · *instance attribute*

```python
last_error = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L159-L159)

### particula.execution.ode.AdaptiveSolver.max_step

*attribute* · *instance attribute*

```python
max_step = self._scalar(max_step, 'max_step')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L144-L144)

### particula.execution.ode.AdaptiveSolver.max_trials

*attribute* · *instance attribute*

```python
max_trials = max_trials
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L154-L154)

### particula.execution.ode.AdaptiveSolver.method

*attribute* · *instance attribute*

```python
method = method
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L139-L139)

### particula.execution.ode.AdaptiveSolver.min_step

*attribute* · *instance attribute*

```python
min_step = self._scalar(min_step, 'min_step')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L143-L143)

### particula.execution.ode.AdaptiveSolver.next_step

*attribute* · *instance attribute*

```python
next_step = first_step
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L157-L157)

### particula.execution.ode.AdaptiveSolver.problem

*attribute* · *instance attribute*

```python
problem = problem
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L138-L138)

### particula.execution.ode.AdaptiveSolver.rtol

*attribute* · *instance attribute*

```python
rtol = self._tolerance(rtol, value.shape, 'rtol', False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L155-L155)

### particula.execution.ode.AdaptiveSolver.statistics

*attribute* · *instance attribute*

```python
statistics = StepStatistics()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L158-L158)

### particula.execution.ode.AdaptiveSolver.state

*property*

```python
state
```

Return detached accepted state in the caller's declared units.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L185-L187)

### particula.execution.ode.AdaptiveSolver.time

*property*

```python
time
```

Return accepted absolute time in seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L190-L192)

### particula.execution.ode.AdaptiveSolver.__init__

*method*

```python
def __init__(problem, state, *, time=0.0, method='rk23', rtol=1e-05, atol=1e-12, first_step=0.001, min_step=1e-14, max_step=1.0, max_trials=100, fsal=False)
```

Validate configuration and detach initial state before any rates.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L109-L162)

### particula.execution.ode.AdaptiveSolver._check

*method*

```python
def _check(state)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L194-L198)

### particula.execution.ode.AdaptiveSolver._linearize

*method*

```python
def _linearize(t, y, h, gamma)
```

Factor the Rosenbrock matrix once for all stages of one trial.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L228-L312)

### particula.execution.ode.AdaptiveSolver._rate

*method*

```python
def _rate(time, state)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L200-L210)

### particula.execution.ode.AdaptiveSolver._rk23

*method*

```python
def _rk23(t, y, h, *, end=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L216-L226)

### particula.execution.ode.AdaptiveSolver._rk23_candidate

*method*

```python
def _rk23_candidate(y, increment)
```

Combine the accepted state and trial increment before stage four.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L212-L214)

### particula.execution.ode.AdaptiveSolver._ros2

*method*

```python
def _ros2(t, y, h)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L314-L322)

### particula.execution.ode.AdaptiveSolver._ros3

*method*

```python
def _ros3(t, y, h)
```

Take a KPP ROS-3 trial with an embedded second-order estimate.

Three stage solves share one factorization and two rate evaluations.
Each stage includes two residual-correction solves, counted in stats.
Coefficients: KineticPreProcessor/KPP int/rosenbrock.f90, Ros3,
Git blob baf1ef64538a5128db5e1154ac7fd1b39c41f665. The Jacobian
convention here is df_i/dy_j, without KPP's storage transpose.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L324-L363)

### particula.execution.ode.AdaptiveSolver._scalar

*method* · *staticmethod*

```python
def _scalar(value, name, positive=True)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L164-L171)

### particula.execution.ode.AdaptiveSolver._tolerance

*method* · *staticmethod*

```python
def _tolerance(value, shape, name, positive)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L173-L182)

### particula.execution.ode.AdaptiveSolver._trial

*method*

```python
def _trial(h, end)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L365-L372)

### particula.execution.ode.AdaptiveSolver.step

*method*

```python
def step(bound)
```

Accept one step no later than bound [s]; return its accepted time.

At an already reached bound this is a no-op. Only explicit domain
failures are retried; configuration errors and callback bugs propagate.
Repeated rejection or unrepresentable time advance raises RuntimeError.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L374-L438)

## particula.execution.ode.ODEProblem

*class* · *dataclass*

```python
class ODEProblem
```

Declare pure continuous derivatives and optional stiff-method inputs.

jacobian[i,j] is df_i/dy_j. ROS-2/3 require both jacobian and
time_derivative (partial f/partial t at fixed state); autonomous problems
explicitly supply zeros for the latter. admissible checks all internal
stages and the accepted candidate, without changing either.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L30-L51)

### particula.execution.ode.ODEProblem.admissible

*attribute* · *instance attribute*

```python
admissible: Callable[[Array], bool]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L41-L41)

### particula.execution.ode.ODEProblem.jacobian

*attribute* · *class attribute* · *instance attribute*

```python
jacobian: Jacobian | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L42-L42)

### particula.execution.ode.ODEProblem.linear_solver

*attribute* · *class attribute* · *instance attribute*

```python
linear_solver: Callable[[float, Array, float, float], tuple[Callable[[Array], Array], Callable[[Array], Array]]] | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L45-L51)

### particula.execution.ode.ODEProblem.rate

*attribute* · *instance attribute*

```python
rate: Rate
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L40-L40)

### particula.execution.ode.ODEProblem.time_derivative

*attribute* · *class attribute* · *instance attribute*

```python
time_derivative: Rate | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L43-L43)

### particula.execution.ode.ODEProblem.validate_candidate

*attribute* · *class attribute* · *instance attribute*

```python
validate_candidate: Rate | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L44-L44)

### particula.execution.ode.ODEProblem.__init__

*method*

```python
def __init__(rate: Rate, admissible: Callable[[Array], bool], jacobian: Jacobian | None = None, time_derivative: Rate | None = None, validate_candidate: Rate | None = None, linear_solver: Callable[[float, Array, float, float], tuple[Callable[[Array], Array], Callable[[Array], Array]]] | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L0-L0)

## particula.execution.ode.StepStatistics

*class* · *dataclass*

```python
class StepStatistics
```

Count trial work separately from accepted steps.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L54-L65)

### particula.execution.ode.StepStatistics.accepted

*attribute* · *class attribute* · *instance attribute*

```python
accepted: int = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L58-L58)

### particula.execution.ode.StepStatistics.domain_rejected

*attribute* · *class attribute* · *instance attribute*

```python
domain_rejected: int = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L60-L60)

### particula.execution.ode.StepStatistics.factorizations

*attribute* · *class attribute* · *instance attribute*

```python
factorizations: int = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L64-L64)

### particula.execution.ode.StepStatistics.jacobian_calls

*attribute* · *class attribute* · *instance attribute*

```python
jacobian_calls: int = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L62-L62)

### particula.execution.ode.StepStatistics.linear_solves

*attribute* · *class attribute* · *instance attribute*

```python
linear_solves: int = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L65-L65)

### particula.execution.ode.StepStatistics.rate_calls

*attribute* · *class attribute* · *instance attribute*

```python
rate_calls: int = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L61-L61)

### particula.execution.ode.StepStatistics.rejected

*attribute* · *class attribute* · *instance attribute*

```python
rejected: int = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L59-L59)

### particula.execution.ode.StepStatistics.time_derivative_calls

*attribute* · *class attribute* · *instance attribute*

```python
time_derivative_calls: int = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L63-L63)

### particula.execution.ode.StepStatistics.__init__

*method*

```python
def __init__(accepted: int = 0, rejected: int = 0, domain_rejected: int = 0, rate_calls: int = 0, jacobian_calls: int = 0, time_derivative_calls: int = 0, factorizations: int = 0, linear_solves: int = 0) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L0-L0)

## particula.execution.ode.TrialDomainError

*class*

```python
class TrialDomainError(ValueError)
```

Bases: `ValueError`

A proposed intermediate state is outside the model's physical domain.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L26-L27)

## particula.execution.ode._readonly

*function*

```python
def _readonly(value)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L68-L71)

## particula.execution.ode._rk23_stages

*function*

```python
def _rk23_stages(rate, t, y, h, end, k1, combine=np.add)
```

Finish a Bogacki–Shampine trial from a supplied first derivative.

The owner controls first-stage reuse, candidate reconstruction, and
domain checks. Return the proposed state, embedded defect and last rate.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L74-L85)

## particula.execution.ode._step_factor

*function*

```python
def _step_factor(method, norm)
```

Return the shared step multiplier after acceptance or rejection.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/ode.py#L88-L95)
