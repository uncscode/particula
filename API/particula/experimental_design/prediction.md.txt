# particula.experimental_design.prediction

*module*

Non-destructive aerosol forecasts on an explicit observation schedule.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L1-L1)

## particula.experimental_design.prediction.ObserverResponse

*class* · *dataclass*

```python
class ObserverResponse
```

Scalar channel from an existing observer bound to one simulation.

bind(owner, exit_stack) returns (record, values). record() appends one
sample; values() flushes and returns the corresponding 1-D vector. Use
exit_stack for temporary per-realization resources. Response authors can
aggregate resident state before transfer using the owner's observer API.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L56-L73)

### particula.experimental_design.prediction.ObserverResponse.bind

*attribute* · *instance attribute*

```python
bind: Callable
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L69-L69)

### particula.experimental_design.prediction.ObserverResponse.inputs

*attribute* · *instance attribute*

```python
inputs: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L68-L68)

### particula.experimental_design.prediction.ObserverResponse.name

*attribute* · *instance attribute*

```python
name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L66-L66)

### particula.experimental_design.prediction.ObserverResponse.unit

*attribute* · *instance attribute*

```python
unit: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L67-L67)

### particula.experimental_design.prediction.ObserverResponse.__init__

*method*

```python
def __init__(name: str, unit: str, inputs: tuple[str, ...], bind: Callable) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L0-L0)

### particula.experimental_design.prediction.ObserverResponse.__post_init__

*method*

```python
def __post_init__()
```

Validate metadata before binding or advancing a simulation.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L71-L73)

## particula.experimental_design.prediction.StateResponse

*class* · *dataclass*

```python
class StateResponse
```

Define a scalar channel evaluated on a detached aerosol snapshot.

inputs documents the state fields used, unit labels the scalar result,
and sample(state) selects the appropriate box and species explicitly.
A Warp simulation downloads a snapshot for each sampled step if a state
response is present. CCN and extinction responses use reduced observers.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L36-L53)

### particula.experimental_design.prediction.StateResponse.inputs

*attribute* · *instance attribute*

```python
inputs: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L48-L48)

### particula.experimental_design.prediction.StateResponse.name

*attribute* · *instance attribute*

```python
name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L46-L46)

### particula.experimental_design.prediction.StateResponse.sample

*attribute* · *instance attribute*

```python
sample: Callable
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L49-L49)

### particula.experimental_design.prediction.StateResponse.unit

*attribute* · *instance attribute*

```python
unit: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L47-L47)

### particula.experimental_design.prediction.StateResponse.__init__

*method*

```python
def __init__(name: str, unit: str, inputs: tuple[str, ...], sample: Callable) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L0-L0)

### particula.experimental_design.prediction.StateResponse.__post_init__

*method*

```python
def __post_init__()
```

Require named inputs for user-defined signals.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L51-L53)

## particula.experimental_design.prediction._collect

*function*

```python
def _collect(owner, steps, responses, stack, dt)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L130-L166)

## particula.experimental_design.prediction._step_windows

*function*

```python
def _step_windows(windows, dt)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L114-L127)

## particula.experimental_design.prediction._validate_response

*function*

```python
def _validate_response(name, unit, fields, operation)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L22-L33)

## particula.experimental_design.prediction.equilibrium_ccn_response

*function*

```python
def equilibrium_ccn_response(name, config, *, box=0, saturation_index=0)
```

Sample equilibrium activated number density [m^-3] at one setting.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L76-L88)

## particula.experimental_design.prediction.extinction_response

*function*

```python
def extinction_response(name, config, *, box=0, wavelength_index=0)
```

Sample population extinction [m^-1] through the live optical observer.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L91-L111)

## particula.experimental_design.prediction.predict

*function*

```python
def predict(state, process, schedule, responses, *, time_step, device='numpy', seed=0)
```

Advance a detached realization and predict exposure-mean signals.

Use simulation-relative seconds for schedule (point times or start/end
pairs). All endpoints must lie on the fixed timestep. Finite exposures
use the composite trapezoidal rule over every enclosed step. Refine the
timestep to check convergence. An instrument with a nonlinear response
is evaluated before time averaging. Simulation physics and supported
particle representations are those of the selected runnable and backend.
Use 'numpy' for native CPU, 'cpu' for Warp CPU or 'cuda:0' for CUDA.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L169-L216)
