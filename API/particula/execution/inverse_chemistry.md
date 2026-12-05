# particula.execution.inverse_chemistry

*module*

Differentiate a fixed SiMBA network through deterministic chamber growth.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L1-L1)

## particula.execution.inverse_chemistry.ChamberReplay

*class*

```python
class ChamberReplay
```

Reusable chamber trajectory, observation schedule and Gaussian loss.

Construction binds species and allocates device buffers once. Controls,
observations and channel calibration use the units of `simulate_chamber`.
A replay instance owns mutable scratch space and serves one fit at a time.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L343-L586)

### particula.execution.inverse_chemistry.ChamberReplay.bad

*attribute* · *instance attribute*

```python
bad = bad
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L524-L524)

### particula.execution.inverse_chemistry.ChamberReplay.constant

*attribute* · *instance attribute*

```python
constant = 0.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L501-L501)

### particula.execution.inverse_chemistry.ChamberReplay.controls

*attribute* · *instance attribute*

```python
controls = params
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L526-L526)

### particula.execution.inverse_chemistry.ChamberReplay.device

*attribute* · *instance attribute*

```python
device = wp.get_device(device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L525-L525)

### particula.execution.inverse_chemistry.ChamberReplay.download

*attribute* · *instance attribute*

```python
download = program.download
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L529-L529)

### particula.execution.inverse_chemistry.ChamberReplay.gas_ids

*attribute* · *instance attribute*

```python
gas_ids = gas_ids
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L528-L528)

### particula.execution.inverse_chemistry.ChamberReplay.gradient

*attribute* · *instance attribute*

```python
gradient = gradient
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L532-L532)

### particula.execution.inverse_chemistry.ChamberReplay.loss

*attribute* · *instance attribute*

```python
loss = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L500-L500)

### particula.execution.inverse_chemistry.ChamberReplay.names

*attribute* · *instance attribute*

```python
names = names
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L527-L527)

### particula.execution.inverse_chemistry.ChamberReplay.operations

*attribute* · *instance attribute*

```python
operations = program.operations
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L391-L391)

### particula.execution.inverse_chemistry.ChamberReplay.prediction

*attribute* · *instance attribute*

```python
prediction = empty((len(times), len(selection)))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L433-L433)

### particula.execution.inverse_chemistry.ChamberReplay.state

*attribute* · *instance attribute*

```python
state = state
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L531-L531)

### particula.execution.inverse_chemistry.ChamberReplay.traffic

*attribute* · *instance attribute*

```python
traffic = program.traffic
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L530-L530)

### particula.execution.inverse_chemistry.ChamberReplay.trainable_arrays

*attribute* · *instance attribute*

```python
trainable_arrays = tuple({id(a): a for (_, _, args) in self.operations for a in args if isinstance(a, wp.array) and a.grad is not None}.values())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L533-L540)

### particula.execution.inverse_chemistry.ChamberReplay.__init__

*method*

```python
def __init__(chamber, times, *, dose, rates, saturation, seed, max_step, device, observations=None, gradient=False, responses=(), channels=None, exposure_starts=None, purge=None, calibration=(), _stream=False)
```

Bind kernels, covariance and the exposure grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L351-L540)

### particula.execution.inverse_chemistry.ChamberReplay.result

*method*

```python
def result(gradient=False)
```

Download diagnostics after the requested trajectory has completed.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L561-L586)

### particula.execution.inverse_chemistry.ChamberReplay.run

*method*

```python
def run(gradient=False)
```

Evaluate the replay, keeping all intermediate arrays on device.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L542-L559)

## particula.execution.inverse_chemistry.SeededChamber

*class* · *dataclass*

```python
class SeededChamber
```

Fixed chemistry, seed composition, instrument and chamber conditions.

Densities (kg/m³) and initial seed volume fractions are keyed by particle
species. Gas and particle species require declared molar masses. A flat
interface, ideal activities and unit accommodation define vapor exchange.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L28-L45)

### particula.execution.inverse_chemistry.SeededChamber.cohorts

*attribute* · *instance attribute*

```python
cohorts: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L45-L45)

### particula.execution.inverse_chemistry.SeededChamber.density

*attribute* · *instance attribute*

```python
density: dict[str, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L38-L38)

### particula.execution.inverse_chemistry.SeededChamber.edges_m

*attribute* · *instance attribute*

```python
edges_m: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L43-L43)

### particula.execution.inverse_chemistry.SeededChamber.exchange

*attribute* · *instance attribute*

```python
exchange: tuple[VaporExchange, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L40-L40)

### particula.execution.inverse_chemistry.SeededChamber.log_response_width

*attribute* · *instance attribute*

```python
log_response_width: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L44-L44)

### particula.execution.inverse_chemistry.SeededChamber.measured_gases

*attribute* · *instance attribute*

```python
measured_gases: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L42-L42)

### particula.execution.inverse_chemistry.SeededChamber.mechanism

*attribute* · *instance attribute*

```python
mechanism: ReactionMechanism
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L37-L37)

### particula.execution.inverse_chemistry.SeededChamber.organic

*attribute* · *instance attribute*

```python
organic: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L41-L41)

### particula.execution.inverse_chemistry.SeededChamber.seed_fractions

*attribute* · *instance attribute*

```python
seed_fractions: dict[str, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L39-L39)

### particula.execution.inverse_chemistry.SeededChamber.__init__

*method*

```python
def __init__(mechanism: ReactionMechanism, density: dict[str, float], seed_fractions: dict[str, float], exchange: tuple[VaporExchange, ...], organic: tuple[str, ...], measured_gases: tuple[str, ...], edges_m: tuple[float, ...], log_response_width: float, cohorts: int) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L0-L0)

## particula.execution.inverse_chemistry.Trajectory

*class* · *dataclass*

```python
class Trajectory
```

Predictions, final inventories, loss and optional derivatives.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L48-L58)

### particula.execution.inverse_chemistry.Trajectory.channels

*attribute* · *class attribute* · *instance attribute*

```python
channels: tuple[tuple[str, str], ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L58-L58)

### particula.execution.inverse_chemistry.Trajectory.final_state

*attribute* · *instance attribute*

```python
final_state: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L53-L53)

### particula.execution.inverse_chemistry.Trajectory.gradients

*attribute* · *instance attribute*

```python
gradients: dict[str, np.ndarray]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L56-L56)

### particula.execution.inverse_chemistry.Trajectory.loss

*attribute* · *instance attribute*

```python
loss: float | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L55-L55)

### particula.execution.inverse_chemistry.Trajectory.predictions

*attribute* · *instance attribute*

```python
predictions: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L52-L52)

### particula.execution.inverse_chemistry.Trajectory.species

*attribute* · *instance attribute*

```python
species: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L54-L54)

### particula.execution.inverse_chemistry.Trajectory.transfer_bytes

*attribute* · *instance attribute*

```python
transfer_bytes: dict[str, int]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L57-L57)

### particula.execution.inverse_chemistry.Trajectory.__init__

*method*

```python
def __init__(predictions: np.ndarray, final_state: np.ndarray, species: tuple[str, ...], loss: float | None, gradients: dict[str, np.ndarray], transfer_bytes: dict[str, int], channels: tuple[tuple[str, str], ...] = ()) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L0-L0)

## particula.execution.inverse_chemistry.VaporExchange

*class* · *dataclass*

```python
class VaporExchange
```

Paired phases of one compound and its constant transport properties.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L18-L25)

### particula.execution.inverse_chemistry.VaporExchange.diffusivity_m2_s

*attribute* · *instance attribute*

```python
diffusivity_m2_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L24-L24)

### particula.execution.inverse_chemistry.VaporExchange.gas

*attribute* · *instance attribute*

```python
gas: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L22-L22)

### particula.execution.inverse_chemistry.VaporExchange.mean_free_path_m

*attribute* · *instance attribute*

```python
mean_free_path_m: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L25-L25)

### particula.execution.inverse_chemistry.VaporExchange.particle

*attribute* · *instance attribute*

```python
particle: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L23-L23)

### particula.execution.inverse_chemistry.VaporExchange.__init__

*method*

```python
def __init__(gas: str, particle: str, diffusivity_m2_s: float, mean_free_path_m: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L0-L0)

## particula.execution.inverse_chemistry._DeviceProgram

*class*

```python
class _DeviceProgram
```

Bind static data and either queue replay launches or stream one solve.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L248-L276)

### particula.execution.inverse_chemistry._DeviceProgram.device

*attribute* · *instance attribute*

```python
device = device
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L252-L252)

### particula.execution.inverse_chemistry._DeviceProgram.gradient

*attribute* · *instance attribute*

```python
gradient = gradient
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L253-L253)

### particula.execution.inverse_chemistry._DeviceProgram.operations

*attribute* · *instance attribute*

```python
operations = []
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L255-L255)

### particula.execution.inverse_chemistry._DeviceProgram.stream

*attribute* · *instance attribute*

```python
stream = stream
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L254-L254)

### particula.execution.inverse_chemistry._DeviceProgram.__init__

*method*

```python
def __init__(device, gradient, stream)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L251-L256)

### particula.execution.inverse_chemistry._DeviceProgram.empty

*method*

```python
def empty(shape)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L264-L270)

### particula.execution.inverse_chemistry._DeviceProgram.floats

*method*

```python
def floats(values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L258-L259)

### particula.execution.inverse_chemistry._DeviceProgram.ints

*method*

```python
def ints(values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L261-L262)

### particula.execution.inverse_chemistry._DeviceProgram.run

*method*

```python
def run(kernel, dim, args)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L272-L276)

## particula.execution.inverse_chemistry._bind_responses

*function*

```python
def _bind_responses(responses, names, calibration, ints, empty, run)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L229-L245)

## particula.execution.inverse_chemistry._chamber_steps

*function*

```python
def _chamber_steps(program, chamber, names, kinetics, mv, params, shape, bad)
```

Bind the reusable physical state and midpoint stage kernels.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L279-L340)

## particula.execution.inverse_chemistry._compile

*function*

```python
def _compile(chamber)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L74-L121)

## particula.execution.inverse_chemistry._measurement_grid

*function*

```python
def _measurement_grid(chamber, times, max_step, observations, gradient, seed)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L155-L184)

## particula.execution.inverse_chemistry._response_controls

*function*

```python
def _response_controls(responses, calibration, gradient)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L209-L226)

## particula.execution.inverse_chemistry._transfers

*function*

```python
def _transfers(device)
```

Count explicit input and output tensor bytes for a CUDA replay.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L187-L206)

## particula.execution.inverse_chemistry._validate_exchange

*function*

```python
def _validate_exchange(chamber, gases, particles, masses, composition)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L124-L152)

## particula.execution.inverse_chemistry._vector

*function*

```python
def _vector(values, length, label)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L61-L71)

## particula.execution.inverse_chemistry.simulate_chamber

*function*

```python
def simulate_chamber(chamber: SeededChamber, times, *, dose, rates, saturation, seed, max_step, device, observations: ObservationSeries | None = None, gradient=False, responses=(), channels=None, exposure_starts=None, purge=None, calibration=()) -> Trajectory
```

Integrate a seeded chamber and evaluate named response kernels.

Dose is mol/m³ air in sorted gas-species order. Rates follow mechanism
order and saturation (mol/m³) follows exchange order. Seed controls are
number/m³, median diameter (m), geometric SD, and wall loss at 100 nm
(1/s). Times and maximum step are seconds. Default output is measured gas
and suspended organic mass (kg/m³), then number/m³ per size bin including
tails. Pass ordered (name, unit) pairs to select or reorder channels.
NaN observations mask individual readings. Exposure starts broadcast over
time × channel. GasPurge accumulates removed moles in the gas row's second
species block. External ChamberResponse kernels run on the same Warp tape.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/inverse_chemistry.py#L589-L639)
