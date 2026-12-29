# particula.experimental_design.uncertainty

*module*

Propagate physical and instrument uncertainty in simulated campaigns.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L1-L1)

## particula.experimental_design.uncertainty.InstrumentUncertainty

*class*

```python
class InstrumentUncertainty
```

Model a named set of channels in the units of their predictions.

Covariances are additive, in products of channel units. Reading errors
vary per exposure, run offsets are shared across its exposures, and
campaign offsets persist across runs with the same campaign identity.
campaign_gain_cov is fractional gain covariance applied before counting.
counts_per_unit converts signals to expected counts, per channel or per
exposure and channel. Zero disables counting for that entry.
resolution is the rounding increment in output units (zero disables).
detection_limit censors values strictly below threshold after digitization.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L46-L156)

### particula.experimental_design.uncertainty.InstrumentUncertainty._counts

*attribute* · *instance attribute*

```python
_counts = self._count_factors(counts_per_unit)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L84-L84)

### particula.experimental_design.uncertainty.InstrumentUncertainty._factors

*attribute* · *instance attribute*

```python
_factors = tuple((covariance_factor(cov, len(self.names)) for cov in (campaign_cov, run_cov, reading_cov)))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L79-L82)

### particula.experimental_design.uncertainty.InstrumentUncertainty._gain

*attribute* · *instance attribute*

```python
_gain = covariance_factor(campaign_gain_cov, len(self.names))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L83-L83)

### particula.experimental_design.uncertainty.InstrumentUncertainty._limit

*attribute* · *instance attribute*

```python
_limit = _vector(detection_limit, len(self.names), -np.inf)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L86-L86)

### particula.experimental_design.uncertainty.InstrumentUncertainty._resolution

*attribute* · *instance attribute*

```python
_resolution = _vector(resolution, len(self.names), 0.0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L85-L85)

### particula.experimental_design.uncertainty.InstrumentUncertainty.names

*attribute* · *instance attribute*

```python
names = tuple(names)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L72-L72)

### particula.experimental_design.uncertainty.InstrumentUncertainty.__init__

*method*

```python
def __init__(names, *, reading_cov=None, run_cov=None, campaign_cov=None, campaign_gain_cov=None, counts_per_unit=None, resolution=None, detection_limit=None)
```

Validate and factor the covariances once per instrument design.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L59-L90)

### particula.experimental_design.uncertainty.InstrumentUncertainty._count_factors

*method*

```python
def _count_factors(factors)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L92-L104)

### particula.experimental_design.uncertainty.InstrumentUncertainty.observe

*method*

```python
def observe(expected, *, seed, campaign_id=0, run_id=0)
```

Draw a run independently of batch size and traversal order.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L106-L156)

## particula.experimental_design.uncertainty.SimulatedExperiment

*class* · *dataclass*

```python
class SimulatedExperiment
```

Pair the noiseless forecast with measured values and detection flags.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L159-L167)

### particula.experimental_design.uncertainty.SimulatedExperiment.campaign_id

*attribute* · *instance attribute*

```python
campaign_id: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L166-L166)

### particula.experimental_design.uncertainty.SimulatedExperiment.censored

*attribute* · *instance attribute*

```python
censored: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L165-L165)

### particula.experimental_design.uncertainty.SimulatedExperiment.expected

*attribute* · *instance attribute*

```python
expected: Signals
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L163-L163)

### particula.experimental_design.uncertainty.SimulatedExperiment.observed

*attribute* · *instance attribute*

```python
observed: Signals
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L164-L164)

### particula.experimental_design.uncertainty.SimulatedExperiment.run_id

*attribute* · *instance attribute*

```python
run_id: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L167-L167)

### particula.experimental_design.uncertainty.SimulatedExperiment.__init__

*method*

```python
def __init__(expected: Signals, observed: Signals, censored: np.ndarray, campaign_id: int, run_id: int) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L0-L0)

## particula.experimental_design.uncertainty._identity

*function*

```python
def _identity(value, key)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L18-L25)

## particula.experimental_design.uncertainty._stream

*function*

```python
def _stream(seed, *ids)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L28-L29)

## particula.experimental_design.uncertainty._vector

*function*

```python
def _vector(value, width, default)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L32-L43)

## particula.experimental_design.uncertainty.simulate_experiment

*function*

```python
def simulate_experiment(state, process, schedule, responses, instrument, *, time_step, seed, campaign_id=0, run_id=0, realize=None, device='numpy')
```

Simulate a single independent run within a reproducible campaign.

realize(detached_state, detached_process, rng) returns a state/process pair,
for example after drawing initial size and a kinetic coefficient. Each run
has separate streams for these inputs, process dynamics, and instrument
noise. Repeating (seed, campaign_id, run_id) replays it in any batch order.

On NumPy, a fresh run starts statistical particle draws at counter zero
on a detached copy of the realized state. Direct NumPy predict calls
retain the supplied particle streams. Use CPUSimulation.resume for exact
continuation of a checkpoint.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L170-L232)
