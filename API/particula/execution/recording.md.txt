# particula.execution.recording

*module*

Detached native observations at accepted complete-step physical times.

Recording has no access to process RNG or intermediate trial states. Requested
output times explicitly shorten outer steps; this may alter a numerical or
stochastic trajectory. An unchanged step schedule is required for bitwise
observer-invariance claims. Full particle arrays are opt-in and byte bounded.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L1-L1)

## particula.execution.recording.OBSERVABLES

*attribute* · *module attribute*

```python
OBSERVABLES = {'number_density': ('particles.number_density', 'm^-3', ('box')), 'particle_mass_density': ('particles.species_mass_density', 'kg m^-3', ('box', 'material')), 'gas_concentration': ('gas.concentration', 'kg m^-3', ('box', 'gas')), 'temperature': ('environment.temperature', 'K', ('box')), 'pressure': ('environment.pressure', 'Pa', ('box')), 'volume': ('particles.volume', 'm^3', ('box')), 'particle_masses': ('particles.masses', 'kg', ('box', 'slot', 'material')), 'particle_population': ('particles.population', 'count', ('box', 'slot')), 'particle_concentration': ('particles.concentration', 'population_measure', ('box', 'slot')), 'particle_charge': ('particles.charge', 'elementary_charge', ('box', 'slot'))}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L16-L39)

## particula.execution.recording.Recorder

*class*

```python
class Recorder
```

Collect selected detached observations with explicit storage limits.

metadata retains full gas order, distribution interpretation, material
densities and dimensions. It is analysis provenance, not a restart state.
max_bytes bounds retained numeric observations including times; Python
object overhead is additional. Full slot arrays are opt-in. Volume is always
recorded so population measures remain interpretable.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L68-L239)

### particula.execution.recording.Recorder._bytes

*attribute* · *instance attribute*

```python
_bytes = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L110-L110)

### particula.execution.recording.Recorder._metadata

*attribute* · *instance attribute*

```python
_metadata = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L109-L109)

### particula.execution.recording.Recorder._rows

*attribute* · *instance attribute*

```python
_rows: dict[str, list[np.ndarray]] = {name: [] for name in self.variables}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L106-L108)

### particula.execution.recording.Recorder._times

*attribute* · *instance attribute*

```python
_times: list[float] = []
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L105-L105)

### particula.execution.recording.Recorder.variables

*attribute* · *instance attribute*

```python
variables = tuple(variables)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L90-L90)

### particula.execution.recording.Recorder.last_time

*property*

```python
last_time
```

Return the last observation time or None for an empty history.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L118-L120)

### particula.execution.recording.Recorder.metadata

*property*

```python
metadata
```

Return detached dimensions, units and species provenance.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L113-L115)

### particula.execution.recording.Recorder.__init__

*method*

```python
def __init__(variables=('number_density', 'particle_mass_density', 'gas_concentration'), *, max_records=100000, max_bytes=64 * 1024 * 1024)
```

Validate names and limits without accessing simulation state.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L78-L110)

### particula.execution.recording.Recorder._append

*method*

```python
def _append(time, metadata, row)
```

Append native/reduced values through one atomic boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L201-L230)

### particula.execution.recording.Recorder._get_metadata

*method*

```python
def _get_metadata(state)
```

Check layout and record stable material and physical box order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L149-L199)

### particula.execution.recording.Recorder.arrays

*method*

```python
def arrays()
```

Return detached stacked arrays; time always has units of seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L232-L239)

### particula.execution.recording.Recorder.record

*method*

```python
def record(time, state)
```

Append one accepted native observation; equal-time resume is a no-op.

All metadata, shapes and storage limits validate before append. Layout
changes require a new recorder. Statistical mass densities include
dry materials only. Statistical slots have no persistent identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L122-L147)

## particula.execution.recording._analysis_schedules

*function*

```python
def _analysis_schedules(simulation, start, end, optics, optical_times, optical_initial, ccn, ccn_times, ccn_initial)
```

Bind passive observers and their independent accepted-state schedules.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L257-L293)

## particula.execution.recording._observation_times

*function*

```python
def _observation_times(output_times, end_time)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L242-L254)

## particula.execution.recording._statistical_identity

*function*

```python
def _statistical_identity(particles)
```

Identify ordered dry materials and physical boxes in a history.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L42-L50)

## particula.execution.recording._validate_statistical_observables

*function*

```python
def _validate_statistical_observables(state, variables)
```

Require bulk reads and reject slot histories without stable identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L53-L65)

## particula.execution.recording.run_until

*function*

```python
def run_until(simulation, end_time, *, output_times=(), recorder=None, optics=None, optical_output_times=None, optical_initial=False, ccn=None, ccn_output_times=None, ccn_initial=False)
```

Advance an owner and observe requested times plus final time.

The owner supplies time, step(bound), and detached snapshot(). Each output
is at a complete accepted step. With an OpticalObserver, the default optical
schedule observes every accepted step without taking snapshots. Explicit
optical_output_times may shorten CPU steps to reach those times. Set
optical_initial=True to observe the starting state on the dense schedule.
CCNObserver accepts an independent ccn_output_times grid and ccn_initial.
Fixed prepared owners instead use run_prepared.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/recording.py#L296-L359)
