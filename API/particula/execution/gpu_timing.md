# particula.execution.gpu_timing

*module*

Measure complete CUDA simulations with fresh state for every trial.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L1-L1)

## particula.execution.gpu_timing.CoagulationTiming

*class* · *dataclass*

```python
class CoagulationTiming(GpuTiming)
```

Bases: `particula.execution.gpu_timing.GpuTiming`

A measured pair-lane cap and condensation mode ready for prepare().

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L160-L173)

### particula.execution.gpu_timing.CoagulationTiming.coagulation_work_config

*attribute* · *instance attribute*

```python
coagulation_work_config: CoagulationWorkConfig
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L164-L164)

### particula.execution.gpu_timing.CoagulationTiming.condensation_reduction

*attribute* · *instance attribute*

```python
condensation_reduction: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L165-L165)

### particula.execution.gpu_timing.CoagulationTiming.configuration

*attribute* · *instance attribute*

```python
configuration: str
```

Inherited from: `particula.execution.gpu_timing.GpuTiming`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L19-L19)

### particula.execution.gpu_timing.CoagulationTiming.samples_s

*attribute* · *instance attribute*

```python
samples_s: tuple[float, ...]
```

Inherited from: `particula.execution.gpu_timing.GpuTiming`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L20-L20)

### particula.execution.gpu_timing.CoagulationTiming.prepare_options

*property*

```python
prepare_options: dict
```

Return the selected execution settings for a new simulation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L168-L173)

### particula.execution.gpu_timing.CoagulationTiming.mean_s

*property*

```python
mean_s: float
```

Inherited from: `particula.execution.gpu_timing.GpuTiming`

Arithmetic mean complete trial duration.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L33-L35)

### particula.execution.gpu_timing.CoagulationTiming.median_s

*property*

```python
median_s: float
```

Inherited from: `particula.execution.gpu_timing.GpuTiming`

Median complete trial duration.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L28-L30)

### particula.execution.gpu_timing.CoagulationTiming.minimum_s

*property*

```python
minimum_s: float
```

Inherited from: `particula.execution.gpu_timing.GpuTiming`

Fastest complete trial, used to rank configurations.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L23-L25)

### particula.execution.gpu_timing.CoagulationTiming.__init__

*method*

```python
def __init__(configuration: str, samples_s: tuple[float, ...], coagulation_work_config: CoagulationWorkConfig, condensation_reduction: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L0-L0)

## particula.execution.gpu_timing.GpuTiming

*class* · *dataclass*

```python
class GpuTiming
```

Wall times in seconds for one validated execution configuration.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L15-L35)

### particula.execution.gpu_timing.GpuTiming.configuration

*attribute* · *instance attribute*

```python
configuration: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L19-L19)

### particula.execution.gpu_timing.GpuTiming.samples_s

*attribute* · *instance attribute*

```python
samples_s: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L20-L20)

### particula.execution.gpu_timing.GpuTiming.mean_s

*property*

```python
mean_s: float
```

Arithmetic mean complete trial duration.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L33-L35)

### particula.execution.gpu_timing.GpuTiming.median_s

*property*

```python
median_s: float
```

Median complete trial duration.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L28-L30)

### particula.execution.gpu_timing.GpuTiming.minimum_s

*property*

```python
minimum_s: float
```

Fastest complete trial, used to rank configurations.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L23-L25)

### particula.execution.gpu_timing.GpuTiming.__init__

*method*

```python
def __init__(configuration: str, samples_s: tuple[float, ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L0-L0)

## particula.execution.gpu_timing._run_prepared

*function*

```python
def _run_prepared(process, aerosol, time_step, steps, device, capture, options)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L94-L104)

## particula.execution.gpu_timing.time_gpu_configurations

*function*

```python
def time_gpu_configurations(cases: Mapping[str, Callable[[], T]], *, validate: Callable[[T], None], device: str = 'cuda:0', repetitions: int = 32, seed: int = 1828) -> tuple[GpuTiming, ...]
```

Rank equivalent simulations by their minimum synchronized wall time.

**Parameters**

- `cases` (`Mapping[str, Callable[[], T]]`) — Named callbacks. Each must build fresh equivalent initial state, run the same physical workload on the selected device, and return the desired output. All work in the callback is timed.
- `validate` (`Callable[[T], None]`) — Check each returned output against the scientific reference outside the timed region. Raise on failure to abort the comparison.
- `device` (`str`) (default: `'cuda:0'`) — CUDA device on which every callback enqueues its work.
- `repetitions` (`int`) (default: `32`) — Positive number of measured trials per configuration. One additional complete trial warms each configuration.
- `seed` (`int`) (default: `1828`) — Seed for shuffling the execution order within each round.

**Returns**

- (`tuple[GpuTiming, ...]`) — Results ordered fastest first. Ties retain the input mapping order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L38-L91)

## particula.execution.gpu_timing.tune_coagulation_work

*function*

```python
def tune_coagulation_work(process, aerosol, *, time_step: float, steps: int, validate, lane_caps: tuple[int, ...] = (4096, 1024, 16384, 65536), coagulation_work_config: CoagulationWorkConfig | None = None, device: str = 'cuda:0', capture: bool = True, repetitions: int = 32, seed: int = 1828, **prepare_options) -> tuple[CoagulationTiming, ...]
```

Rank pair-work splits on a fixed coagulation or coupled workload.

**Parameters**

- `process` — Built-in coagulation runnable or sequence containing it. A sequence containing built-in condensation also tests both of its reductions unless a condensation_reduction is supplied.
- `aerosol` — Initial native aerosol uploaded afresh for each trial.
- `time_step` (`float`) — Fixed outer step [s].
- `steps` (`int`) — Number of outer steps per trial.
- `validate` — Check each detached final aerosol against a reference.
- `lane_caps` (`tuple[int, ...]`) (default: `(4096, 1024, 16384, 65536)`) — Maximum pair-reduction lanes per box to compare. Caps producing identical lane counts at this capacity are tested once.
- `coagulation_work_config` (`CoagulationWorkConfig | None`) (default: `None`) — Shared admission and memory budgets.
- `device` (`str`) (default: `'cuda:0'`) — CUDA device for every trial.
- `capture` (`bool`) (default: `True`) — Include graph capture and replay when true.
- `repetitions` (`int`) (default: `32`) — Number of measured trials per distinct configuration.
- `seed` (`int`) (default: `1828`) — Measurement-order seed. Pass root_seed for simulation randomness.
- `**prepare_options` (default: `{}`) — Shared production options passed to prepare().

**Returns**

- (`CoagulationTiming`) — Timings ordered by minimum complete elapsed time. Apply the winning
- (`...`) — prepare_options alongside the same timestep, seed and other settings.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L176-L284)

## particula.execution.gpu_timing.tune_condensation_reduction

*function*

```python
def tune_condensation_reduction(process, aerosol, *, time_step: float, steps: int, validate, device: str = 'cuda:0', capture: bool = True, repetitions: int = 32, seed: int = 1828, **prepare_options) -> tuple[GpuTiming, ...]
```

Compare serial and chunked summation on a user's prepared simulation.

**Parameters**

- `process` — Runnable or ordered sequence including built-in condensation.
- `aerosol` — Initial host aerosol, uploaded afresh for every run.
- `time_step` (`float`) — Fixed outer step in seconds.
- `steps` (`int`) — Number of outer steps in the production workload.
- `validate` — Check each detached final aerosol against a reference.
- `device` (`str`) (default: `'cuda:0'`) — CUDA device for all trials.
- `capture` (`bool`) (default: `True`) — Include CUDA graph capture and replay when true.
- `repetitions` (`int`) (default: `32`) — Number of measured runs per mode after warm-up.
- `seed` (`int`) (default: `1828`) — Measurement-order seed, independent of the simulation RNG.
- `**prepare_options` (default: `{}`) — Other shared prepare options such as root_seed.

**Returns**

- (`GpuTiming`) — Timings ranked by minimum complete preparation, advance, snapshot
- (`...`) — and close time. Pass the first configuration as condensation_reduction
- (`tuple[GpuTiming, ...]`) — when preparing the production run.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/gpu_timing.py#L107-L157)
