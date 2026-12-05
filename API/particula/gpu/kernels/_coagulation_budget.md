# particula.gpu.kernels._coagulation_budget

*module*

Explicit work admission for equal-count particle-resolved coagulation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_coagulation_budget.py#L1-L1)

## particula.gpu.kernels._coagulation_budget.DEFAULT_MAX_PAIR_LANES

*attribute* · *module attribute*

```python
DEFAULT_MAX_PAIR_LANES = 4096
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_coagulation_budget.py#L9-L9)

## particula.gpu.kernels._coagulation_budget.CoagulationBudgetError

*class*

```python
class CoagulationBudgetError(ValueError)
```

Bases: `ValueError`

An entire coagulation operation was rejected before mutable work.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_coagulation_budget.py#L83-L84)

## particula.gpu.kernels._coagulation_budget.CoagulationWorkConfig

*class* · *dataclass*

```python
class CoagulationWorkConfig
```

Bound execution work independently of the physical population size.

**Attributes**

- `max_pair_lanes` (`int`) — Maximum independent lanes scanning pair ranks per box.
- `max_trials_per_box` (`int`) — Maximum scheduled candidate trials per step.
- `max_collision_buffer_bytes` (`int`) — Maximum collision-output allocation [byte].

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_coagulation_budget.py#L17-L47)

### particula.gpu.kernels._coagulation_budget.CoagulationWorkConfig.max_collision_buffer_bytes

*attribute* · *class attribute* · *instance attribute*

```python
max_collision_buffer_bytes: int = 256 * 1024 * 1024
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_coagulation_budget.py#L28-L28)

### particula.gpu.kernels._coagulation_budget.CoagulationWorkConfig.max_pair_lanes

*attribute* · *class attribute* · *instance attribute*

```python
max_pair_lanes: int = DEFAULT_MAX_PAIR_LANES
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_coagulation_budget.py#L29-L29)

### particula.gpu.kernels._coagulation_budget.CoagulationWorkConfig.max_trials_per_box

*attribute* · *class attribute* · *instance attribute*

```python
max_trials_per_box: int = 65536
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_coagulation_budget.py#L27-L27)

### particula.gpu.kernels._coagulation_budget.CoagulationWorkConfig.__init__

*method*

```python
def __init__(max_trials_per_box: int = 65536, max_collision_buffer_bytes: int = 256 * 1024 * 1024, max_pair_lanes: int = DEFAULT_MAX_PAIR_LANES) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_coagulation_budget.py#L0-L0)

### particula.gpu.kernels._coagulation_budget.CoagulationWorkConfig.__post_init__

*method*

```python
def __post_init__()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_coagulation_budget.py#L31-L47)

## particula.gpu.kernels._coagulation_budget.admit_coagulation_work

*function*

```python
def admit_coagulation_work(counts: wp.array(dtype=wp.int32), indices: wp.array2d(dtype=wp.int32), concentration: wp.array2d(dtype=wp.float64), volume: wp.array(dtype=wp.float64), majorants: wp.array(dtype=wp.float64), time_step: wp.float64, trial_budget: wp.int32, collision_capacity: wp.int32, report: wp.array2d(dtype=wp.float64), failure: wp.array(dtype=wp.int32))
```

Report demand per box and latch rejection before any selector launch.

Report columns are expected trials, conservative trial bound, available
trials, and maximum budget-admissible timestep [s].

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_coagulation_budget.py#L87-L136)

## particula.gpu.kernels._coagulation_budget.initialize_admitted_rng

*function*

```python
def initialize_admitted_rng(rng: wp.array(dtype=wp.uint32), pending: wp.array(dtype=wp.int32), seed: wp.int32, failure: wp.array(dtype=wp.int32))
```

Initialize each stream once after successful admission.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_coagulation_budget.py#L151-L164)

## particula.gpu.kernels._coagulation_budget.pair_reduction_lanes

*function*

```python
def pair_reduction_lanes(slots: int, max_pair_lanes: int) -> int
```

Number of parallel partial maxima allocated per box.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_coagulation_budget.py#L12-L14)

## particula.gpu.kernels._coagulation_budget.raise_budget_error

*function*

```python
def raise_budget_error(report)
```

Observe only compact admission diagnostics, never particle state.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_coagulation_budget.py#L139-L148)

## particula.gpu.kernels._coagulation_budget.validate_coagulation_layout

*function*

```python
def validate_coagulation_layout(boxes: int, slots: int, species: int, max_pair_lanes: int = DEFAULT_MAX_PAIR_LANES) -> None
```

Reject unaddressable native layouts before allocating device scratch.

Warp dimensions and slot indices are signed int32. Pair ranks use int64;
host byte calculations use Python integers so multiplication cannot wrap.
Physical allocation failures remain explicit device allocation errors.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_coagulation_budget.py#L50-L80)
