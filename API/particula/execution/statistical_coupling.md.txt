# particula.execution.statistical_coupling

*module*

Shared process controls and restart data for statistical boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L1-L1)

## particula.execution.statistical_coupling.StatisticalCoupling

*class* · *dataclass*

```python
class StatisticalCoupling
```

End-of-cycle physics for native CPU and prepared statistical runs.

**Attributes**

- `ions` (`StatisticalIonInventory | None`) — Optional free positive, negative and neutral inventories.
- `kinetics` (`StatisticalIonConfig | None`) — Optional kinetic controls. Without kinetics, free pools still undergo dilution and transport.
- `exchange` (`StatisticalExchange | None`) — Optional simultaneous transfer between physical box IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L202-L396)

### particula.execution.statistical_coupling.StatisticalCoupling.exchange

*attribute* · *class attribute* · *instance attribute*

```python
exchange: StatisticalExchange | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L215-L215)

### particula.execution.statistical_coupling.StatisticalCoupling.ions

*attribute* · *class attribute* · *instance attribute*

```python
ions: StatisticalIonInventory | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L213-L213)

### particula.execution.statistical_coupling.StatisticalCoupling.kinetics

*attribute* · *class attribute* · *instance attribute*

```python
kinetics: StatisticalIonConfig | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L214-L214)

### particula.execution.statistical_coupling.StatisticalCoupling.__init__

*method*

```python
def __init__(ions: StatisticalIonInventory | None = None, kinetics: StatisticalIonConfig | None = None, exchange: StatisticalExchange | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L0-L0)

### particula.execution.statistical_coupling.StatisticalCoupling._retain_chemistry_ranks

*method* · *staticmethod*

```python
def _retain_chemistry_ranks(particles, processes)
```

Decode all ranks before an earlier operator can coarsen them.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L290-L301)

### particula.execution.statistical_coupling.StatisticalCoupling.advance

*method*

```python
def advance(state, processes, context, duration, time)
```

Advance a staged aerosol through one ordered split cycle.

Each operator sees the starting particle clocks. The clocks advance
once by the cycle duration, except for gas-only chemistry without
ion kinetics or exchange, which leaves particle clocks unchanged.

**Parameters**

- `state` — Candidate aerosol mutated in place, including particle counts, random counters, gas concentrations and masses.
- `processes` — Ordered processes to apply before ions and exchange.
- `context` — Execution context passed to each process.
- `duration` — Cycle duration in seconds.
- `time` — Absolute cycle start time in seconds.

**Returns**

- A coupling with updated ion pools to publish together with
- the staged aerosol after validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L303-L361)

### particula.execution.statistical_coupling.StatisticalCoupling.identity

*method*

```python
def identity(particles)
```

Freeze physical identities and controls independently of counts.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L273-L288)

### particula.execution.statistical_coupling.StatisticalCoupling.pack

*method*

```python
def pack(state)
```

Detach buffers, random streams, ion pools and forcing for disk.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L363-L372)

### particula.execution.statistical_coupling.StatisticalCoupling.unpack

*method* · *classmethod*

```python
def unpack(saved, identity)
```

Rebind physical pools to the saved box and material identities.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L374-L396)

### particula.execution.statistical_coupling.StatisticalCoupling.validate

*method*

```python
def validate(state, processes, duration, *, refresh_available=False, resuming=False)
```

Validate the complete cycle before execution or restart.

**Parameters**

- `state` — Native aerosol with statistical particles.
- `processes` — Ordered process leaves for one repeating cycle.
- `duration` — Physical step length in seconds.
- `refresh_available` (default: `False`) — Whether the executor will recompute saturation from gas and temperature before consumers run.
- `resuming` (default: `False`) — Restore an accepted CPU cycle whose gas may change before the next nucleation rate evaluation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L217-L271)

## particula.execution.statistical_coupling.StatisticalIonConfig

*class* · *dataclass*

```python
class StatisticalIonConfig
```

Optional LF2013 ion step after the ordered aerosol processes.

**Attributes**

- `production_rate` (`float`) — Ion pairs per cubic metre per second.
- `recombination` (`float`) — Opposite-ion coefficient in m³/s.
- `cleanup` (`bool`) — Export neutral pairs after recombination.
- `omitted` (`str`) — Repulsive-rate policy, reject, lower or upper.
- `max_events` (`int`) — Maximum accepted events in each box per interval.
- `algorithm_mode` (`str`) — Implementation mode: ``"optimized"`` (default, cached per-slot radii and attachment rates with block-cooperative prefix evaluation) or ``"reference"`` (textbook per-event recomputation).

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L170-L199)

### particula.execution.statistical_coupling.StatisticalIonConfig.algorithm_mode

*attribute* · *class attribute* · *instance attribute*

```python
algorithm_mode: str = 'optimized'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L190-L190)

### particula.execution.statistical_coupling.StatisticalIonConfig.cleanup

*attribute* · *class attribute* · *instance attribute*

```python
cleanup: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L187-L187)

### particula.execution.statistical_coupling.StatisticalIonConfig.max_events

*attribute* · *class attribute* · *instance attribute*

```python
max_events: int = 1024
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L189-L189)

### particula.execution.statistical_coupling.StatisticalIonConfig.omitted

*attribute* · *class attribute* · *instance attribute*

```python
omitted: str = 'reject'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L188-L188)

### particula.execution.statistical_coupling.StatisticalIonConfig.production_rate

*attribute* · *class attribute* · *instance attribute*

```python
production_rate: float = 0.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L185-L185)

### particula.execution.statistical_coupling.StatisticalIonConfig.recombination

*attribute* · *class attribute* · *instance attribute*

```python
recombination: float = 1.7e-12
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L186-L186)

### particula.execution.statistical_coupling.StatisticalIonConfig.__init__

*method*

```python
def __init__(production_rate: float = 0.0, recombination: float = 1.7e-12, cleanup: bool = False, omitted: str = 'reject', max_events: int = 1024, algorithm_mode: str = 'optimized') -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L0-L0)

### particula.execution.statistical_coupling.StatisticalIonConfig.__post_init__

*method*

```python
def __post_init__()
```

Validate algorithm_mode immediately at construction.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L192-L199)

## particula.execution.statistical_coupling._advance_clocks

*function*

```python
def _advance_clocks(particles, clocks, duration)
```

Reject a positive physical step lost to overflow or roundoff.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L162-L167)

## particula.execution.statistical_coupling._can_change_precursor

*function*

```python
def _can_change_precursor(process, gas, lane)
```

Check configured gas writes without advancing the saved cycle.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L69-L97)

## particula.execution.statistical_coupling._check_material_writers

*function*

```python
def _check_material_writers(process, ions, particles)
```

Protect attached ion lanes from other material sources and sinks.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L39-L66)

## particula.execution.statistical_coupling._validate_leaf

*function*

```python
def _validate_leaf(process, state, *, previous)
```

Run native admission checks before the first candidate is advanced.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L100-L136)

## particula.execution.statistical_coupling._validate_saturation

*function*

```python
def _validate_saturation(processes, refresh_available)
```

Check all chemistry and source dependencies before splitting a cycle.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_coupling.py#L139-L159)
