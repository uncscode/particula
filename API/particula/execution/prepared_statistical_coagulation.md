# particula.execution.prepared_statistical_coagulation

*module*

Prepare and restart the weighted, device-resident coagulation sampler.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L1-L1)

## particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation

*class*

```python
class PreparedStatisticalCoagulation
```

Advance a collision process on a resident statistical population.

Construct through Coagulation.prepare(). Pair rates and candidate collisions
use the selected Warp device. Control scalars synchronize each outer step.
snapshot() downloads a fitted population, while checkpoint() also saves the
exact slot order and random counters needed to continue a collision race.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L135-L483)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation._carrier

*attribute* · *instance attribute*

```python
_carrier = carrier
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L157-L157)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation._completed_steps

*attribute* · *instance attribute*

```python
_completed_steps = completed_steps
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L171-L171)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation._device

*attribute* · *instance attribute*

```python
_device = Device(Backend.WARP, wp.get_device(carrier.device).alias)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L158-L158)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation._diagnostics

*attribute* · *instance attribute*

```python
_diagnostics = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L172-L172)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation._lock

*attribute* · *instance attribute*

```python
_lock = RLock()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L156-L156)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation._physics

*attribute* · *instance attribute*

```python
_physics = dict(mechanism_config=_get_coagulation_mechanism(plan), turbulent_dissipation=plan.values.get('turbulent_dissipation', 0.0), fluid_density=plan.values.get('fluid_density', 1.2), settling_density='mean' if plan.values.get('mean_sedimentation_density') else 0.0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L160-L167)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation._plan

*attribute* · *instance attribute*

```python
_plan = plan
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L159-L159)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation._policy

*attribute* · *instance attribute*

```python
_policy = policy
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L168-L168)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.closed

*property*

```python
closed
```

Return whether the device sampler has been released.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L290-L292)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.completed_steps

*property*

```python
completed_steps
```

Return the number of committed outer steps.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L275-L277)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.current_time

*property*

```python
current_time
```

Return absolute time at the last committed step [s].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L285-L287)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.device

*property*

```python
device
```

Return the explicit Warp target.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L265-L267)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.gas_names

*property*

```python
gas_names
```

Return gas species names in concentration-array order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L295-L297)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.simulated_time

*property*

```python
simulated_time
```

Return the elapsed time covered by committed steps [s].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L280-L282)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.time_step

*property*

```python
time_step
```

Return the duration of a complete step [s].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L270-L272)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.__enter__

*method*

```python
def __enter__()
```

Return the open owner for a bounded simulation scope.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L476-L479)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.__exit__

*method*

```python
def __exit__(*_exc)
```

Release the resident sampler at scope exit.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L481-L483)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.__init__

*method*

```python
def __init__(carrier, plan, gas, environment, time_step, initial_time, completed_steps, policy)
```

Bind the sampler to detached forcing and a physical clock.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L144-L180)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation._require_active

*method*

```python
def _require_active()
```

Reject access after the resident sampler has been released.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L299-L302)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.checkpoint

*method*

```python
def checkpoint()
```

Download exact ledger arrays at a committed step for restart.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L446-L469)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.close

*method*

```python
def close()
```

Release the owned device arrays without downloading a snapshot.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L471-L474)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.coagulation_diagnostics

*method*

```python
def coagulation_diagnostics()
```

Return per-box events and accepted durations [s] for the last step.

A newly prepared or resumed owner has no local step history.
Values cover the full outer step, including all accepted subcycles.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L381-L392)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.prepare

*method* · *classmethod*

```python
def prepare(process, aerosol, device, time_step, initial_time, root_seed, logical_box_ids, policy, work_config, reduction)
```

Validate and upload a fresh, detached collision population.

**Parameters**

- `process` — Native coagulation runnable with its statistical limits.
- `aerosol` — Initial fitted population, full gas and environment.
- `device` — Explicit Particula Warp device.
- `time_step` — Outer interval in seconds, including zero.
- `initial_time` — Absolute time origin in seconds.
- `root_seed` — Unsigned seed for fresh streams.
- `logical_box_ids` — Stable stream identities in physical lane order.
- `policy` — Optional bounded subcycling configuration.
- `work_config` — Ordinary resolved work policy, incompatible here.
- `reduction` — Condensation reduction setting; must be auto.

**Returns**

- An owner with detached forcing and resident collision cohorts.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L182-L262)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.run

*method*

```python
def run(steps)
```

Advance a nonnegative integer number of complete steps.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L368-L379)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.snapshot

*method*

```python
def snapshot()
```

Download a detached population, gas and environment.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L400-L408)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.step

*method*

```python
def step()
```

Commit one outer step across all boxes and adaptive passes.

Subdivision uses the largest proposal rate across boxes and targets
half the applicable work limits in expectation. A realized overflow or
exhausted policy discards the outer candidate, including its RNG draws.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L304-L366)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.synchronize

*method*

```python
def synchronize()
```

Wait for the selected Warp device at an observation boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L394-L398)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.update_environment

*method*

```python
def update_environment(temperature=None, pressure=None, saturation_ratio=None)
```

Set temperature [K], pressure [Pa] or saturation ratio [1].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L410-L435)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.update_gas

*method*

```python
def update_gas(concentration)
```

Set detached full-gas concentrations [kg/m³] in gas_names order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L437-L444)

## particula.execution.prepared_statistical_coagulation._get_plan

*function*

```python
def _get_plan(process)
```

Freeze the native pair law and the weighted sampler's work limits.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L34-L58)

## particula.execution.prepared_statistical_coagulation._get_policy

*function*

```python
def _get_policy(policy)
```

Require a bounded native subcycling policy or the fixed-step default.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L128-L132)

## particula.execution.prepared_statistical_coagulation._seed_population

*function*

```python
def _seed_population(particles, root_seed, box_ids)
```

Initialize fresh per-box streams on a detached statistical population.

**Parameters**

- `particles` — Native fitted source, including physical box identities.
- `root_seed` — Unsigned 32-bit seed for this fresh simulation.
- `box_ids` — Optional unique UTF-8 logical identities in lane order.

**Returns**

- Detached population and unsigned stream keys in physical box order.
- Logical keys survive lane reordering and do not alter physical IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L94-L125)

## particula.execution.prepared_statistical_coagulation._validate_forcing

*function*

```python
def _validate_forcing(gas, environment, n_boxes)
```

Check forcing shapes, dtypes and physical bounds before upload.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L61-L91)

## particula.execution.prepared_statistical_coagulation.resume_statistical_coagulation

*function*

```python
def resume_statistical_coagulation(processes, saved, backend, device, registry, retry_subcycling)
```

Restore the exact ledger, random counters, pair law and clock.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L559-L611)

## particula.execution.prepared_statistical_coagulation.validate_checkpoint

*function*

```python
def validate_checkpoint(saved)
```

Validate statistical restart metadata and arrays on the host.

**Parameters**

- `saved` — Exact checkpoint of a committed statistical collision step.

**Returns**

- Validated cohort arrays and optional subcycling policy. Exact device
- identity and current runnable compatibility are tested at resume.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L486-L556)
