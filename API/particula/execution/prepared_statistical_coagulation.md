# particula.execution.prepared_statistical_coagulation

*module*

Prepare and restart the weighted, device-resident coagulation sampler.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L1-L1)

## particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation

*class*

```python
class PreparedStatisticalCoagulation(StatisticalSession)
```

Bases: `particula.execution._statistical_session.StatisticalSession`

Advance a collision process on a resident statistical population.

Construct through Coagulation.prepare(). Pair rates and candidate collisions
use the selected Warp device. Control scalars synchronize each outer step.
snapshot() downloads a fitted population, while checkpoint() also saves the
exact slot order and random counters needed to continue a collision race.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L90-L350)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation._device_pressure

*attribute* · *instance attribute*

```python
_device_pressure = wp.array(self._environment.pressure, dtype=wp.float64, device=self.device.native)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L130-L134)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation._device_temperature

*attribute* · *instance attribute*

```python
_device_temperature = wp.array(self._environment.temperature, dtype=wp.float64, device=self.device.native)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L125-L129)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation._diagnostics

*attribute* · *instance attribute*

```python
_diagnostics = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L124-L124)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation._physics

*attribute* · *instance attribute*

```python
_physics = dict(mechanism_config=_get_coagulation_mechanism(plan), turbulent_dissipation=plan.values.get('turbulent_dissipation', 0.0), fluid_density=plan.values.get('fluid_density', 1.2), settling_density='mean' if plan.values.get('mean_sedimentation_density') else 0.0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L115-L122)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation._plan

*attribute* · *instance attribute*

```python
_plan = plan
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L114-L114)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation._policy

*attribute* · *instance attribute*

```python
_policy = policy
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L123-L123)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation._carrier

*attribute* · *instance attribute*

```python
_carrier: Any = carrier
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L89-L89)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation._completed_steps

*attribute* · *instance attribute*

```python
_completed_steps = completed_steps
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L93-L93)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation._device

*attribute* · *instance attribute*

```python
_device = Device(Backend.WARP, wp.get_device(carrier.device).alias)
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L90-L90)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation._lock

*attribute* · *instance attribute*

```python
_lock = RLock()
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L88-L88)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.closed

*property*

```python
closed
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Return whether the device sampler has been released.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L125-L127)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.completed_steps

*property*

```python
completed_steps
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Return the number of committed outer steps.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L110-L112)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.current_time

*property*

```python
current_time
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Return absolute time at the last committed step [s].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L120-L122)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.device

*property*

```python
device
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Return the explicit Warp target.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L100-L102)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.gas_names

*property*

```python
gas_names
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Return gas species names in concentration-array order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L130-L132)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.simulated_time

*property*

```python
simulated_time
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Return the elapsed time covered by committed steps [s].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L115-L117)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.time_step

*property*

```python
time_step
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Return the duration of a complete step [s].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L105-L107)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.__init__

*method*

```python
def __init__(carrier, plan, gas, environment, time_step, initial_time, completed_steps, policy)
```

Bind the sampler to detached forcing and a physical clock.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L99-L142)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.checkpoint

*method*

```python
def checkpoint()
```

Download exact ledger arrays at a committed step for restart.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L327-L350)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.close

*method*

```python
def close()
```

Release resident carrier and forcing arrays without downloads.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L307-L312)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.coagulation_diagnostics

*method*

```python
def coagulation_diagnostics()
```

Return per-box events and accepted durations [s] for the last step.

A newly prepared or resumed owner has no local step history.
Values cover the full outer step, including all accepted subcycles.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L314-L325)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L144-L226)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.step

*method*

```python
def step()
```

Commit one outer step across all boxes and adaptive passes.

Subdivision uses the largest proposal rate across boxes and targets
half the applicable work limits in expectation. A realized overflow or
exhausted policy discards the outer candidate, including its RNG draws.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L228-L290)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.update_environment

*method*

```python
def update_environment(temperature=None, pressure=None, saturation_ratio=None)
```

Set temperature [K], pressure [Pa] or saturation ratio [1].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L292-L305)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.__enter__

*method*

```python
def __enter__()
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Return the open owner for a bounded simulation scope.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L213-L216)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.__exit__

*method*

```python
def __exit__(*_exc)
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Release the resident sampler at scope exit.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L218-L220)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation._require_active

*method*

```python
def _require_active()
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Reject access after the resident sampler has been released.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L134-L137)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation._snapshot_gas

*method*

```python
def _snapshot_gas()
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Return detached gas forcing in full species order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L204-L206)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.run

*method*

```python
def run(steps)
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Advance a nonnegative integer number of complete steps.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L139-L150)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.snapshot

*method*

```python
def snapshot()
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Download a detached population, gas and environment.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L158-L166)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.synchronize

*method*

```python
def synchronize()
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Wait for the selected Warp device at an observation boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L152-L156)

### particula.execution.prepared_statistical_coagulation.PreparedStatisticalCoagulation.update_gas

*method*

```python
def update_gas(concentration)
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Set detached full-gas concentrations [kg/m³] in gas_names order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L195-L202)

## particula.execution.prepared_statistical_coagulation._get_plan

*function*

```python
def _get_plan(process)
```

Freeze the native pair law and the weighted sampler's work limits.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L28-L60)

## particula.execution.prepared_statistical_coagulation._get_policy

*function*

```python
def _get_policy(policy)
```

Require a bounded native subcycling policy or the fixed-step default.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L83-L87)

## particula.execution.prepared_statistical_coagulation._seed_population

*function*

```python
def _seed_population(particles, root_seed, box_ids, namespace='coagulation')
```

Initialize fresh per-box streams on a detached statistical population.

**Parameters**

- `particles` — Native fitted source, including physical box identities.
- `root_seed` — Unsigned 32-bit seed for this fresh simulation.
- `box_ids` — Optional unique UTF-8 logical identities in lane order.
- `namespace` (default: `'coagulation'`) — Process name for independent keyed streams.

**Returns**

- Detached population and unsigned stream keys in physical box order.
- Logical keys survive lane reordering and do not alter physical IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L63-L80)

## particula.execution.prepared_statistical_coagulation._validate_sampler_options

*function*

```python
def _validate_sampler_options(options, process, policy)
```

Match legacy and grouped device ledgers to the frozen process.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L416-L437)

## particula.execution.prepared_statistical_coagulation.resume_statistical_coagulation

*function*

```python
def resume_statistical_coagulation(processes, saved, backend, device, registry, retry_subcycling)
```

Restore the exact ledger, random counters, pair law and clock.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L440-L492)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_coagulation.py#L353-L413)
