# particula.execution.prepared_statistical_source_loss

*module*

Prepared fixed-capacity statistical particle sources and sinks.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L1-L1)

## particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss

*class*

```python
class PreparedStatisticalSourceLoss(StatisticalSession)
```

Bases: `particula.execution._statistical_session.StatisticalSession`

Own one statistical source or sink and its fixed-step simulation clock.

Use Nucleation.prepare(), WallLoss.prepare() or Dilution.prepare().
Source pulses are instantaneous. The most recent operation's extensive
ledger is available through process_diagnostics(). Use checkpoint() to
preserve forcing, slot order and stochastic continuation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L79-L334)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss._device_gas

*attribute* · *instance attribute*

```python
_device_gas = None if plan.family == 'nucleation' else wp.array(self._gas.concentration, dtype=wp.float64, device=self.device.native)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L106-L114)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss._device_pressure

*attribute* · *instance attribute*

```python
_device_pressure = None if plan.family == 'nucleation' else wp.array(self._environment.pressure, dtype=wp.float64, device=self.device.native)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L124-L132)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss._device_temperature

*attribute* · *instance attribute*

```python
_device_temperature = None if plan.family == 'nucleation' else wp.array(self._environment.temperature, dtype=wp.float64, device=self.device.native)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L115-L123)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss._last_ledger

*attribute* · *instance attribute*

```python
_last_ledger = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L105-L105)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss._plan

*attribute* · *instance attribute*

```python
_plan = plan
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L103-L103)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss._process

*attribute* · *instance attribute*

```python
_process = deepcopy(process)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L104-L104)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss._carrier

*attribute* · *instance attribute*

```python
_carrier: Any = carrier
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L89-L89)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss._completed_steps

*attribute* · *instance attribute*

```python
_completed_steps = completed_steps
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L93-L93)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss._device

*attribute* · *instance attribute*

```python
_device = Device(Backend.WARP, wp.get_device(carrier.device).alias)
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L90-L90)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss._lock

*attribute* · *instance attribute*

```python
_lock = RLock()
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L88-L88)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss.closed

*property*

```python
closed
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Return whether the device sampler has been released.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L125-L127)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss.completed_steps

*property*

```python
completed_steps
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Return the number of committed outer steps.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L110-L112)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss.current_time

*property*

```python
current_time
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Return absolute time at the last committed step [s].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L120-L122)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss.device

*property*

```python
device
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Return the explicit Warp target.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L100-L102)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss.gas_names

*property*

```python
gas_names
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Return gas species names in concentration-array order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L130-L132)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss.simulated_time

*property*

```python
simulated_time
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Return the elapsed time covered by committed steps [s].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L115-L117)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss.time_step

*property*

```python
time_step
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Return the duration of a complete step [s].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L105-L107)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss.__init__

*method*

```python
def __init__(carrier, plan, process, gas, environment, time_step, initial_time, completed_steps)
```

Bind detached forcing and process settings to a resident carrier.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L88-L132)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss._snapshot_gas

*method*

```python
def _snapshot_gas()
```

Download current full-gas concentrations at observation time.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L274-L279)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss.checkpoint

*method*

```python
def checkpoint()
```

Save detached state, including committed external pulses.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L318-L334)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss.close

*method*

```python
def close()
```

Release particle and gas arrays without forcing a host download.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L310-L316)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss.emit

*method*

```python
def emit(number, member_mass, *, charge=0, maximum_slot_weight=DEFAULT_MAXIMUM_SLOT_WEIGHT)
```

Add an external pulse on a source owner without advancing the clock.

**Parameters**

- `number` — Physical number added per box, including fractional counts.
- `member_mass` — Species masses per member [kg], water last.
- `charge` (default: `0`) — Elementary charges per emitted member.
- `maximum_slot_weight` (default: `DEFAULT_MAXIMUM_SLOT_WEIGHT`) — Maximum physical members per new slot.

**Returns**

- Detached external-source ledger in absolute per-box units.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L240-L272)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss.prepare

*method* · *classmethod*

```python
def prepare(process, aerosol, device, time_step, initial_time, root_seed, logical_box_ids)
```

Validate and upload a fitted population for a fixed-step process.

**Parameters**

- `process` — Native nucleation, chamber wall loss or dilution law.
- `aerosol` — Fitted particles with full gas and physical environment.
- `device` — Selected Particula Warp device.
- `time_step` — Outer physical interval [s].
- `initial_time` — Absolute simulation clock at admission [s].
- `root_seed` — Fresh unsigned seed for stochastic member survival.
- `logical_box_ids` — Unique logical stream IDs in physical box order.

**Returns**

- A detached owner ready to take its first complete step.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L134-L204)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss.process_diagnostics

*method*

```python
def process_diagnostics()
```

Return this session's last detached source or sink ledger.

A freshly prepared or resumed owner returns None until a step or
external emission commits. A rejected operation retains the previous
observation. Physical inventories and the random continuation belong
to the checkpoint.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L228-L238)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss.step

*method*

```python
def step()
```

Advance all boxes and record the accepted source or sink ledger.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L206-L226)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss.update_environment

*method*

```python
def update_environment(temperature=None, pressure=None, saturation_ratio=None)
```

Set temperature [K], pressure [Pa] or saturation ratio [1].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L295-L308)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss.update_gas

*method*

```python
def update_gas(concentration)
```

Replace full-gas concentrations [kg/m³] at a committed boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L281-L293)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss.__enter__

*method*

```python
def __enter__()
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Return the open owner for a bounded simulation scope.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L213-L216)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss.__exit__

*method*

```python
def __exit__(*_exc)
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Release the resident sampler at scope exit.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L218-L220)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss._require_active

*method*

```python
def _require_active()
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Reject access after the resident sampler has been released.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L134-L137)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss.run

*method*

```python
def run(steps)
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Advance a nonnegative integer number of complete steps.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L139-L150)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss.snapshot

*method*

```python
def snapshot()
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Download a detached population, gas and environment.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L158-L166)

### particula.execution.prepared_statistical_source_loss.PreparedStatisticalSourceLoss.synchronize

*method*

```python
def synchronize()
```

Inherited from: `particula.execution._statistical_session.StatisticalSession`

Wait for the selected Warp device at an observation boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L152-L156)

## particula.execution.prepared_statistical_source_loss._carrier_class

*function*

```python
def _carrier_class(family)
```

Resolve the native Warp carrier for a validated process signature.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L66-L76)

## particula.execution.prepared_statistical_source_loss._source_loss_plan

*function*

```python
def _source_loss_plan(process, gas, n_boxes)
```

Bind source chemistry, geometry or dilution rate and survival policy.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L31-L63)

## particula.execution.prepared_statistical_source_loss.resume_source_loss

*function*

```python
def resume_source_loss(processes, saved, backend, device, registry, subcycling)
```

Restore a source or sink on its original device and process law.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L380-L411)

## particula.execution.prepared_statistical_source_loss.validate_source_loss_checkpoint

*function*

```python
def validate_source_loss_checkpoint(saved)
```

Validate the carrier arrays, process signature and elapsed clocks.

**Parameters**

- `saved` — Detached fixed-step statistical source or loss checkpoint.

**Returns**

- Host continuation arrays, validated before device allocation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_source_loss.py#L337-L377)
