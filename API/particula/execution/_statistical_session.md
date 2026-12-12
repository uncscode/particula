# particula.execution._statistical_session

*module*

Shared clock, forcing and observation for fitted GPU populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L1-L1)

## particula.execution._statistical_session.StatisticalSession

*class*

```python
class StatisticalSession
```

Common lifetime and forcing operations for an owned Warp carrier.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L75-L220)

### particula.execution._statistical_session.StatisticalSession._carrier

*attribute* · *instance attribute*

```python
_carrier: Any = carrier
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L89-L89)

### particula.execution._statistical_session.StatisticalSession._completed_steps

*attribute* · *instance attribute*

```python
_completed_steps = completed_steps
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L93-L93)

### particula.execution._statistical_session.StatisticalSession._device

*attribute* · *instance attribute*

```python
_device = Device(Backend.WARP, wp.get_device(carrier.device).alias)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L90-L90)

### particula.execution._statistical_session.StatisticalSession._lock

*attribute* · *instance attribute*

```python
_lock = RLock()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L88-L88)

### particula.execution._statistical_session.StatisticalSession.closed

*property*

```python
closed
```

Return whether the device sampler has been released.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L125-L127)

### particula.execution._statistical_session.StatisticalSession.completed_steps

*property*

```python
completed_steps
```

Return the number of committed outer steps.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L110-L112)

### particula.execution._statistical_session.StatisticalSession.current_time

*property*

```python
current_time
```

Return absolute time at the last committed step [s].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L120-L122)

### particula.execution._statistical_session.StatisticalSession.device

*property*

```python
device
```

Return the explicit Warp target.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L100-L102)

### particula.execution._statistical_session.StatisticalSession.gas_names

*property*

```python
gas_names
```

Return gas species names in concentration-array order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L130-L132)

### particula.execution._statistical_session.StatisticalSession.simulated_time

*property*

```python
simulated_time
```

Return the elapsed time covered by committed steps [s].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L115-L117)

### particula.execution._statistical_session.StatisticalSession.time_step

*property*

```python
time_step
```

Return the duration of a complete step [s].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L105-L107)

### particula.execution._statistical_session.StatisticalSession.__enter__

*method*

```python
def __enter__()
```

Return the open owner for a bounded simulation scope.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L213-L216)

### particula.execution._statistical_session.StatisticalSession.__exit__

*method*

```python
def __exit__(*_exc)
```

Release the resident sampler at scope exit.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L218-L220)

### particula.execution._statistical_session.StatisticalSession.__init__

*method*

```python
def __init__(carrier, gas, environment, time_step, initial_time, completed_steps)
```

Bind a resident carrier to detached forcing and a physical clock.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L78-L93)

### particula.execution._statistical_session.StatisticalSession._require_active

*method*

```python
def _require_active()
```

Reject access after the resident sampler has been released.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L134-L137)

### particula.execution._statistical_session.StatisticalSession._snapshot_gas

*method*

```python
def _snapshot_gas()
```

Return detached gas forcing in full species order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L204-L206)

### particula.execution._statistical_session.StatisticalSession.close

*method*

```python
def close()
```

Release the owned device arrays without downloading a snapshot.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L208-L211)

### particula.execution._statistical_session.StatisticalSession.run

*method*

```python
def run(steps)
```

Advance a nonnegative integer number of complete steps.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L139-L150)

### particula.execution._statistical_session.StatisticalSession.snapshot

*method*

```python
def snapshot()
```

Download a detached population, gas and environment.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L158-L166)

### particula.execution._statistical_session.StatisticalSession.step

*method*

```python
def step()
```

Advance one process-specific outer interval.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L95-L97)

### particula.execution._statistical_session.StatisticalSession.synchronize

*method*

```python
def synchronize()
```

Wait for the selected Warp device at an observation boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L152-L156)

### particula.execution._statistical_session.StatisticalSession.update_environment

*method*

```python
def update_environment(temperature=None, pressure=None, saturation_ratio=None)
```

Set temperature [K], pressure [Pa] or saturation ratio [1].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L168-L193)

### particula.execution._statistical_session.StatisticalSession.update_gas

*method*

```python
def update_gas(concentration)
```

Set detached full-gas concentrations [kg/m³] in gas_names order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L195-L202)

## particula.execution._statistical_session._stream_words

*function*

```python
def _stream_words(particles, root_seed, box_ids, namespace)
```

Validate the seed and derive independent words in logical box order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L54-L72)

## particula.execution._statistical_session._validate_forcing

*function*

```python
def _validate_forcing(gas, environment, n_boxes)
```

Check forcing shapes, dtypes and physical bounds before upload.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_statistical_session.py#L21-L51)
