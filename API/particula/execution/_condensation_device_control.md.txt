# particula.execution._condensation_device_control

*module*

GPU-owned adaptive clock, acceptance and step-size control.

The host supplies an observation bound. A native CUDA conditional graph runs
trials to that bound without control readbacks. Float control entries are
h, time, next_step, bound, min_step, max_step, last_error. Integer counters
are accepted, rejected, domain_rejected, failure_code, consecutive_rejections.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_device_control.py#L1-L1)

## particula.execution._condensation_device_control._GAS_SCALE_FLOOR

*attribute* · *module attribute*

```python
_GAS_SCALE_FLOOR = wp.constant(wp.float64(1e-12))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_device_control.py#L24-L24)

## particula.execution._condensation_device_control._MIN_REJECTED_STEP_FACTOR

*attribute* · *module attribute*

```python
_MIN_REJECTED_STEP_FACTOR = wp.constant(wp.float64(0.1))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_device_control.py#L22-L22)

## particula.execution._condensation_device_control._PARTICLE_SCALE_FLOOR

*attribute* · *module attribute*

```python
_PARTICLE_SCALE_FLOOR = wp.constant(wp.float64(1e-30))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_device_control.py#L23-L23)

## particula.execution._condensation_device_control._STEP_SAFETY

*attribute* · *module attribute*

```python
_STEP_SAFETY = wp.constant(wp.float64(0.9))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_device_control.py#L21-L21)

## particula.execution._condensation_device_control.accumulate_invalid

*function*

```python
def accumulate_invalid(current: IntVector, sticky: IntVector)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_device_control.py#L51-L54)

## particula.execution._condensation_device_control.begin_trial

*function*

```python
def begin_trial(control: FloatVector, invalid: IntVector, norm: FloatVector, accepted: IntVector)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_device_control.py#L38-L48)

## particula.execution._condensation_device_control.commit_candidate

*function*

```python
def commit_candidate(state: FloatVector, candidate: FloatVector, accepted: IntVector)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_device_control.py#L115-L121)

## particula.execution._condensation_device_control.decide

*function*

```python
def decide(control: FloatVector, norm: FloatVector, invalid: IntVector, accepted: IntVector, condition: IntVector, counters: IntVector, max_trials: int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_device_control.py#L57-L112)

## particula.execution._condensation_device_control.import_physical

*function*

```python
def import_physical(masses: FloatTensor, gas: FloatMatrix, physical_atol: FloatVector, state: FloatVector, scale: FloatVector, initial_scaled: FloatVector, initial_physical: FloatVector, atol: FloatVector)
```

Reset scaled coordinates at a split boundary without leaving device.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_device_control.py#L140-L172)

## particula.execution._condensation_device_control.reset_clock

*function*

```python
def reset_clock(control: FloatVector, counters: IntVector, time: wp.float64, first_step: wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_device_control.py#L124-L137)

## particula.execution._condensation_device_control.rk_error

*function*

```python
def rk_error(state: FloatVector, candidate: FloatVector, k1: FloatVector, k2: FloatVector, k3: FloatVector, k4: FloatVector, atol: FloatVector, rtol: FloatVector, control: FloatVector, norm: FloatVector)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_device_control.py#L198-L218)

## particula.execution._condensation_device_control.rk_stage

*function*

```python
def rk_stage(state: FloatVector, k1: FloatVector, k2: FloatVector, k3: FloatVector, control: FloatVector, a: wp.float64, b: wp.float64, c: wp.float64, output: FloatVector)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_device_control.py#L175-L195)

## particula.execution._condensation_device_control.ros_rhs

*function*

```python
def ros_rhs(rate: FloatVector, first: FloatVector, second: FloatVector, control: FloatVector, stage: int, rhs: FloatVector)
```

Autonomous ROS3 stage RHS; environment is fixed inside each segment.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_device_control.py#L221-L237)

## particula.execution._condensation_device_control.set_bound

*function*

```python
def set_bound(control: FloatVector, condition: IntVector, counters: IntVector, bound: wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_device_control.py#L27-L35)
