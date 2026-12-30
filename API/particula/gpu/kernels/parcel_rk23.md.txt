# particula.gpu.kernels.parcel_rk23

*module*

Shared adaptive warm-parcel integration and explicit RK3(2) stages.

The independent coordinates are p/p0 and liquid volume / dry volume per
class. At every stage total water and the parcel first law determine vapor
and temperature. Only scalar trial errors cross to the host during integration.
The accepted trajectory uses the selected third-order method on replay.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L1-L1)

## particula.gpu.kernels.parcel_rk23._BATCH_CAPACITY

*attribute* · *module attribute*

```python
_BATCH_CAPACITY = 32
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L40-L40)

## particula.gpu.kernels.parcel_rk23._NATIVE_ADAPTIVE

*attribute* · *module attribute*

```python
_NATIVE_ADAPTIVE = run_adaptive_parcel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L607-L607)

## particula.gpu.kernels.parcel_rk23._Parcel

*class*

```python
class _Parcel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L43-L52)

### particula.gpu.kernels.parcel_rk23._Parcel.dry_mass

*attribute* · *instance attribute*

```python
dry_mass: F
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L50-L50)

### particula.gpu.kernels.parcel_rk23._Parcel.exchange

*attribute* · *instance attribute*

```python
exchange: bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L52-L52)

### particula.gpu.kernels.parcel_rk23._Parcel.height

*attribute* · *instance attribute*

```python
height: F
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L51-L51)

### particula.gpu.kernels.parcel_rk23._Parcel.kappa

*attribute* · *instance attribute*

```python
kappa: F
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L49-L49)

### particula.gpu.kernels.parcel_rk23._Parcel.liquid

*attribute* · *instance attribute*

```python
liquid: F
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L48-L48)

### particula.gpu.kernels.parcel_rk23._Parcel.pressure

*attribute* · *instance attribute*

```python
pressure: F
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L46-L46)

### particula.gpu.kernels.parcel_rk23._Parcel.temperature

*attribute* · *instance attribute*

```python
temperature: F
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L45-L45)

### particula.gpu.kernels.parcel_rk23._Parcel.vapor

*attribute* · *instance attribute*

```python
vapor: F
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L47-L47)

## particula.gpu.kernels.parcel_rk23._ParcelStepper

*class*

```python
class _ParcelStepper
```

Shared physical rates and accepted-step reverse replay.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L277-L378)

### particula.gpu.kernels.parcel_rk23._ParcelStepper._commands

*attribute* · *instance attribute*

```python
_commands = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L281-L281)

### particula.gpu.kernels.parcel_rk23._ParcelStepper.device

*attribute* · *instance attribute*

```python
device = wp.get_device(device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L282-L282)

### particula.gpu.kernels.parcel_rk23._ParcelStepper.dry

*attribute* · *instance attribute*

```python
dry = self.array(initial.dry_radius)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L285-L285)

### particula.gpu.kernels.parcel_rk23._ParcelStepper.initial_state

*attribute* · *instance attribute*

```python
initial_state = self.array(np.r_[1.0, water])
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L290-L290)

### particula.gpu.kernels.parcel_rk23._ParcelStepper.parcel

*attribute* · *instance attribute*

```python
parcel = _Parcel()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L292-L292)

### particula.gpu.kernels.parcel_rk23._ParcelStepper.seed

*attribute* · *instance attribute*

```python
seed = self.array(np.r_[0.0, weights]) if gradient else None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L291-L291)

### particula.gpu.kernels.parcel_rk23._ParcelStepper.speed

*attribute* · *instance attribute*

```python
speed = self.array([speed], grad=gradient)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L284-L284)

### particula.gpu.kernels.parcel_rk23._ParcelStepper.weights

*attribute* · *instance attribute*

```python
weights = self.array(weights)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L288-L288)

### particula.gpu.kernels.parcel_rk23._ParcelStepper.width

*attribute* · *instance attribute*

```python
width = len(wet) + 1
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L283-L283)

### particula.gpu.kernels.parcel_rk23._ParcelStepper.__init__

*method*

```python
def __init__(initial, wet, speed, device, gradient, exchange)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L280-L305)

### particula.gpu.kernels.parcel_rk23._ParcelStepper._launch_direct

*method*

```python
def _launch_direct(kernel, dim, args, out)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L339-L342)

### particula.gpu.kernels.parcel_rk23._ParcelStepper.advance

*method*

```python
def advance(state, t, h, out, work)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L353-L354)

### particula.gpu.kernels.parcel_rk23._ParcelStepper.array

*method*

```python
def array(values, grad=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L307-L308)

### particula.gpu.kernels.parcel_rk23._ParcelStepper.empty

*method*

```python
def empty(shape, grad=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L310-L311)

### particula.gpu.kernels.parcel_rk23._ParcelStepper.launch

*method*

```python
def launch(kernel, dim, args, out)
```

Reuse packed CPU arguments only outside tape recording.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L313-L337)

### particula.gpu.kernels.parcel_rk23._ParcelStepper.rate

*method*

```python
def rate(state, t, derivative, liquid)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L344-L351)

### particula.gpu.kernels.parcel_rk23._ParcelStepper.record_step

*method* · *staticmethod*

```python
def record_step(checkpoints, accepted, start, t, h)
```

Keep one device checkpoint for each block of accepted intervals.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L359-L364)

### particula.gpu.kernels.parcel_rk23._ParcelStepper.reverse

*method*

```python
def reverse(checkpoints)
```

Bound tape storage by replaying at most 32 accepted steps at once.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L366-L378)

### particula.gpu.kernels.parcel_rk23._ParcelStepper.scratch

*method*

```python
def scratch(grad=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L356-L357)

## particula.gpu.kernels.parcel_rk23._RK23Stepper

*class*

```python
class _RK23Stepper(_ParcelStepper)
```

Bases: `particula.gpu.kernels.parcel_rk23._ParcelStepper`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L381-L403)

### particula.gpu.kernels.parcel_rk23._RK23Stepper._commands

*attribute* · *instance attribute*

```python
_commands = {}
```

Inherited from: `particula.gpu.kernels.parcel_rk23._ParcelStepper`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L281-L281)

### particula.gpu.kernels.parcel_rk23._RK23Stepper.device

*attribute* · *instance attribute*

```python
device = wp.get_device(device)
```

Inherited from: `particula.gpu.kernels.parcel_rk23._ParcelStepper`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L282-L282)

### particula.gpu.kernels.parcel_rk23._RK23Stepper.dry

*attribute* · *instance attribute*

```python
dry = self.array(initial.dry_radius)
```

Inherited from: `particula.gpu.kernels.parcel_rk23._ParcelStepper`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L285-L285)

### particula.gpu.kernels.parcel_rk23._RK23Stepper.initial_state

*attribute* · *instance attribute*

```python
initial_state = self.array(np.r_[1.0, water])
```

Inherited from: `particula.gpu.kernels.parcel_rk23._ParcelStepper`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L290-L290)

### particula.gpu.kernels.parcel_rk23._RK23Stepper.parcel

*attribute* · *instance attribute*

```python
parcel = _Parcel()
```

Inherited from: `particula.gpu.kernels.parcel_rk23._ParcelStepper`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L292-L292)

### particula.gpu.kernels.parcel_rk23._RK23Stepper.seed

*attribute* · *instance attribute*

```python
seed = self.array(np.r_[0.0, weights]) if gradient else None
```

Inherited from: `particula.gpu.kernels.parcel_rk23._ParcelStepper`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L291-L291)

### particula.gpu.kernels.parcel_rk23._RK23Stepper.speed

*attribute* · *instance attribute*

```python
speed = self.array([speed], grad=gradient)
```

Inherited from: `particula.gpu.kernels.parcel_rk23._ParcelStepper`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L284-L284)

### particula.gpu.kernels.parcel_rk23._RK23Stepper.weights

*attribute* · *instance attribute*

```python
weights = self.array(weights)
```

Inherited from: `particula.gpu.kernels.parcel_rk23._ParcelStepper`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L288-L288)

### particula.gpu.kernels.parcel_rk23._RK23Stepper.width

*attribute* · *instance attribute*

```python
width = len(wet) + 1
```

Inherited from: `particula.gpu.kernels.parcel_rk23._ParcelStepper`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L283-L283)

### particula.gpu.kernels.parcel_rk23._RK23Stepper.advance

*method*

```python
def advance(state, t, h, out, work, *, reuse_first=False)
```

Write third-order result, retaining distinct stage values for AD.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L382-L397)

### particula.gpu.kernels.parcel_rk23._RK23Stepper.scratch

*method*

```python
def scratch(grad=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L399-L403)

### particula.gpu.kernels.parcel_rk23._RK23Stepper.__init__

*method*

```python
def __init__(initial, wet, speed, device, gradient, exchange)
```

Inherited from: `particula.gpu.kernels.parcel_rk23._ParcelStepper`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L280-L305)

### particula.gpu.kernels.parcel_rk23._RK23Stepper._launch_direct

*method*

```python
def _launch_direct(kernel, dim, args, out)
```

Inherited from: `particula.gpu.kernels.parcel_rk23._ParcelStepper`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L339-L342)

### particula.gpu.kernels.parcel_rk23._RK23Stepper.array

*method*

```python
def array(values, grad=False)
```

Inherited from: `particula.gpu.kernels.parcel_rk23._ParcelStepper`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L307-L308)

### particula.gpu.kernels.parcel_rk23._RK23Stepper.empty

*method*

```python
def empty(shape, grad=False)
```

Inherited from: `particula.gpu.kernels.parcel_rk23._ParcelStepper`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L310-L311)

### particula.gpu.kernels.parcel_rk23._RK23Stepper.launch

*method*

```python
def launch(kernel, dim, args, out)
```

Inherited from: `particula.gpu.kernels.parcel_rk23._ParcelStepper`

Reuse packed CPU arguments only outside tape recording.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L313-L337)

### particula.gpu.kernels.parcel_rk23._RK23Stepper.rate

*method*

```python
def rate(state, t, derivative, liquid)
```

Inherited from: `particula.gpu.kernels.parcel_rk23._ParcelStepper`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L344-L351)

### particula.gpu.kernels.parcel_rk23._RK23Stepper.record_step

*method* · *staticmethod*

```python
def record_step(checkpoints, accepted, start, t, h)
```

Inherited from: `particula.gpu.kernels.parcel_rk23._ParcelStepper`

Keep one device checkpoint for each block of accepted intervals.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L359-L364)

### particula.gpu.kernels.parcel_rk23._RK23Stepper.reverse

*method*

```python
def reverse(checkpoints)
```

Inherited from: `particula.gpu.kernels.parcel_rk23._ParcelStepper`

Bound tape storage by replaying at most 32 accepted steps at once.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L366-L378)

## particula.gpu.kernels.parcel_rk23._RK23Trials

*class*

```python
class _RK23Trials(_TrialBatch)
```

Bases: `particula.gpu.kernels.parcel_rk23._TrialBatch`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L461-L507)

### particula.gpu.kernels.parcel_rk23._RK23Trials.atol

*attribute* · *instance attribute*

```python
atol = solver.array(np.full(solver.width, tolerance * 1e-08))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L465-L465)

### particula.gpu.kernels.parcel_rk23._RK23Trials.k4

*attribute* · *instance attribute*

```python
k4 = solver.empty(solver.width)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L467-L467)

### particula.gpu.kernels.parcel_rk23._RK23Trials.ql

*attribute* · *instance attribute*

```python
ql = solver.empty(1)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L468-L468)

### particula.gpu.kernels.parcel_rk23._RK23Trials.rtol

*attribute* · *instance attribute*

```python
rtol = solver.array(np.full(solver.width, tolerance))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L464-L464)

### particula.gpu.kernels.parcel_rk23._RK23Trials.work

*attribute* · *instance attribute*

```python
work = solver.scratch()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L466-L466)

### particula.gpu.kernels.parcel_rk23._RK23Trials.capacity

*attribute* · *instance attribute*

```python
capacity = _BATCH_CAPACITY
```

Inherited from: `particula.gpu.kernels.parcel_rk23._TrialBatch`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L414-L414)

### particula.gpu.kernels.parcel_rk23._RK23Trials.error_rows

*attribute* · *instance attribute*

```python
error_rows = [self.errors[j] for j in range(self.capacity)]
```

Inherited from: `particula.gpu.kernels.parcel_rk23._TrialBatch`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L419-L419)

### particula.gpu.kernels.parcel_rk23._RK23Trials.errors

*attribute* · *instance attribute*

```python
errors = solver.empty((self.capacity, 1))
```

Inherited from: `particula.gpu.kernels.parcel_rk23._TrialBatch`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L416-L416)

### particula.gpu.kernels.parcel_rk23._RK23Trials.solver

*attribute* · *instance attribute*

```python
solver = solver
```

Inherited from: `particula.gpu.kernels.parcel_rk23._TrialBatch`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L410-L410)

### particula.gpu.kernels.parcel_rk23._RK23Trials.states

*attribute* · *instance attribute*

```python
states = [solver.empty(solver.width) for _ in range(self.capacity)]
```

Inherited from: `particula.gpu.kernels.parcel_rk23._TrialBatch`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L415-L415)

### particula.gpu.kernels.parcel_rk23._RK23Trials.tolerance

*attribute* · *instance attribute*

```python
tolerance = tolerance
```

Inherited from: `particula.gpu.kernels.parcel_rk23._TrialBatch`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L411-L411)

### particula.gpu.kernels.parcel_rk23._RK23Trials.__init__

*method*

```python
def __init__(solver, tolerance)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L462-L468)

### particula.gpu.kernels.parcel_rk23._RK23Trials.reuse_endpoint

*method*

```python
def reuse_endpoint()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L503-L507)

### particula.gpu.kernels.parcel_rk23._RK23Trials.start

*method*

```python
def start(state, t)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L470-L471)

### particula.gpu.kernels.parcel_rk23._RK23Trials.trial

*method*

```python
def trial(state, t, h, out, error)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L473-L501)

### particula.gpu.kernels.parcel_rk23._RK23Trials.evaluate

*method*

```python
def evaluate(initial, start, target, proposed, count)
```

Inherited from: `particula.gpu.kernels.parcel_rk23._TrialBatch`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L421-L449)

## particula.gpu.kernels.parcel_rk23._Stages

*class* · *dataclass*

```python
class _Stages
```

Three slope vectors, two stage states and their saved water sums.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L263-L274)

### particula.gpu.kernels.parcel_rk23._Stages.k1

*attribute* · *instance attribute*

```python
k1: FloatVector
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L267-L267)

### particula.gpu.kernels.parcel_rk23._Stages.k2

*attribute* · *instance attribute*

```python
k2: FloatVector
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L268-L268)

### particula.gpu.kernels.parcel_rk23._Stages.k3

*attribute* · *instance attribute*

```python
k3: FloatVector
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L269-L269)

### particula.gpu.kernels.parcel_rk23._Stages.q1

*attribute* · *instance attribute*

```python
q1: FloatVector
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L272-L272)

### particula.gpu.kernels.parcel_rk23._Stages.q2

*attribute* · *instance attribute*

```python
q2: FloatVector
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L273-L273)

### particula.gpu.kernels.parcel_rk23._Stages.q3

*attribute* · *instance attribute*

```python
q3: FloatVector
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L274-L274)

### particula.gpu.kernels.parcel_rk23._Stages.s2

*attribute* · *instance attribute*

```python
s2: FloatVector
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L270-L270)

### particula.gpu.kernels.parcel_rk23._Stages.s3

*attribute* · *instance attribute*

```python
s3: FloatVector
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L271-L271)

### particula.gpu.kernels.parcel_rk23._Stages.__init__

*method*

```python
def __init__(k1: FloatVector, k2: FloatVector, k3: FloatVector, s2: FloatVector, s3: FloatVector, q1: FloatVector, q2: FloatVector, q3: FloatVector) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L0-L0)

## particula.gpu.kernels.parcel_rk23._TrialBatch

*class*

```python
class _TrialBatch
```

Stage speculative candidates in disjoint rows until the next decision.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L406-L458)

### particula.gpu.kernels.parcel_rk23._TrialBatch.capacity

*attribute* · *instance attribute*

```python
capacity = _BATCH_CAPACITY
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L414-L414)

### particula.gpu.kernels.parcel_rk23._TrialBatch.error_rows

*attribute* · *instance attribute*

```python
error_rows = [self.errors[j] for j in range(self.capacity)]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L419-L419)

### particula.gpu.kernels.parcel_rk23._TrialBatch.errors

*attribute* · *instance attribute*

```python
errors = solver.empty((self.capacity, 1))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L416-L416)

### particula.gpu.kernels.parcel_rk23._TrialBatch.solver

*attribute* · *instance attribute*

```python
solver = solver
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L410-L410)

### particula.gpu.kernels.parcel_rk23._TrialBatch.states

*attribute* · *instance attribute*

```python
states = [solver.empty(solver.width) for _ in range(self.capacity)]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L415-L415)

### particula.gpu.kernels.parcel_rk23._TrialBatch.tolerance

*attribute* · *instance attribute*

```python
tolerance = tolerance
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L411-L411)

### particula.gpu.kernels.parcel_rk23._TrialBatch.__init__

*method*

```python
def __init__(solver, tolerance)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L409-L419)

### particula.gpu.kernels.parcel_rk23._TrialBatch.evaluate

*method*

```python
def evaluate(initial, start, target, proposed, count)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L421-L449)

### particula.gpu.kernels.parcel_rk23._TrialBatch.reuse_endpoint

*method*

```python
def reuse_endpoint()
```

Carry endpoint derivatives into the next candidate if available.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L457-L458)

### particula.gpu.kernels.parcel_rk23._TrialBatch.start

*method*

```python
def start(state, t)
```

Prepare any reusable first-stage derivative.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L451-L452)

### particula.gpu.kernels.parcel_rk23._TrialBatch.trial

*method*

```python
def trial(state, t, h, out, error)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L454-L455)

## particula.gpu.kernels.parcel_rk23._adaptive_method

*function*

```python
def _adaptive_method(controls)
```

Select the concrete Warp stepper and its error estimate.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L510-L516)

## particula.gpu.kernels.parcel_rk23._rate

*function*

```python
def _rate(state: FloatVector, liquid: FloatVector, dry: FloatVector, speed: FloatVector, parcel: _Parcel, time: F, result: FloatVector)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L81-L130)

## particula.gpu.kernels.parcel_rk23._relaxation_rate

*function*

```python
def _relaxation_rate(state: FloatVector, dry: FloatVector, weights: FloatVector, vapor: F, temp: F, pressure: F, kappa: F)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L133-L168)

## particula.gpu.kernels.parcel_rk23._reservoir_error

*function*

```python
def _reservoir_error(state: FloatVector, dry: FloatVector, weights: FloatVector, k1: FloatVector, k2: FloatVector, k3: FloatVector, k4: FloatVector, old_liquid: FloatVector, new_liquid: FloatVector, speed: FloatVector, parcel: _Parcel, time: F, h: F, rtol: F, norm: FloatVector)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L171-L231)

## particula.gpu.kernels.parcel_rk23._sample

*function*

```python
def _sample(state: FloatVector, liquid: FloatVector, dry: FloatVector, speed: FloatVector, parcel: _Parcel, time: F, air: FloatVector, wet: FloatVector)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L234-L260)

## particula.gpu.kernels.parcel_rk23._single_slope_stage

*function*

```python
def _single_slope_stage(state: FloatVector, slope: FloatVector, h: F, weight: F, result: FloatVector)
```

Advance an intermediate RK23 stage with its one nonzero coefficient.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L63-L69)

## particula.gpu.kernels.parcel_rk23._sum_water

*function*

```python
def _sum_water(state: FloatVector, weights: FloatVector, liquid: FloatVector)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L72-L78)

## particula.gpu.kernels.parcel_rk23._temperature

*function*

```python
def _temperature(parcel: _Parcel, liquid: F, dz: F)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L55-L60)

## particula.gpu.kernels.parcel_rk23.run_adaptive_parcel

*function*

```python
def run_adaptive_parcel(initial, wet, time, updraft, device, gradient, phase_exchange, controls)
```

Integrate to fixed observations with an embedded componentwise error.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/parcel_rk23.py#L519-L603)
