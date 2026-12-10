# particula.execution._condensation_ode_kernels

*module*

Device state algebra for native deterministic condensation RK3(2).

The existing mapped condensation kernel supplies the physical mass rates.
These kernels only unpack scaled coordinates, couple conservative reservoirs,
check physical domains and evaluate the embedded max-component error estimate.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_kernels.py#L1-L1)

## particula.execution._condensation_ode_kernels.FloatMatrix

*attribute* · *module attribute*

```python
FloatMatrix = Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_kernels.py#L14-L14)

## particula.execution._condensation_ode_kernels.FloatTensor

*attribute* · *module attribute*

```python
FloatTensor = Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_kernels.py#L15-L15)

## particula.execution._condensation_ode_kernels.FloatVector

*attribute* · *module attribute*

```python
FloatVector = Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_kernels.py#L13-L13)

## particula.execution._condensation_ode_kernels.IntVector

*attribute* · *module attribute*

```python
IntVector = Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_kernels.py#L16-L16)

## particula.execution._condensation_ode_kernels._RK23_ERROR_FIRST

*attribute* · *module attribute*

```python
_RK23_ERROR_FIRST = wp.constant(wp.float64(-5.0 / 72.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_kernels.py#L133-L133)

## particula.execution._condensation_ode_kernels._RK23_ERROR_SECOND

*attribute* · *module attribute*

```python
_RK23_ERROR_SECOND = wp.constant(wp.float64(1.0 / 12.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_kernels.py#L134-L134)

## particula.execution._condensation_ode_kernels._RK23_ERROR_THIRD

*attribute* · *module attribute*

```python
_RK23_ERROR_THIRD = wp.constant(wp.float64(1.0 / 9.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_kernels.py#L135-L135)

## particula.execution._condensation_ode_kernels.check_slots

*function*

```python
def check_slots(masses: FloatTensor, counts: FloatMatrix, invalid: IntVector, resolved: wp.int32)
```

Reject active evaporation; only resolved free slots require zero mass.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_kernels.py#L52-L68)

## particula.execution._condensation_ode_kernels.error_norm

*function*

```python
def error_norm(old: FloatVector, candidate: FloatVector, k1: FloatVector, k2: FloatVector, k3: FloatVector, k4: FloatVector, atol: FloatVector, rtol: FloatVector, h: wp.float64, norm: FloatVector)
```

Reduce the shared Bogacki-Shampine local estimate across every lane.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_kernels.py#L155-L177)

## particula.execution._condensation_ode_kernels.pack_rate

*function*

```python
def pack_rate(rate: FloatTensor, counts: FloatMatrix, volume: FloatVector, gas_to_particle: IntVector, scale: FloatVector, derivative: FloatVector, invalid: IntVector, resolved: wp.int32)
```

Couple gas to particle flux with native population weights.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_kernels.py#L71-L105)

## particula.execution._condensation_ode_kernels.rk23_defect

*function*

```python
def rk23_defect(h: wp.float64, first: wp.float64, second: wp.float64, third: wp.float64, fourth: wp.float64)
```

Return the signed Bogacki–Shampine third minus second order increment.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_kernels.py#L138-L152)

## particula.execution._condensation_ode_kernels.stage

*function*

```python
def stage(state: FloatVector, k1: FloatVector, k2: FloatVector, k3: FloatVector, h: wp.float64, a: wp.float64, b: wp.float64, c: wp.float64, result: FloatVector)
```

Form one out-of-place stage without touching accepted state.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_kernels.py#L108-L129)

## particula.execution._condensation_ode_kernels.unpack

*function*

```python
def unpack(state: FloatVector, scale: FloatVector, initial_scaled: FloatVector, initial_physical: FloatVector, masses: FloatTensor, gas: FloatMatrix, invalid: IntVector)
```

Unpack a trial and flag nonfinite/negative physical inventories.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_condensation_ode_kernels.py#L24-L49)
