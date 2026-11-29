# particula.flow.kinematic._stratocumulus_warp

*module*

Direct float64 point evaluation of the paper-era ICMW8 eddy.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/_stratocumulus_warp.py#L1-L1)

## particula.flow.kinematic._stratocumulus_warp.F

*attribute* · *module attribute*

```python
F = Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/_stratocumulus_warp.py#L12-L12)

## particula.flow.kinematic._stratocumulus_warp.Matrix

*attribute* · *module attribute*

```python
Matrix = Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/_stratocumulus_warp.py#L11-L11)

## particula.flow.kinematic._stratocumulus_warp._EXP

*attribute* · *module attribute*

```python
_EXP = wp.constant(wp.float64(_CP_D / _RD))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/_stratocumulus_warp.py#L18-L18)

## particula.flow.kinematic._stratocumulus_warp._PI

*attribute* · *module attribute*

```python
_PI = wp.constant(wp.float64(np.pi))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/_stratocumulus_warp.py#L17-L17)

## particula.flow.kinematic._stratocumulus_warp._PREF

*attribute* · *module attribute*

```python
_PREF = wp.constant(wp.float64(_P_REF))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/_stratocumulus_warp.py#L19-L19)

## particula.flow.kinematic._stratocumulus_warp._velocity

*function*

```python
def _velocity(xyz: Matrix, wind: Matrix, width: F, depth: F, nominal: F, theta: F, surface_temperature: F, lapse: F, gas_constant: F)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/_stratocumulus_warp.py#L22-L52)

## particula.flow.kinematic._stratocumulus_warp.sample

*function*

```python
def sample(eddy, xyz, device)
```

Launch the full point evaluator and return the requested host sample.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/_stratocumulus_warp.py#L55-L79)
