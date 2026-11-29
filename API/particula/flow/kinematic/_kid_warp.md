# particula.flow.kinematic._kid_warp

*module*

Direct float64 KiD-A point winds on Warp CPU and CUDA devices.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/_kid_warp.py#L1-L1)

## particula.flow.kinematic._kid_warp.F

*attribute* · *module attribute*

```python
F = Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/_kid_warp.py#L9-L9)

## particula.flow.kinematic._kid_warp.M

*attribute* · *module attribute*

```python
M = Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/_kid_warp.py#L10-L10)

## particula.flow.kinematic._kid_warp.PI

*attribute* · *module attribute*

```python
PI = wp.constant(wp.float64(np.pi))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/_kid_warp.py#L15-L15)

## particula.flow.kinematic._kid_warp.cumulus

*function*

```python
def cumulus(points: M, table: M, out: M, peak: F, shear: F)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/_kid_warp.py#L27-L51)

## particula.flow.kinematic._kid_warp.density

*function*

```python
def density(z: F, table: M)
```

Linear interpolation of the uniformly spaced source density levels.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/_kid_warp.py#L18-L24)

## particula.flow.kinematic._kid_warp.sample

*function*

```python
def sample(kernel, table, points, device, parameters)
```

Launch a field kernel with its source sounding and scalar controls.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/_kid_warp.py#L68-L82)

## particula.flow.kinematic._kid_warp.stratocumulus

*function*

```python
def stratocumulus(points: M, table: M, out: M, peak: F)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/_kid_warp.py#L54-L65)
