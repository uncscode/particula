# particula.gpu.kernels.crossings

*module*

Material-volume crossings for resolved, unit-count particle products.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/crossings.py#L1-L1)

## particula.gpu.kernels.crossings._volume

*function*

```python
def _volume(masses: wp.array3d(dtype=wp.float64), density: wp.array(dtype=wp.float64), box: int, slot: int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/crossings.py#L19-L30)

## particula.gpu.kernels.crossings.crosses_upward

*function*

```python
def crosses_upward(parent: wp.float64, product: wp.float64, cut: wp.float64)
```

Return whether growth or merger of strictly smaller parents reaches cut.

All three arguments use the same increasing size coordinate. Native callers
pass material volume [m³] and use the larger parent for a binary merger.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/crossings.py#L8-L16)

## particula.gpu.kernels.crossings.observe_growth

*function*

```python
def observe_growth(masses: wp.array3d(dtype=wp.float64), density: wp.array(dtype=wp.float64), previous: wp.array2d(dtype=wp.float64), cut: wp.float64, counts: wp.array2d(dtype=wp.int64), failure: wp.array(dtype=wp.int32))
```

Compare consecutive substep volumes and count upward passages.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/crossings.py#L45-L66)

## particula.gpu.kernels.crossings.observe_mergers

*function*

```python
def observe_mergers(masses: wp.array3d(dtype=wp.float64), density: wp.array(dtype=wp.float64), previous: wp.array2d(dtype=wp.float64), cut: wp.float64, counts: wp.array2d(dtype=wp.int64), failure: wp.array(dtype=wp.int32), pairs: wp.array3d(dtype=wp.int32), applied: wp.array(dtype=wp.int32))
```

Count applied products whose larger pre-pass parent was below cut.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/crossings.py#L69-L93)

## particula.gpu.kernels.crossings.save_volumes

*function*

```python
def save_volumes(masses: wp.array3d(dtype=wp.float64), density: wp.array(dtype=wp.float64), previous: wp.array2d(dtype=wp.float64))
```

Snapshot the material volume [m³] before a physical operation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/crossings.py#L33-L42)
