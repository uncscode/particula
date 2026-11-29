# particula.flow._sampling_warp

*module*

Direct Warp uniform-wind and sounding interpolation kernels.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_sampling_warp.py#L1-L1)

## particula.flow._sampling_warp.F

*attribute* · *module attribute*

```python
F = Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_sampling_warp.py#L14-L14)

## particula.flow._sampling_warp._array

*function*

```python
def _array(values, device, dtype=F)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_sampling_warp.py#L19-L20)

## particula.flow._sampling_warp._interp

*function*

```python
def _interp(table: FloatMatrix, z: F, col: int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_sampling_warp.py#L36-L51)

## particula.flow._sampling_warp._profile

*function*

```python
def _profile(table: FloatMatrix, query: FloatMatrix, out: FloatMatrix)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_sampling_warp.py#L54-L66)

## particula.flow._sampling_warp._uniform

*function*

```python
def _uniform(row: FloatVector, out: FloatMatrix)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_sampling_warp.py#L23-L26)

## particula.flow._sampling_warp.profile_sample

*function*

```python
def profile_sample(s, z, eta, jac, gradient, device)
```

Interpolate wind and thermodynamics using the explicit device.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_sampling_warp.py#L69-L82)

## particula.flow._sampling_warp.uniform_sample

*function*

```python
def uniform_sample(n, row, device)
```

Sample uniform forcing on the selected device.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/_sampling_warp.py#L29-L33)
