# particula.gpu.kernels._super_droplet_window

*module*

Private fp64 Brownian pair pass for the finite two-material window.

This is the G1 disjoint pair law measured in studies/sd-g2. All charges
are zero. The host owns matching, transport, admission and publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_window.py#L1-L1)

## particula.gpu.kernels._super_droplet_window._collide

*function*

```python
def _collide(pairs: wp.array2d(dtype=wp.int64), ticket: wp.array(dtype=wp.float64), props: wp.array2d(dtype=wp.float64), factor: wp.float64, volume: wp.float64, h: wp.float64, circle: wp.float64, bound: wp.float64, w: wp.array(dtype=wp.float64), mass: wp.array2d(dtype=wp.float64), result: wp.array2d(dtype=wp.float64))
```

Evaluate and update one disjoint pair in detached buffers.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_window.py#L18-L72)

## particula.gpu.kernels._super_droplet_window._cuda_pass

*function*

```python
def _cuda_pass(state: ParticleData, pairs: NDArray[np.intp], tickets: NDArray[np.float64], props: NDArray[np.float64], factor: int, h: float, bound: float) -> NDArray[np.float64]
```

Synchronously update detached host arrays via detached CUDA buffers.

Return K [m³/s], probability and represented debit in pair order.
Only the private window owner supplies disjoint indices and validated
SI inputs. A failed lane invalidates this entire staged output.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_window.py#L99-L138)

## particula.gpu.kernels._super_droplet_window._device

*function*

```python
def _device()
```

Require the device and Warp version used for the private replay.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_window.py#L75-L91)

## particula.gpu.kernels._super_droplet_window._readback

*function*

```python
def _readback(destination: NDArray[np.float64], source: wp.array) -> None
```

Copy one synchronized field into the unpublished host candidate.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_window.py#L94-L96)
