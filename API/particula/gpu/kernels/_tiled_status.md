# particula.gpu.kernels._tiled_status

*module*

Block-uniform decisions for Warp kernels sharing a device status flag.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_tiled_status.py#L1-L1)

## particula.gpu.kernels._tiled_status.block_status

*function*

```python
def block_status(status: wp.array(dtype=wp.int32), index: int, tid: int)
```

Sample once per block, even when another block is reporting failure.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_tiled_status.py#L8-L16)
