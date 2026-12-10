# particula.gpu.statistical_particles

*module*

Explicit transfers for statistical storage on Warp CPU and CUDA.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L1-L1)

## particula.gpu.statistical_particles.WarpStatisticalParticleData

*class* · *dataclass*

```python
class WarpStatisticalParticleData
```

Hold the device copy and the host metadata needed to restore a box batch.

**Attributes**

- `header` (`dict`) — CPU archive metadata, including box IDs and dry species order.
- `arrays` (`dict`) — Owned, flat Warp arrays keyed by archive field name.
- `shapes` (`dict`) — Original NumPy shapes, including scalars and empty axes.
- `device` (`str`) — Canonical Warp device name on which the arrays reside.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L15-L29)

### particula.gpu.statistical_particles.WarpStatisticalParticleData.arrays

*attribute* · *instance attribute*

```python
arrays: dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L27-L27)

### particula.gpu.statistical_particles.WarpStatisticalParticleData.device

*attribute* · *instance attribute*

```python
device: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L29-L29)

### particula.gpu.statistical_particles.WarpStatisticalParticleData.header

*attribute* · *instance attribute*

```python
header: dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L26-L26)

### particula.gpu.statistical_particles.WarpStatisticalParticleData.shapes

*attribute* · *instance attribute*

```python
shapes: dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L28-L28)

### particula.gpu.statistical_particles.WarpStatisticalParticleData.__init__

*method*

```python
def __init__(header: dict, arrays: dict, shapes: dict, device: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L0-L0)

## particula.gpu.statistical_particles.from_warp_statistical_particles

*function*

```python
def from_warp_statistical_particles(data)
```

Download statistical state and reconstruct its native array shapes.

**Parameters**

- `data` — Warp statistical population with its upload metadata and original shapes.

**Returns**

- Independent CPU statistical population, including box-local
- continuation state.

**Raises**

- `ValueError` — The reshaped arrays or schema violate the CPU
representation contract.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L67-L86)

## particula.gpu.statistical_particles.to_warp_statistical_particles

*function*

```python
def to_warp_statistical_particles(data, *, device)
```

Copy fitted statistical state to a Warp device at its native precision.

**Parameters**

- `data` — Validated native CPU statistical population.
- `device` — Warp device identifier, for example cpu or cuda:0.

**Returns**

- Warp population owning flattened numeric arrays and host metadata for
- restoring their shapes, including scalars and empty axes.

**Raises**

- `ValueError` — The source population is invalid.
- `RuntimeError` — Warp cannot resolve the requested device.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L32-L64)
