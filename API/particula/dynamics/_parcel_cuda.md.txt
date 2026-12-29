# particula.dynamics._parcel_cuda

*module*

Warp CUDA execution and explicit readback of a forced water interval.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_cuda.py#L1-L1)

## particula.dynamics._parcel_cuda.CudaIntervalTrial

*class* · *dataclass*

```python
class CudaIntervalTrial
```

Synchronized, provisional CUDA output. Call readback before acceptance.

The packed class order is cell order then ascending occupied ID. Signed
heat is in joules, vapor and class gains in kg. The caller may discard
these buffers at any time. Leave all fields untouched until readback.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_cuda.py#L363-L479)

### particula.dynamics._parcel_cuda.CudaIntervalTrial._io

*attribute* · *instance attribute*

```python
_io: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_cuda.py#L380-L380)

### particula.dynamics._parcel_cuda.CudaIntervalTrial._trace

*attribute* · *instance attribute*

```python
_trace: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_cuda.py#L381-L381)

### particula.dynamics._parcel_cuda.CudaIntervalTrial.class_gain_kg

*attribute* · *instance attribute*

```python
class_gain_kg: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_cuda.py#L377-L377)

### particula.dynamics._parcel_cuda.CudaIntervalTrial.class_heat_neg_J

*attribute* · *instance attribute*

```python
class_heat_neg_J: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_cuda.py#L379-L379)

### particula.dynamics._parcel_cuda.CudaIntervalTrial.class_heat_pos_J

*attribute* · *instance attribute*

```python
class_heat_pos_J: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_cuda.py#L378-L378)

### particula.dynamics._parcel_cuda.CudaIntervalTrial.device

*attribute* · *class attribute* · *instance attribute*

```python
device: str = DEVICE
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_cuda.py#L382-L382)

### particula.dynamics._parcel_cuda.CudaIntervalTrial.heat_neg_J

*attribute* · *instance attribute*

```python
heat_neg_J: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_cuda.py#L375-L375)

### particula.dynamics._parcel_cuda.CudaIntervalTrial.heat_net_J

*attribute* · *instance attribute*

```python
heat_net_J: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_cuda.py#L376-L376)

### particula.dynamics._parcel_cuda.CudaIntervalTrial.heat_pos_J

*attribute* · *instance attribute*

```python
heat_pos_J: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_cuda.py#L374-L374)

### particula.dynamics._parcel_cuda.CudaIntervalTrial.particles

*attribute* · *instance attribute*

```python
particles: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_cuda.py#L372-L372)

### particula.dynamics._parcel_cuda.CudaIntervalTrial.vapor_kg

*attribute* · *instance attribute*

```python
vapor_kg: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_cuda.py#L373-L373)

### particula.dynamics._parcel_cuda.CudaIntervalTrial.allocated_bytes

*property*

```python
allocated_bytes
```

Cumulative device array payload including upload.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_cuda.py#L390-L392)

### particula.dynamics._parcel_cuda.CudaIntervalTrial.operations

*property*

```python
operations
```

Return transfers, launches and explicit barriers.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_cuda.py#L385-L387)

### particula.dynamics._parcel_cuda.CudaIntervalTrial.__init__

*method*

```python
def __init__(particles: Any, vapor_kg: Any, heat_pos_J: Any, heat_neg_J: Any, heat_net_J: Any, class_gain_kg: Any, class_heat_pos_J: Any, class_heat_neg_J: Any, _io: Any, _trace: tuple, device: str = DEVICE) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_cuda.py#L0-L0)

### particula.dynamics._parcel_cuda.CudaIntervalTrial._totals

*method*

```python
def _totals(classes, steps, end)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_cuda.py#L394-L428)

### particula.dynamics._parcel_cuda.CudaIntervalTrial.readback

*method*

```python
def readback() -> api.IntervalTrial
```

Check transfers, activation and continuation before release.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_cuda.py#L430-L479)

## particula.dynamics._parcel_cuda.CudaParcelBatch

*class* · *dataclass*

```python
class CudaParcelBatch
```

Re-exported from: `particula.dynamics._parcel_device`

Owned CUDA mirrors bound to one detached native boundary and stream.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L99-L145)

### particula.dynamics._parcel_cuda.CudaParcelBatch._bindings

*attribute* · *instance attribute*

```python
_bindings: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L107-L107)

### particula.dynamics._parcel_cuda.CudaParcelBatch._native

*attribute* · *instance attribute*

```python
_native: ParcelBatch
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L106-L106)

### particula.dynamics._parcel_cuda.CudaParcelBatch._storage

*attribute* · *instance attribute*

```python
_storage: Storage
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L108-L108)

### particula.dynamics._parcel_cuda.CudaParcelBatch.device

*attribute* · *class attribute* · *instance attribute*

```python
device: str = DEVICE
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L109-L109)

### particula.dynamics._parcel_cuda.CudaParcelBatch.environment

*attribute* · *instance attribute*

```python
environment: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L105-L105)

### particula.dynamics._parcel_cuda.CudaParcelBatch.gas

*attribute* · *instance attribute*

```python
gas: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L104-L104)

### particula.dynamics._parcel_cuda.CudaParcelBatch.particles

*attribute* · *instance attribute*

```python
particles: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L103-L103)

### particula.dynamics._parcel_cuda.CudaParcelBatch.operations

*property*

```python
operations
```

Return the initial upload and validation-copy records.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L112-L114)

### particula.dynamics._parcel_cuda.CudaParcelBatch.__init__

*method*

```python
def __init__(particles: Any, gas: Any, environment: Any, _native: ParcelBatch, _bindings: tuple, _storage: Storage, device: str = DEVICE) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L0-L0)

### particula.dynamics._parcel_cuda.CudaParcelBatch.begin

*method*

```python
def begin()
```

Reject foreign views, swapped fields and in-place edits on device.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L116-L145)

## particula.dynamics._parcel_cuda.dispatch

*function*

```python
def dispatch(batch, forcing, process, controls, classes, initial)
```

Run entirely on the bound stream, returning no data after a fault.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_cuda.py#L482-L504)

## particula.dynamics._parcel_cuda.upload

*function*

```python
def upload(batch, limit)
```

Re-exported from: `particula.dynamics._parcel_device`

Use native Warp converters with a preflight including auxiliary lanes.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L148-L188)
