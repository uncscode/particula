# particula.dynamics._parcel_device

*module*

Explicit CUDA storage and transfer accounting for one parcel interval.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L1-L1)

## particula.dynamics._parcel_device.DEVICE

*attribute* · *module attribute*

```python
DEVICE = 'cuda:0'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L19-L19)

## particula.dynamics._parcel_device.ENVIRONMENT

*attribute* · *module attribute*

```python
ENVIRONMENT = ('temperature', 'pressure', 'saturation_ratio')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L22-L22)

## particula.dynamics._parcel_device.GAS

*attribute* · *module attribute*

```python
GAS = ('molar_mass', 'concentration', 'vapor_pressure', 'partitioning')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L21-L21)

## particula.dynamics._parcel_device.PARTICLE

*attribute* · *module attribute*

```python
PARTICLE = ('masses', 'population', 'charge', 'density', 'volume')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L20-L20)

## particula.dynamics._parcel_device.CudaParcelBatch

*class* · *dataclass*

```python
class CudaParcelBatch
```

Owned CUDA mirrors bound to one detached native boundary and stream.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L99-L145)

### particula.dynamics._parcel_device.CudaParcelBatch._bindings

*attribute* · *instance attribute*

```python
_bindings: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L107-L107)

### particula.dynamics._parcel_device.CudaParcelBatch._native

*attribute* · *instance attribute*

```python
_native: ParcelBatch
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L106-L106)

### particula.dynamics._parcel_device.CudaParcelBatch._storage

*attribute* · *instance attribute*

```python
_storage: Storage
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L108-L108)

### particula.dynamics._parcel_device.CudaParcelBatch.device

*attribute* · *class attribute* · *instance attribute*

```python
device: str = DEVICE
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L109-L109)

### particula.dynamics._parcel_device.CudaParcelBatch.environment

*attribute* · *instance attribute*

```python
environment: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L105-L105)

### particula.dynamics._parcel_device.CudaParcelBatch.gas

*attribute* · *instance attribute*

```python
gas: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L104-L104)

### particula.dynamics._parcel_device.CudaParcelBatch.particles

*attribute* · *instance attribute*

```python
particles: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L103-L103)

### particula.dynamics._parcel_device.CudaParcelBatch.operations

*property*

```python
operations
```

Return the initial upload and validation-copy records.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L112-L114)

### particula.dynamics._parcel_device.CudaParcelBatch.__init__

*method*

```python
def __init__(particles: Any, gas: Any, environment: Any, _native: ParcelBatch, _bindings: tuple, _storage: Storage, device: str = DEVICE) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L0-L0)

### particula.dynamics._parcel_device.CudaParcelBatch.begin

*method*

```python
def begin()
```

Reject foreign views, swapped fields and in-place edits on device.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L116-L145)

## particula.dynamics._parcel_device.Operation

*class* · *dataclass*

```python
class Operation
```

One explicit transfer, stream barrier or launch in submission order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L25-L32)

### particula.dynamics._parcel_device.Operation.action

*attribute* · *instance attribute*

```python
action: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L29-L29)

### particula.dynamics._parcel_device.Operation.name

*attribute* · *instance attribute*

```python
name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L30-L30)

### particula.dynamics._parcel_device.Operation.nbytes

*attribute* · *class attribute* · *instance attribute*

```python
nbytes: int = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L31-L31)

### particula.dynamics._parcel_device.Operation.threads

*attribute* · *class attribute* · *instance attribute*

```python
threads: int = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L32-L32)

### particula.dynamics._parcel_device.Operation.__init__

*method*

```python
def __init__(action: str, name: str, nbytes: int = 0, threads: int = 0) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L0-L0)

## particula.dynamics._parcel_device.Storage

*class*

```python
class Storage
```

Bound cumulative payload allocations, even for reclaimed temporaries.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L39-L96)

### particula.dynamics._parcel_device.Storage.allocated

*attribute* · *instance attribute*

```python
allocated = allocated
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L45-L45)

### particula.dynamics._parcel_device.Storage.limit

*attribute* · *instance attribute*

```python
limit = limit
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L43-L43)

### particula.dynamics._parcel_device.Storage.operations

*attribute* · *instance attribute*

```python
operations: list[Operation] = list(operations)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L46-L46)

### particula.dynamics._parcel_device.Storage.stream

*attribute* · *instance attribute*

```python
stream = stream
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L44-L44)

### particula.dynamics._parcel_device.Storage.__init__

*method*

```python
def __init__(limit, stream, allocated=0, operations=())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L42-L46)

### particula.dynamics._parcel_device.Storage.array

*method*

```python
def array(size, dtype=wp.float64, *, zero=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L53-L57)

### particula.dynamics._parcel_device.Storage.barrier

*method*

```python
def barrier(name)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L72-L74)

### particula.dynamics._parcel_device.Storage.clone

*method*

```python
def clone(name, array)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L67-L70)

### particula.dynamics._parcel_device.Storage.launch

*method*

```python
def launch(kernel, size, *args)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L84-L96)

### particula.dynamics._parcel_device.Storage.read

*method*

```python
def read(name, array)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L76-L82)

### particula.dynamics._parcel_device.Storage.reserve

*method*

```python
def reserve(size)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L48-L51)

### particula.dynamics._parcel_device.Storage.send

*method*

```python
def send(name, values, dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L59-L65)

## particula.dynamics._parcel_device._bytes

*function*

```python
def _bytes(array)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L35-L36)

## particula.dynamics._parcel_device.detached

*function*

```python
def detached(io, source)
```

Clone the complete particle storage, including inert and padding rows.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L191-L197)

## particula.dynamics._parcel_device.upload

*function*

```python
def upload(batch, limit)
```

Use native Warp converters with a preflight including auxiliary lanes.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_parcel_device.py#L148-L188)
