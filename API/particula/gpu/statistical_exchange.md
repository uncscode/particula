# particula.gpu.statistical_exchange

*module*

Fixed-allocation transport of statistical shapes between closed boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L1-L1)

## particula.gpu.statistical_exchange.StatisticalExchangeCheckpoint

*class* · *dataclass*

```python
class StatisticalExchangeCheckpoint
```

Detached source catalog and current coefficients for exact replay.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L41-L50)

### particula.gpu.statistical_exchange.StatisticalExchangeCheckpoint.device

*attribute* · *instance attribute*

```python
device: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L49-L49)

### particula.gpu.statistical_exchange.StatisticalExchangeCheckpoint.exchange

*attribute* · *instance attribute*

```python
exchange: StatisticalExchange
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L47-L47)

### particula.gpu.statistical_exchange.StatisticalExchangeCheckpoint.ions

*attribute* · *instance attribute*

```python
ions: StatisticalIonInventory | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L46-L46)

### particula.gpu.statistical_exchange.StatisticalExchangeCheckpoint.particles

*attribute* · *instance attribute*

```python
particles: StatisticalParticleData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L45-L45)

### particula.gpu.statistical_exchange.StatisticalExchangeCheckpoint.time_step

*attribute* · *instance attribute*

```python
time_step: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L48-L48)

### particula.gpu.statistical_exchange.StatisticalExchangeCheckpoint.weights

*attribute* · *instance attribute*

```python
weights: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L50-L50)

### particula.gpu.statistical_exchange.StatisticalExchangeCheckpoint.__init__

*method*

```python
def __init__(particles: StatisticalParticleData, ions: StatisticalIonInventory | None, exchange: StatisticalExchange, time_step: float, device: str, weights: np.ndarray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L0-L0)

## particula.gpu.statistical_exchange.WarpStatisticalExchange

*class*

```python
class WarpStatisticalExchange
```

Transport an immutable source catalog through repeated explicit steps.

One column per original parcel holds its fractional contribution to
every receiver. An additional three columns hold optional ion counts.
This costs O(boxes²) weights independent of the number of exchanges.
Geometry is read only at the snapshot boundary. Rebind after any change
to the physical shapes. Enqueue and observe on the same device stream.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L53-L200)

### particula.gpu.statistical_exchange.WarpStatisticalExchange._device

*attribute* · *instance attribute*

```python
_device = _validate_device(wp, device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L76-L76)

### particula.gpu.statistical_exchange.WarpStatisticalExchange._exchange

*attribute* · *instance attribute*

```python
_exchange = exchange
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L78-L78)

### particula.gpu.statistical_exchange.WarpStatisticalExchange._inputs

*attribute* · *instance attribute*

```python
_inputs = [wp.array(offsets, dtype=wp.int32, device=device), wp.array(donor, dtype=wp.int32, device=device), wp.array(transfer[receiver, donor], dtype=wp.float64, device=device), self._weights, self._next]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L93-L101)

### particula.gpu.statistical_exchange.WarpStatisticalExchange._ions

*attribute* · *instance attribute*

```python
_ions = deepcopy(ions)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L80-L80)

### particula.gpu.statistical_exchange.WarpStatisticalExchange._next

*attribute* · *instance attribute*

```python
_next = wp.empty_like(self._weights)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L92-L92)

### particula.gpu.statistical_exchange.WarpStatisticalExchange._particles

*attribute* · *instance attribute*

```python
_particles = particles.copy()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L79-L79)

### particula.gpu.statistical_exchange.WarpStatisticalExchange._step

*attribute* · *instance attribute*

```python
_step = duration(time_step, 1)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L77-L77)

### particula.gpu.statistical_exchange.WarpStatisticalExchange._weights

*attribute* · *instance attribute*

```python
_weights = wp.array(initial, dtype=wp.float64, device=device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L91-L91)

### particula.gpu.statistical_exchange.WarpStatisticalExchange.__init__

*method*

```python
def __init__(particles, exchange, *, time_step, device, ions=None)
```

Freeze a closed network and allocate both generations once.

**Parameters**

- `particles` — Native statistical population with unique box IDs.
- `exchange` — Constant directed fractional transfer rates.
- `time_step` — Time interval per transfer in seconds.
- `device` — Explicit Warp CPU or CUDA device.
- `ions` (default: `None`) — Optional bound free positive, negative and neutral counts.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L63-L101)

### particula.gpu.statistical_exchange.WarpStatisticalExchange._read

*method*

```python
def _read()
```

Observe pending work and validate physical inventories.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L143-L151)

### particula.gpu.statistical_exchange.WarpStatisticalExchange.checkpoint

*method*

```python
def checkpoint()
```

Download coefficients without remapping or refitting a source.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L162-L172)

### particula.gpu.statistical_exchange.WarpStatisticalExchange.from_communication

*method* · *classmethod*

```python
def from_communication(particles, configuration, *, time_step, device, ions=None)
```

Freeze a native particle-only graph at the setup boundary.

**Parameters**

- `particles` — Initial population in the map's positional box order.
- `configuration` — CommunicationConfiguration with fixed volumes. Map arrays are validated and read once. Later changes to the caller's arrays require preparing a new exchange.
- `time_step` — Fixed transfer interval in seconds.
- `device` — Warp CPU or CUDA target holding the supplied map.
- `ions` (default: `None`) — Optional free-ion and neutral counts in the same box order.

**Returns**

- An independent exchange owner with fixed graph addresses.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L103-L131)

### particula.gpu.statistical_exchange.WarpStatisticalExchange.resume

*method* · *classmethod*

```python
def resume(saved)
```

Restore new arrays on the original device for fresh capture.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L174-L200)

### particula.gpu.statistical_exchange.WarpStatisticalExchange.snapshot

*method*

```python
def snapshot()
```

Return detached native particles and pools at the transfer boundary.

Particle clocks belong to the driving physics cycle. Transfers alone
preserve those clocks and the local random streams.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L153-L160)

### particula.gpu.statistical_exchange.WarpStatisticalExchange.step

*method*

```python
def step()
```

Enqueue one transfer with stable graph addresses.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L133-L141)

## particula.gpu.statistical_exchange._mix_sources

*function*

```python
def _mix_sources(offsets: wp.array(dtype=wp.int32), donors: wp.array(dtype=wp.int32), coefficients: wp.array(dtype=wp.float64), source: wp.array2d(dtype=wp.float64), target: wp.array2d(dtype=wp.float64))
```

Read one frozen generation, including any trailing ion columns.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_exchange.py#L25-L38)
