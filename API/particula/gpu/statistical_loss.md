# particula.gpu.statistical_loss

*module*

Resident dilution and chamber survival for weighted statistical particles.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L1-L1)

## particula.gpu.statistical_loss.WarpStatisticalLoss

*class*

```python
class WarpStatisticalLoss
```

Keep wet masses, survivor counts and box RNG state on one device.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L160-L486)

### particula.gpu.statistical_loss.WarpStatisticalLoss._charge

*attribute* · *instance attribute*

```python
_charge = wp.array(charge, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L210-L210)

### particula.gpu.statistical_loss.WarpStatisticalLoss._count

*attribute* · *instance attribute*

```python
_count = wp.array(count, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L209-L209)

### particula.gpu.statistical_loss.WarpStatisticalLoss._counter

*attribute* · *instance attribute*

```python
_counter = wp.array(np.array([box.rng[1] for box in particles.boxes], dtype=np.uint64), device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L215-L218)

### particula.gpu.statistical_loss.WarpStatisticalLoss._effective

*attribute* · *instance attribute*

```python
_effective = wp.array(effective, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L208-L208)

### particula.gpu.statistical_loss.WarpStatisticalLoss._elapsed

*attribute* · *instance attribute*

```python
_elapsed = 0.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L175-L175)

### particula.gpu.statistical_loss.WarpStatisticalLoss._key

*attribute* · *instance attribute*

```python
_key = wp.array(get_stream_keys(particles, stream_keys).copy(), device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L212-L214)

### particula.gpu.statistical_loss.WarpStatisticalLoss._layout

*attribute* · *instance attribute*

```python
_layout = get_loss_layout(particles)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L172-L172)

### particula.gpu.statistical_loss.WarpStatisticalLoss._mass

*attribute* · *instance attribute*

```python
_mass = wp.array(mass, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L206-L206)

### particula.gpu.statistical_loss.WarpStatisticalLoss._radius

*attribute* · *instance attribute*

```python
_radius = wp.array(radius, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L207-L207)

### particula.gpu.statistical_loss.WarpStatisticalLoss._shape

*attribute* · *instance attribute*

```python
_shape = (self.n_boxes, slots)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L178-L178)

### particula.gpu.statistical_loss.WarpStatisticalLoss._survivor_check_floor

*attribute* · *instance attribute*

```python
_survivor_check_floor = np.zeros(self.n_boxes)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L185-L185)

### particula.gpu.statistical_loss.WarpStatisticalLoss._volume

*attribute* · *instance attribute*

```python
_volume = wp.array(particles.volume.copy(), device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L211-L211)

### particula.gpu.statistical_loss.WarpStatisticalLoss.device

*attribute* · *instance attribute*

```python
device = str(wp.get_device(device))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L173-L173)

### particula.gpu.statistical_loss.WarpStatisticalLoss.last_sink

*attribute* · *instance attribute*

```python
last_sink = empty_sink(self.n_boxes, particles.n_species, 0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L219-L219)

### particula.gpu.statistical_loss.WarpStatisticalLoss.n_boxes

*attribute* · *instance attribute*

```python
n_boxes = particles.n_boxes
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L174-L174)

### particula.gpu.statistical_loss.WarpStatisticalLoss.__init__

*method*

```python
def __init__(particles, *, device, stream_keys=None)
```

Bind the initial shape geometry and resident extensive inventory.

**Parameters**

- `particles` (`StatisticalParticleData`) — Native statistical population.
- `device` (`str or wp.Device`) — Explicit Warp execution device.
- `stream_keys` (`Sequence[int]`) (default: `None`) — One distinct unsigned 64-bit sampling key per box in logical parcel order.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L163-L219)

### particula.gpu.statistical_loss.WarpStatisticalLoss._field

*method*

```python
def _field(value, name)
```

Bind scalar or per-box fp64 forcing on the selected device.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L221-L242)

### particula.gpu.statistical_loss.WarpStatisticalLoss._forcing

*method*

```python
def _forcing(temperature, pressure, gas, dilution)
```

Bind parcel forcing and validate the mutable gas destination.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L244-L267)

### particula.gpu.statistical_loss.WarpStatisticalLoss.checkpoint_state

*method*

```python
def checkpoint_state()
```

Export detached numeric fields for exact continuation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L444-L465)

### particula.gpu.statistical_loss.WarpStatisticalLoss.from_checkpoint_state

*method* · *classmethod*

```python
def from_checkpoint_state(state, *, device)
```

Restore member geometry, survivors and RNG continuation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L472-L486)

### particula.gpu.statistical_loss.WarpStatisticalLoss.step

*method*

```python
def step(process, temperature, pressure, time_step, *, gas_concentration)
```

Advance weighted survivors and atomically remove diluted gas.

**Parameters**

- `process` (`WallLoss or Dilution`) — Configured native loss runnable.
- `temperature` (`float or array`) — Gas temperature [K], scalar or one value per box. Device arrays must use float64.
- `pressure` (`float or array`) — Gas pressure [Pa], scalar or one value per box. Device arrays must use float64.
- `time_step` (`float`) — Finite nonnegative duration [s].
- `gas_concentration` (`wp.array`) — Contiguous float64 device array of shape (boxes, gases) [kg/m³]. Only dilution modifies it.

**Returns**

- `sink` (`dict`) — Removed physical number, water mass [kg] and signed charge [elementary charges] per box, plus dry species mass [kg] by box and species and gas mass [kg] by box and gas.

**Raises**

- `ValueError` — For invalid forcing, configuration, inventory or
unsupported sampling conditions.
- `OverflowError` — If a box exhausts its sampling counter.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L269-L420)

### particula.gpu.statistical_loss.WarpStatisticalLoss.to_cpu

*method*

```python
def to_cpu()
```

Return a native population with its clocks, RNG and live flanks.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L422-L442)

### particula.gpu.statistical_loss.WarpStatisticalLoss.validate_checkpoint_state

*method* · *staticmethod*

```python
def validate_checkpoint_state(state)
```

Validate the checkpoint on the host and return its box count.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L467-L470)

## particula.gpu.statistical_loss._chamber

*function*

```python
def _chamber(process, dilution)
```

Copy validated physical chamber constants, preserving signed fields.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L21-L56)

## particula.gpu.statistical_loss._check_status

*function*

```python
def _check_status(codes)
```

Raise a physical or RNG error before publishing a staged operation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L59-L77)

## particula.gpu.statistical_loss._read_state

*function*

```python
def _read_state(state)
```

Reconstruct host geometry and validate device ledger coordinates.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L80-L157)
