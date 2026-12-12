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

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L153-L471)

### particula.gpu.statistical_loss.WarpStatisticalLoss._charge

*attribute* · *instance attribute*

```python
_charge = wp.array(charge, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L203-L203)

### particula.gpu.statistical_loss.WarpStatisticalLoss._count

*attribute* · *instance attribute*

```python
_count = wp.array(count, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L202-L202)

### particula.gpu.statistical_loss.WarpStatisticalLoss._counter

*attribute* · *instance attribute*

```python
_counter = wp.array(np.array([box.rng[1] for box in particles.boxes], dtype=np.uint64), device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L208-L211)

### particula.gpu.statistical_loss.WarpStatisticalLoss._effective

*attribute* · *instance attribute*

```python
_effective = wp.array(effective, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L201-L201)

### particula.gpu.statistical_loss.WarpStatisticalLoss._elapsed

*attribute* · *instance attribute*

```python
_elapsed = 0.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L168-L168)

### particula.gpu.statistical_loss.WarpStatisticalLoss._key

*attribute* · *instance attribute*

```python
_key = wp.array(get_stream_keys(particles, stream_keys).copy(), device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L205-L207)

### particula.gpu.statistical_loss.WarpStatisticalLoss._layout

*attribute* · *instance attribute*

```python
_layout = get_loss_layout(particles)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L165-L165)

### particula.gpu.statistical_loss.WarpStatisticalLoss._mass

*attribute* · *instance attribute*

```python
_mass = wp.array(mass, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L199-L199)

### particula.gpu.statistical_loss.WarpStatisticalLoss._radius

*attribute* · *instance attribute*

```python
_radius = wp.array(radius, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L200-L200)

### particula.gpu.statistical_loss.WarpStatisticalLoss._shape

*attribute* · *instance attribute*

```python
_shape = (self.n_boxes, slots)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L171-L171)

### particula.gpu.statistical_loss.WarpStatisticalLoss._survivor_check_floor

*attribute* · *instance attribute*

```python
_survivor_check_floor = np.zeros(self.n_boxes)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L178-L178)

### particula.gpu.statistical_loss.WarpStatisticalLoss._volume

*attribute* · *instance attribute*

```python
_volume = wp.array(particles.volume.copy(), device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L204-L204)

### particula.gpu.statistical_loss.WarpStatisticalLoss.device

*attribute* · *instance attribute*

```python
device = str(wp.get_device(device))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L166-L166)

### particula.gpu.statistical_loss.WarpStatisticalLoss.last_sink

*attribute* · *instance attribute*

```python
last_sink = empty_sink(self.n_boxes, particles.n_species, 0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L212-L212)

### particula.gpu.statistical_loss.WarpStatisticalLoss.n_boxes

*attribute* · *instance attribute*

```python
n_boxes = particles.n_boxes
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L167-L167)

### particula.gpu.statistical_loss.WarpStatisticalLoss.__init__

*method*

```python
def __init__(particles, *, device, stream_keys=None)
```

Bind the initial shape geometry and resident extensive inventory.

**Parameters**

- `particles` — Native statistical population.
- `device` — Explicit Warp execution device.
- `stream_keys` (default: `None`) — Optional distinct unsigned 64-bit keys for physical member sampling in logical parcel order.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L156-L212)

### particula.gpu.statistical_loss.WarpStatisticalLoss._field

*method*

```python
def _field(value, name)
```

Bind scalar or per-box fp64 forcing on the selected device.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L214-L235)

### particula.gpu.statistical_loss.WarpStatisticalLoss._forcing

*method*

```python
def _forcing(temperature, pressure, gas, dilution)
```

Bind parcel forcing and validate the mutable gas destination.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L237-L260)

### particula.gpu.statistical_loss.WarpStatisticalLoss.checkpoint_state

*method*

```python
def checkpoint_state()
```

Export detached numeric fields for exact continuation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L429-L450)

### particula.gpu.statistical_loss.WarpStatisticalLoss.from_checkpoint_state

*method* · *classmethod*

```python
def from_checkpoint_state(state, *, device)
```

Restore member geometry, survivors and RNG continuation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L457-L471)

### particula.gpu.statistical_loss.WarpStatisticalLoss.step

*method*

```python
def step(process, temperature, pressure, time_step, *, gas_concentration)
```

Advance weighted survivors and atomically remove diluted gas.

**Parameters**

- `process` — Configured native WallLoss or Dilution runnable.
- `temperature` — Scalar or per-parcel temperature (K).
- `pressure` — Scalar or per-parcel pressure (Pa).
- `time_step` — Nonnegative physical duration (s).
- `gas_concentration` — Resident, mutable fp64 array (box, gas) in kg/m³.

**Returns**

- Extensive per-box removed number, dry species mass, water mass,
- signed charge and gas mass. The particle and gas states are
- committed only after every box passes all checks.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L262-L405)

### particula.gpu.statistical_loss.WarpStatisticalLoss.to_cpu

*method*

```python
def to_cpu()
```

Return a native population with its clocks, RNG and live flanks.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L407-L427)

### particula.gpu.statistical_loss.WarpStatisticalLoss.validate_checkpoint_state

*method* · *staticmethod*

```python
def validate_checkpoint_state(state)
```

Validate the checkpoint on the host and return its box count.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L452-L455)

## particula.gpu.statistical_loss._chamber

*function*

```python
def _chamber(process, dilution)
```

Copy validated physical chamber constants, preserving signed fields.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L21-L49)

## particula.gpu.statistical_loss._check_status

*function*

```python
def _check_status(codes)
```

Raise a physical or RNG error before publishing a staged operation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L52-L70)

## particula.gpu.statistical_loss._read_state

*function*

```python
def _read_state(state)
```

Reconstruct host geometry and validate device ledger coordinates.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L73-L150)
