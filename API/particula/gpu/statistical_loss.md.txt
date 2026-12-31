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

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L231-L909)

### particula.gpu.statistical_loss.WarpStatisticalLoss._charge

*attribute* · *instance attribute*

```python
_charge = wp.array(charge, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L293-L293)

### particula.gpu.statistical_loss.WarpStatisticalLoss._count

*attribute* · *instance attribute*

```python
_count = wp.array(count, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L292-L292)

### particula.gpu.statistical_loss.WarpStatisticalLoss._counter

*attribute* · *instance attribute*

```python
_counter = wp.array(np.array([box.rng[1] for box in particles.boxes], dtype=np.uint64), device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L298-L301)

### particula.gpu.statistical_loss.WarpStatisticalLoss._effective

*attribute* · *instance attribute*

```python
_effective = wp.array(effective, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L291-L291)

### particula.gpu.statistical_loss.WarpStatisticalLoss._elapsed

*attribute* · *instance attribute*

```python
_elapsed = 0.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L258-L258)

### particula.gpu.statistical_loss.WarpStatisticalLoss._key

*attribute* · *instance attribute*

```python
_key = wp.array(get_stream_keys(particles, stream_keys).copy(), device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L295-L297)

### particula.gpu.statistical_loss.WarpStatisticalLoss._layout

*attribute* · *instance attribute*

```python
_layout = get_loss_layout(particles)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L255-L255)

### particula.gpu.statistical_loss.WarpStatisticalLoss._mass

*attribute* · *instance attribute*

```python
_mass = wp.array(mass, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L289-L289)

### particula.gpu.statistical_loss.WarpStatisticalLoss._opt_scratch

*attribute* · *instance attribute*

```python
_opt_scratch = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L303-L303)

### particula.gpu.statistical_loss.WarpStatisticalLoss._radius

*attribute* · *instance attribute*

```python
_radius = wp.array(radius, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L290-L290)

### particula.gpu.statistical_loss.WarpStatisticalLoss._shape

*attribute* · *instance attribute*

```python
_shape = (self.n_boxes, slots)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L261-L261)

### particula.gpu.statistical_loss.WarpStatisticalLoss._survivor_check_floor

*attribute* · *instance attribute*

```python
_survivor_check_floor = np.zeros(self.n_boxes)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L268-L268)

### particula.gpu.statistical_loss.WarpStatisticalLoss._volume

*attribute* · *instance attribute*

```python
_volume = wp.array(particles.volume.copy(), device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L294-L294)

### particula.gpu.statistical_loss.WarpStatisticalLoss.algorithm_mode

*attribute* · *instance attribute*

```python
algorithm_mode = _validate_algorithm_mode(algorithm_mode)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L254-L254)

### particula.gpu.statistical_loss.WarpStatisticalLoss.device

*attribute* · *instance attribute*

```python
device = str(wp.get_device(device))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L256-L256)

### particula.gpu.statistical_loss.WarpStatisticalLoss.last_sink

*attribute* · *instance attribute*

```python
last_sink = empty_sink(self.n_boxes, particles.n_species, 0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L302-L302)

### particula.gpu.statistical_loss.WarpStatisticalLoss.n_boxes

*attribute* · *instance attribute*

```python
n_boxes = particles.n_boxes
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L257-L257)

### particula.gpu.statistical_loss.WarpStatisticalLoss.__init__

*method*

```python
def __init__(particles, *, device, stream_keys=None, algorithm_mode='optimized')
```

Bind the initial shape geometry and resident extensive inventory.

**Parameters**

- `particles` (`StatisticalParticleData`) — Native statistical population.
- `device` (`str or wp.Device`) — Explicit Warp execution device.
- `stream_keys` (`Sequence[int]`) (default: `None`) — One distinct unsigned 64-bit sampling key per box in logical parcel order.
- `algorithm_mode` (`str`) (default: `'optimized'`) — Implementation mode: ``"optimized"`` (default, per-box gas reuse, fused expected survival, tiled sink reduction, and reused scratch) or ``"reference"`` (textbook per-slot kernels).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L234-L303)

### particula.gpu.statistical_loss.WarpStatisticalLoss._field

*method*

```python
def _field(value, name)
```

Bind scalar or per-box fp64 forcing on the selected device.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L373-L394)

### particula.gpu.statistical_loss.WarpStatisticalLoss._field_into

*method*

```python
def _field_into(value, name, target)
```

Bind scalar, host, or device fp64 forcing reusing target buffer.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L348-L371)

### particula.gpu.statistical_loss.WarpStatisticalLoss._forcing

*method*

```python
def _forcing(temperature, pressure, gas, dilution, *, cache=None)
```

Bind parcel forcing and validate the mutable gas destination.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L396-L425)

### particula.gpu.statistical_loss.WarpStatisticalLoss._get_opt_scratch

*method*

```python
def _get_opt_scratch(gas_shape)
```

Allocate or reuse device scratch for algorithm_mode='optimized'.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L305-L346)

### particula.gpu.statistical_loss.WarpStatisticalLoss.checkpoint_state

*method*

```python
def checkpoint_state()
```

Export detached numeric fields for exact continuation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L860-L883)

### particula.gpu.statistical_loss.WarpStatisticalLoss.from_checkpoint_state

*method* · *classmethod*

```python
def from_checkpoint_state(state, *, device)
```

Restore member geometry, survivors and RNG continuation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L891-L909)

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
- `gas_concentration` (`wp.array`) — Contiguous float64 device array of shape (boxes, gases) [kg/m³]. Use (boxes, 0) for particles alone. Only dilution modifies this array.

**Returns**

- `sink` (`dict`) — Removed physical number, water mass [kg] and signed charge [elementary charges] per box, plus dry species mass [kg] by box and species and gas mass [kg] by box and gas.

**Raises**

- `ValueError` — For invalid forcing, configuration, inventory or
unsupported sampling conditions.
- `OverflowError` — If a box exhausts its sampling counter.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L427-L836)

### particula.gpu.statistical_loss.WarpStatisticalLoss.to_cpu

*method*

```python
def to_cpu()
```

Return a native population with its clocks, RNG and live flanks.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L838-L858)

### particula.gpu.statistical_loss.WarpStatisticalLoss.validate_checkpoint_state

*method* · *staticmethod*

```python
def validate_checkpoint_state(state)
```

Validate the checkpoint on the host and return its box count.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L885-L889)

## particula.gpu.statistical_loss._chamber

*function*

```python
def _chamber(process, dilution)
```

Copy validated physical chamber constants, preserving signed fields.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L33-L35)

## particula.gpu.statistical_loss._check_status

*function*

```python
def _check_status(codes)
```

Raise a physical or RNG error before publishing a staged operation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L116-L134)

## particula.gpu.statistical_loss._loss_configuration

*function*

```python
def _loss_configuration(process, dilution)
```

Retain the neutral geometry before a cylinder maps to a box.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L38-L73)

## particula.gpu.statistical_loss._read_state

*function*

```python
def _read_state(state)
```

Reconstruct host geometry and validate device ledger coordinates.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L137-L228)

## particula.gpu.statistical_loss._record_loss

*function*

```python
def _record_loss(values, gas, dilution, geometry, stochastic, *, optimized, fused_depth=None)
```

Use the accepted host ledger without reading any more device state.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L76-L113)

## particula.gpu.statistical_loss._validate_algorithm_mode

*function*

```python
def _validate_algorithm_mode(algorithm_mode)
```

Validate statistical loss algorithm_mode.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_loss.py#L23-L30)
