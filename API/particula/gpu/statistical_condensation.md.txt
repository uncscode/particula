# particula.gpu.statistical_condensation

*module*

Explicit device binding for fixed-step statistical condensation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_condensation.py#L1-L1)

## particula.gpu.statistical_condensation.WarpStatisticalCondensation

*class*

```python
class WarpStatisticalCondensation
```

Own weighted shape nodes on one device for direct condensation calls.

Bind material and gas arrays against nodes using the usual direct kernel
contract. The original CPU population and source fits remain detached.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_condensation.py#L22-L119)

### particula.gpu.statistical_condensation.WarpStatisticalCondensation._elapsed

*attribute* · *instance attribute*

```python
_elapsed = 0.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_condensation.py#L62-L62)

### particula.gpu.statistical_condensation.WarpStatisticalCondensation.algorithm_mode

*attribute* · *instance attribute*

```python
algorithm_mode = algorithm_mode
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_condensation.py#L56-L56)

### particula.gpu.statistical_condensation.WarpStatisticalCondensation.nodes

*attribute* · *instance attribute*

```python
nodes = to_warp_particle_data(nodes, device=device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_condensation.py#L61-L61)

### particula.gpu.statistical_condensation.WarpStatisticalCondensation.resident

*attribute* · *instance attribute*

```python
resident = to_warp_statistical_particles(particles, device=device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_condensation.py#L57-L57)

### particula.gpu.statistical_condensation.WarpStatisticalCondensation.__init__

*method*

```python
def __init__(particles, *, device, water_index=None, flank_intervals=1, algorithm_mode='optimized')
```

Upload statistically weighted triangle endpoints once.

**Parameters**

- `particles` — Fitted or previously advanced native CPU population.
- `device` — Explicit Warp device identifier.
- `water_index` (default: `None`) — Liquid water material lane, default last.
- `flank_intervals` (default: `1`) — Minimum intervals per original triangle flank.
- `algorithm_mode` (default: `'optimized'`) — Kernel evaluation mode: ``"optimized"`` (default, fused proposal/gate/bound and block-cooperative reductions) or ``"reference"`` (textbook multi-stage kernels).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_condensation.py#L29-L62)

### particula.gpu.statistical_condensation.WarpStatisticalCondensation.step

*method*

```python
def step(gas, temperature, pressure, time_step, **options)
```

Advance the resident shape through four native condensation stages.

**Parameters**

- `gas` — Device-resident gas container.
- `temperature` — Scalar or per-box temperature (K), or None with an environment binding.
- `pressure` — Scalar or per-box pressure (Pa), or None with an environment binding.
- `time_step` — Total duration (s).
- `**options` (default: `{}`) — Native condensation configuration, species mapping and output buffers bound to this carrier's nodes.

**Returns**

- This carrier and the native per-node, per-material transfer (kg).
- Caller-supplied transfer storage retains its identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_condensation.py#L64-L109)

### particula.gpu.statistical_condensation.WarpStatisticalCondensation.to_cpu

*method*

```python
def to_cpu()
```

Synchronize and restore statistical rows, live flanks and clocks.

**Returns**

- Detached statistical population with CPU distribution diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_condensation.py#L111-L119)

## particula.gpu.statistical_condensation._bind_shape_diagnostics

*function*

```python
def _bind_shape_diagnostics(owner)
```

Bind a compact occupied-row reduction to native inventory diagnostics.

**Parameters**

- `owner` — Prepared statistical session with device-resident node counts.

**Returns**

- Callable producing physical inventories and the occupied row count.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_condensation.py#L144-L187)

## particula.gpu.statistical_condensation._count_occupied_rows

*function*

```python
def _count_occupied_rows(population: wp.array2d(dtype=wp.float64), slots: wp.array2d(dtype=wp.int32), offsets: wp.array2d(dtype=wp.int32), result: wp.array(dtype=wp.int32))
```

Count rows containing a surviving endpoint, once per statistical row.

**Parameters**

- `population` (`wp.array2d(dtype=wp.float64)`) — Physical multiplicity by box and evaluation point.
- `slots` (`wp.array2d(dtype=wp.int32)`) — Evaluation point indices sorted by row in each box.
- `offsets` (`wp.array2d(dtype=wp.int32)`) — Start and end offsets into slots for each statistical row.
- `result` (`wp.array(dtype=wp.int32)`) — Initially zero occupied row count per parcel.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_condensation.py#L122-L141)
