# particula.gpu.statistical_source

*module*

Fixed-capacity statistical point sources on a selected Warp device.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L1-L1)

## particula.gpu.statistical_source._MIN_COUNT

*attribute* · *module attribute*

```python
_MIN_COUNT = wp.constant(wp.float64(MIN_POSITIVE_COUNT))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L32-L32)

## particula.gpu.statistical_source._SOURCE_BLOCK_DIM

*attribute* · *module attribute*

```python
_SOURCE_BLOCK_DIM = 256
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L33-L33)

## particula.gpu.statistical_source.WarpStatisticalSource

*class*

```python
class WarpStatisticalSource
```

Hold original shape geometry and device-resident point-source rows.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L302-L898)

### particula.gpu.statistical_source.WarpStatisticalSource._elapsed

*attribute* · *instance attribute*

```python
_elapsed = 0.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L336-L336)

### particula.gpu.statistical_source.WarpStatisticalSource._layout

*attribute* · *instance attribute*

```python
_layout = StatisticalSourceLayout.from_particles(particles)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L324-L324)

### particula.gpu.statistical_source.WarpStatisticalSource._opt_scratch

*attribute* · *instance attribute*

```python
_opt_scratch = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L337-L337)

### particula.gpu.statistical_source.WarpStatisticalSource._unit_volume

*attribute* · *instance attribute*

```python
_unit_volume = self._upload(np.ones(particles.n_boxes))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L335-L335)

### particula.gpu.statistical_source.WarpStatisticalSource._volume

*attribute* · *instance attribute*

```python
_volume = self._upload(self._layout.template.volume)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L334-L334)

### particula.gpu.statistical_source.WarpStatisticalSource.algorithm_mode

*attribute* · *instance attribute*

```python
algorithm_mode = algorithm_mode
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L322-L322)

### particula.gpu.statistical_source.WarpStatisticalSource.device

*attribute* · *instance attribute*

```python
device = str(wp.get_device(device))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L323-L323)

### particula.gpu.statistical_source.WarpStatisticalSource.__init__

*method*

```python
def __init__(particles, *, device, algorithm_mode='optimized')
```

Initialize a detached source table on the requested Warp device.

**Parameters**

- `particles` — Initial fitted or evolved statistical population.
- `device` — Concrete Warp device, for example "cuda:0".
- `algorithm_mode` (default: `'optimized'`) — Implementation mode: ``"optimized"`` (default, reusing preallocated device staging and demand buffers) or ``"reference"`` (fresh per-call buffer allocations).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L305-L337)

### particula.gpu.statistical_source.WarpStatisticalSource._assign_if_changed

*method*

```python
def _assign_if_changed(cache, key, arr, dtype)
```

Upload small host metadata only when its bytes actually change.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L428-L435)

### particula.gpu.statistical_source.WarpStatisticalSource._commit_staged

*method*

```python
def _commit_staged(staged)
```

Publish staged buffers atomically and recycle replaced arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L528-L556)

### particula.gpu.statistical_source.WarpStatisticalSource._gas_demand

*method*

```python
def _gas_demand(process, gas, environment, duration, per_event_mass)
```

Run the native activation or kinetic demand kernel on the device.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L603-L692)

### particula.gpu.statistical_source.WarpStatisticalSource._get_opt_scratch

*method*

```python
def _get_opt_scratch(gas_shape=None)
```

Allocate or reuse device staging and demand scratch buffers.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L343-L426)

### particula.gpu.statistical_source.WarpStatisticalSource._read_state

*method* · *staticmethod*

```python
def _read_state(state)
```

Validate slot provenance and vacancy before device upload.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L804-L869)

### particula.gpu.statistical_source.WarpStatisticalSource._stage

*method*

```python
def _stage(number, factor, member_mass, charge, limit)
```

Stage all device rows and reject the batch on exhaustion.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L437-L526)

### particula.gpu.statistical_source.WarpStatisticalSource._upload

*method*

```python
def _upload(values)
```

Copy a numeric array to the explicitly selected device.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L339-L341)

### particula.gpu.statistical_source.WarpStatisticalSource.checkpoint_state

*method*

```python
def checkpoint_state()
```

Export exact mutable slots, original geometry and elapsed seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L785-L802)

### particula.gpu.statistical_source.WarpStatisticalSource.emit

*method*

```python
def emit(number, member_mass, *, charge=0, maximum_slot_weight=DEFAULT_MAXIMUM_SLOT_WEIGHT)
```

Add external physical members without advancing time or debiting gas.

**Parameters**

- `number` — Physical counts, scalar or one per box.
- `member_mass` — Wet kg/member with water last, common or per box.
- `charge` (default: `0`) — Integer elementary charge per member, scalar or per box.
- `maximum_slot_weight` (default: `DEFAULT_MAXIMUM_SLOT_WEIGHT`) — Maximum physical count per receiving point row.

**Returns**

- Per-box admitted number, dry kg, water kg and charge.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L558-L601)

### particula.gpu.statistical_source.WarpStatisticalSource.from_checkpoint_state

*method* · *classmethod*

```python
def from_checkpoint_state(state, *, device)
```

Restore a validated fixed-capacity source ledger on a Warp device.

**Parameters**

- `state` — Mapping of source geometry, physical point slots and clock.
- `device` — Explicit Warp device.

**Returns**

- A direct source carrier that continues the saved slot order.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L881-L898)

### particula.gpu.statistical_source.WarpStatisticalSource.nucleate

*method*

```python
def nucleate(process, gas, environment, time_step)
```

Commit one gas-limited formation interval using device source slots.

**Parameters**

- `process` — Native activation or kinetic Nucleation configuration.
- `gas` — Host inventory (kg/m³) debited for admitted material.
- `environment` — Host parcel temperatures, pressure and saturation.
- `time_step` — Nonnegative interval in seconds.

**Returns**

- Admitted number, dry kg, water kg and charge per box.
- Host gas and device particles publish after capacity checks.

**Raises**

- `ValueError` — A custom source strategy has no device translation.
- `OverflowError` — The admitted count exceeds available slot capacity.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L694-L774)

### particula.gpu.statistical_source.WarpStatisticalSource.to_cpu

*method*

```python
def to_cpu()
```

Download source slots and restore an independent population.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L776-L783)

### particula.gpu.statistical_source.WarpStatisticalSource.validate_checkpoint_state

*method* · *classmethod*

```python
def validate_checkpoint_state(state)
```

Return physical box count after validating every checkpoint field.

**Parameters**

- `state` — Detached numeric arrays returned by checkpoint_state.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L871-L879)

## particula.gpu.statistical_source._admit_source

*function*

```python
def _admit_source(count: wp.array2d(dtype=wp.float64), mass: wp.array3d(dtype=wp.float64), charge: wp.array2d(dtype=wp.int64), point: wp.array2d(dtype=wp.bool), number: wp.array(dtype=wp.float64), factor: wp.array(dtype=wp.float64), member_mass: wp.array2d(dtype=wp.float64), source_charge: wp.array(dtype=wp.int64), limit: wp.float64, status: wp.array(dtype=wp.int32))
```

Deposit positive physical counts into matching points, then vacant rows.

Each box writes an independent candidate ledger. A nonzero status discards
all boxes before either particles or precursor inventory can be published.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L59-L115)

## particula.gpu.statistical_source._admit_source_tiled

*function*

```python
def _admit_source_tiled(count: wp.array2d(dtype=wp.float64), mass: wp.array3d(dtype=wp.float64), charge: wp.array2d(dtype=wp.int64), point: wp.array2d(dtype=wp.bool), number: wp.array(dtype=wp.float64), factor: wp.array(dtype=wp.float64), member_mass: wp.array2d(dtype=wp.float64), source_charge: wp.array(dtype=wp.int64), limit: wp.float64, status: wp.array(dtype=wp.int32))
```

Block-cooperative parallel search for matching and vacant source rows.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L118-L196)

## particula.gpu.statistical_source._commit_single_source_slot

*function*

```python
def _commit_single_source_slot(count: wp.array2d(dtype=wp.float64), mass: wp.array3d(dtype=wp.float64), charge: wp.array2d(dtype=wp.int64), member_mass: wp.array2d(dtype=wp.float64), source_charge: wp.array(dtype=wp.int64), plan_slot: wp.array(dtype=wp.int32), plan_total: wp.array(dtype=wp.float64))
```

Apply validated single-slot deposits in place across all boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L280-L299)

## particula.gpu.statistical_source._plan_single_source_slot_tiled

*function*

```python
def _plan_single_source_slot_tiled(count: wp.array2d(dtype=wp.float64), mass: wp.array3d(dtype=wp.float64), charge: wp.array2d(dtype=wp.int64), point: wp.array2d(dtype=wp.bool), number: wp.array(dtype=wp.float64), factor: wp.array(dtype=wp.float64), member_mass: wp.array2d(dtype=wp.float64), source_charge: wp.array(dtype=wp.int64), limit: wp.float64, plan_slot: wp.array(dtype=wp.int32), plan_total: wp.array(dtype=wp.float64), status: wp.array(dtype=wp.int32))
```

Read-only fast path planning single-slot deposit without buffer copies.

status codes: 0=planned (plan_slot=-1 means zero demand), 1=exhausted,
2=numeric range error, 3=needs multi-slot staged split.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L199-L277)

## particula.gpu.statistical_source._source_slot_matches

*function*

```python
def _source_slot_matches(stage: wp.int32, box: wp.int32, slot: wp.int32, count: wp.float64, mass: wp.array3d(dtype=wp.float64), charge: wp.array2d(dtype=wp.int64), member_mass: wp.array2d(dtype=wp.float64), source_charge: wp.array(dtype=wp.int64))
```

Select exact occupied points first, followed by vacant slots.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_source.py#L36-L56)
