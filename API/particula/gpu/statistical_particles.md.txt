# particula.gpu.statistical_particles

*module*

Fixed-capacity resident statistical storage on Warp CPU and CUDA.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L1-L1)

## particula.gpu.statistical_particles.WarpStatisticalParticleData

*class* · *dataclass*

```python
class WarpStatisticalParticleData
```

Unified fixed-capacity resident GPU carrier for statistical particles.

Owns the fixed-capacity ``resident`` Warp struct (for capture-safe stepping
without host dict flattening or buffer reallocation) alongside detached
archive fields for bit-for-bit CPU round-trip restoration.

**Attributes**

- `header` (`dict`) — CPU archive metadata, including box IDs and dry species order.
- `arrays` (`dict`) — Owned, flat Warp arrays keyed by archive field name.
- `shapes` (`dict`) — Original NumPy shapes, including scalars and empty axes.
- `device` (`str`) — Canonical Warp device name on which the arrays reside.
- `resident` (`WarpStatisticalResidentState`) — Fixed-capacity ``WarpStatisticalResidentState`` struct.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L180-L356)

### particula.gpu.statistical_particles.WarpStatisticalParticleData.arrays

*attribute* · *instance attribute*

```python
arrays: dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L197-L197)

### particula.gpu.statistical_particles.WarpStatisticalParticleData.device

*attribute* · *instance attribute*

```python
device: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L199-L199)

### particula.gpu.statistical_particles.WarpStatisticalParticleData.header

*attribute* · *instance attribute*

```python
header: dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L196-L196)

### particula.gpu.statistical_particles.WarpStatisticalParticleData.resident

*attribute* · *instance attribute*

```python
resident: WarpStatisticalResidentState
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L200-L200)

### particula.gpu.statistical_particles.WarpStatisticalParticleData.shapes

*attribute* · *instance attribute*

```python
shapes: dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L198-L198)

### particula.gpu.statistical_particles.WarpStatisticalParticleData.buffer_capacity

*property*

```python
buffer_capacity: int
```

Buffer row capacity per box (roles 1-3).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L218-L220)

### particula.gpu.statistical_particles.WarpStatisticalParticleData.capacity

*property*

```python
capacity: int
```

Core row capacity per box.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L213-L215)

### particula.gpu.statistical_particles.WarpStatisticalParticleData.n_boxes

*property*

```python
n_boxes: int
```

Number of physical boxes in this resident batch.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L203-L205)

### particula.gpu.statistical_particles.WarpStatisticalParticleData.n_species

*property*

```python
n_species: int
```

Number of dry particle species.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L208-L210)

### particula.gpu.statistical_particles.WarpStatisticalParticleData.row_capacity

*property*

```python
row_capacity: int
```

Total fixed row capacity (core + buffer) per box.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L223-L225)

### particula.gpu.statistical_particles.WarpStatisticalParticleData.subgroup_capacity

*property*

```python
subgroup_capacity: int
```

Fixed subgroup slot capacity per box.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L228-L230)

### particula.gpu.statistical_particles.WarpStatisticalParticleData.__init__

*method*

```python
def __init__(header: dict, arrays: dict, shapes: dict, device: str, resident: WarpStatisticalResidentState) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L0-L0)

### particula.gpu.statistical_particles.WarpStatisticalParticleData.activate_buffer_slot

*method*

```python
def activate_buffer_slot(box: int, *, row_slot: int, subgroup_slot: int, row_id: int, role: int, weight: float, count: float, charge: int, diameter: float, water: float, dry_species: np.ndarray) -> None
```

Activate an inactive buffer slot in place without reallocation.

**Parameters**

- `box` (`int`) — Positional box index.
- `row_slot` (`int`) — Free slot index in ``0 .. row_capacity - 1``.
- `subgroup_slot` (`int`) — Free subgroup slot in ``0 .. subgroup_capacity - 1``.
- `row_id` (`int`) — Nonnegative row identifier.
- `role` (`int`) — Buffer role code in ``1..3``.
- `weight` (`float`) — Positive physical source multiplicity.
- `count` (`float`) — Positive unit-weight subgroup count.
- `charge` (`int`) — Signed elementary charge per member.
- `diameter` (`float`) — Representative dry diameter in metres.
- `water` (`float`) — Unit-weight liquid water mass (kg).
- `dry_species` (`np.ndarray`) — Unit-weight dry species masses (kg), shape ``(S,)``.

**Raises**

- `ValueError` — Slot indices, role or device occupancy check failed.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L253-L356)

### particula.gpu.statistical_particles.WarpStatisticalParticleData.reduce_inventory

*method*

```python
def reduce_inventory() -> dict[str, np.ndarray]
```

Reduce extensive inventories on device into bounded scratch.

**Returns**

- (`dict[str, np.ndarray]`) — Detached NumPy dictionary with ``number``, ``water``, ``charge``
- (`dict[str, np.ndarray]`) — and ``species_mass`` arrays in box order.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L232-L251)

## particula.gpu.statistical_particles.WarpStatisticalResidentState

*class*

```python
class WarpStatisticalResidentState
```

Fixed-capacity, capture-compatible resident device layout per box batch.

Core rows occupy indices ``0 .. capacity - 1`` (role 0) and buffer rows
occupy up to ``buffer_capacity`` additional slots (roles 1-3) within the
shared ``row_capacity = capacity + buffer_capacity`` axis. Inactive buffer
slots can be activated in place without reallocating any device array.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L31-L75)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.active_rows

*attribute* · *instance attribute*

```python
active_rows: wp.array(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L63-L63)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.active_subgroups

*attribute* · *instance attribute*

```python
active_subgroups: wp.array(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L64-L64)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.allocation

*attribute* · *instance attribute*

```python
allocation: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L61-L61)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.box_mutated

*attribute* · *instance attribute*

```python
box_mutated: wp.array(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L65-L65)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.buffer_capacity

*attribute* · *instance attribute*

```python
buffer_capacity: wp.int32
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L73-L73)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.capacity

*attribute* · *instance attribute*

```python
capacity: wp.int32
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L72-L72)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.clock

*attribute* · *instance attribute*

```python
clock: wp.array(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L60-L60)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.density

*attribute* · *instance attribute*

```python
density: wp.array(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L58-L58)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.n_boxes

*attribute* · *instance attribute*

```python
n_boxes: wp.int32
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L70-L70)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.n_species

*attribute* · *instance attribute*

```python
n_species: wp.int32
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L71-L71)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.registry

*attribute* · *instance attribute*

```python
registry: wp.array(dtype=wp.int64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L59-L59)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.rng

*attribute* · *instance attribute*

```python
rng: wp.array2d(dtype=wp.uint64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L62-L62)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.row_capacity

*attribute* · *instance attribute*

```python
row_capacity: wp.int32
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L74-L74)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.row_dry_species

*attribute* · *instance attribute*

```python
row_dry_species: wp.array3d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L47-L47)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.row_ids

*attribute* · *instance attribute*

```python
row_ids: wp.array2d(dtype=wp.int64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L44-L44)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.row_occupied

*attribute* · *instance attribute*

```python
row_occupied: wp.array2d(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L41-L41)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.row_role

*attribute* · *instance attribute*

```python
row_role: wp.array2d(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L43-L43)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.row_total_dry

*attribute* · *instance attribute*

```python
row_total_dry: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L45-L45)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.row_water

*attribute* · *instance attribute*

```python
row_water: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L46-L46)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.row_weight

*attribute* · *instance attribute*

```python
row_weight: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L42-L42)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.scratch_inventory

*attribute* · *instance attribute*

```python
scratch_inventory: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L68-L68)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.scratch_status

*attribute* · *instance attribute*

```python
scratch_status: wp.array(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L67-L67)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.subgroup_capacity

*attribute* · *instance attribute*

```python
subgroup_capacity: wp.int32
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L75-L75)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.subgroup_charge

*attribute* · *instance attribute*

```python
subgroup_charge: wp.array2d(dtype=wp.int64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L52-L52)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.subgroup_count

*attribute* · *instance attribute*

```python
subgroup_count: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L51-L51)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.subgroup_diameter

*attribute* · *instance attribute*

```python
subgroup_diameter: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L53-L53)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.subgroup_dry_species

*attribute* · *instance attribute*

```python
subgroup_dry_species: wp.array3d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L55-L55)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.subgroup_occupied

*attribute* · *instance attribute*

```python
subgroup_occupied: wp.array2d(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L49-L49)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.subgroup_row

*attribute* · *instance attribute*

```python
subgroup_row: wp.array2d(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L50-L50)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.subgroup_water

*attribute* · *instance attribute*

```python
subgroup_water: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L54-L54)

### particula.gpu.statistical_particles.WarpStatisticalResidentState.volume

*attribute* · *instance attribute*

```python
volume: wp.array(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L57-L57)

## particula.gpu.statistical_particles._activate_buffer_slot_kernel

*function*

```python
def _activate_buffer_slot_kernel(state: WarpStatisticalResidentState, box: wp.int32, row_slot: wp.int32, subgroup_slot: wp.int32, row_id: wp.int64, role: wp.int32, weight: wp.float64, count: wp.float64, charge: wp.int64, diameter: wp.float64, water: wp.float64, dry_species: wp.array(dtype=wp.float64))
```

Activate a free buffer row and subgroup in place without reallocation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L112-L177)

## particula.gpu.statistical_particles._build_resident_state

*function*

```python
def _build_resident_state(data, *, device: str, subgroup_capacity: int | None = None) -> WarpStatisticalResidentState
```

Pack a validated CPU population into fixed-capacity resident buffers.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L359-L497)

## particula.gpu.statistical_particles._reduce_resident_inventory_kernel

*function*

```python
def _reduce_resident_inventory_kernel(state: WarpStatisticalResidentState)
```

Reduce extensive count, water, charge and dry species mass per box.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L78-L109)

## particula.gpu.statistical_particles._restore_mutated_box

*function*

```python
def _restore_mutated_box(state: WarpStatisticalResidentState, box_index: int, template: StatisticalParticleData, registry: np.ndarray, density: np.ndarray) -> StatisticalParticleBox
```

Reconstruct one CPU box directly from live resident device buffers.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L551-L667)

## particula.gpu.statistical_particles.from_warp_statistical_particles

*function*

```python
def from_warp_statistical_particles(data: WarpStatisticalParticleData)
```

Download statistical state and reconstruct its native CPU representation.

Unmutated boxes are restored bit-for-bit from detached archive fields; any
box mutated on device (for example via ``activate_buffer_slot``) is
reconstructed directly from the live fixed-capacity resident buffers.
Existing shape subgroups retain their diagnostic draw budgets across
changes in row weight. If a sum exceeds uint64, the original flanks
are retained for unchanged inventories.

**Parameters**

- `data` (`WarpStatisticalParticleData`) — Warp statistical population with resident buffers and metadata.

**Returns**

- Independent CPU statistical population with detached continuation
- arrays.

**Raises**

- `ValueError` — The reshaped arrays or schema violate the CPU
representation contract.
- `OverflowError` — A subgroup's combined diagnostic draw budget exceeds
uint64 and the live state no longer matches the saved flanks.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L670-L719)

## particula.gpu.statistical_particles.to_warp_statistical_particles

*function*

```python
def to_warp_statistical_particles(data, *, device, subgroup_capacity: int | None = None) -> WarpStatisticalParticleData
```

Copy fitted statistical state to a Warp device in fixed-capacity layout.

Allocates both the fixed-capacity resident ``WarpStatisticalResidentState``
struct (for capture-safe stepping across core and buffer axes) and detached
archive fields for bit-for-bit CPU round-trip parity.

**Parameters**

- `data` — Validated native CPU statistical population.
- `device` — Warp device identifier, for example ``cpu`` or ``cuda:0``.
- `subgroup_capacity` (`int | None`) (default: `None`) — Optional explicit fixed subgroup capacity per box.

**Returns**

- (`WarpStatisticalParticleData`) — Owned ``WarpStatisticalParticleData`` with zero host/device aliases.

**Raises**

- `ValueError` — The source population or subgroup capacity is invalid.
- `RuntimeError` — Warp cannot resolve the requested device.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_particles.py#L500-L548)
