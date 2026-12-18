# particula.gpu.kernels._super_droplet_resident

*module*

Private GPU-resident fp64 Brownian window kernels for the dry G2 box.

This module implements an opt-in, fully device-resident execution engine for
the dry alternating neutral two-material G2 box (8192 represented members,
10 nm / 20 nm initial radii, density 1400 kg/m^3, 293 K, 101325 Pa, weights
1/2/4, 32/64 passes), supporting both single-box and concurrent multi-box
batched execution. The optimized path applies independent slices of a
Fisher-Yates shuffle in parallel and composes them in the original order.

Named numerical contract (``G2-resident-lattice-v1``):
- Single-particle Fuchs transport properties ``(r, D, |g|, v, log r)`` are
  precomputed once on a bounded integer volume-index lattice ``s = a + 8*b``
  for ``1 <= s <= max_volume_index`` using Particula's
  ``_get_brownian_transport`` on ``mass = s * m_A`` and
  ``radius = cbrt(3 * (s * m_A / rho) / (4 * pi))``, rather than re-evaluating
  ``_get_brownian_transport`` from accumulated fp64 species masses each pass.
  Any out-of-range volume index or off-lattice mass drift is explicitly
  rejected on device and triggers segment rollback.
- Ordered counts, ordered two-species masses, integer monomer tags, lattice
  indices, parallel chunked active-slot compaction, 16-bin grouped admission
  (0.25 ceiling), exact NumPy 2.3.4 PCG64 Fisher-Yates permutation (stable
  ascending active indices, bitmask rejection, persistent low/high 32-bit
  cache), uniform ``(uint64 >> 11) * 2**-53`` ticket consumption, disjoint
  tie-split updates, and parallel chunked Neumaier-compensated conservation
  checks all execute on device without per-pass host transfers, allocations,
  callbacks, or waits.
- Batched launches assign each independent box its own row of device buffers
  and a separate thread for sequential reductions and shuffle draws.
  All boxes share one read-only transport lattice.
- This is a distinct private opt-in numerical path and carries no inherited
  G2/G3/G6b qualification.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1-L1)

## particula.gpu.kernels._super_droplet_resident.ERROR_MESSAGES

*attribute* · *module attribute*

```python
ERROR_MESSAGES: dict[int, str] = {ERR_DEPLETED: 'depleted beyond the measured domain', ERR_INVALID_SLOT_STATE: 'invalid resident slot state', ERR_LATTICE_OUT_OF_RANGE: 'volume index outside bounded lattice or off-lattice mass', ERR_ADMISSION_NONFINITE: 'unrepresentable grouped Brownian kernel bound', ERR_ADMISSION_CEILING: 'grouped admission probability exceeds ceiling', ERR_ADMISSION_UNDERFLOW: 'grouped admission bound below float64 ticket spacing 2**-53', ERR_RNG_POOL_EXHAUSTED: 'bounded raw PCG64 pool exhausted on device', ERR_RATE_BOUNDS: 'unsupported Brownian pair kernel rate', ERR_PROB_BOUNDS: 'unsupported Brownian pair probability or ticket', ERR_CONSERVATION_COUNT: 'inconsistent represented member or monomer count', ERR_CONSERVATION_PASS: 'single-pass species mass or material volume conservation violated', ERR_CONSERVATION_DRIFT: 'cumulative species mass or material volume inventory drift'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L86-L107)

## particula.gpu.kernels._super_droplet_resident.ERR_ADMISSION_CEILING

*attribute* · *module attribute*

```python
ERR_ADMISSION_CEILING: int = 5
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L77-L77)

## particula.gpu.kernels._super_droplet_resident.ERR_ADMISSION_NONFINITE

*attribute* · *module attribute*

```python
ERR_ADMISSION_NONFINITE: int = 4
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L76-L76)

## particula.gpu.kernels._super_droplet_resident.ERR_ADMISSION_UNDERFLOW

*attribute* · *module attribute*

```python
ERR_ADMISSION_UNDERFLOW: int = 6
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L78-L78)

## particula.gpu.kernels._super_droplet_resident.ERR_CONSERVATION_COUNT

*attribute* · *module attribute*

```python
ERR_CONSERVATION_COUNT: int = 10
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L82-L82)

## particula.gpu.kernels._super_droplet_resident.ERR_CONSERVATION_DRIFT

*attribute* · *module attribute*

```python
ERR_CONSERVATION_DRIFT: int = 12
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L84-L84)

## particula.gpu.kernels._super_droplet_resident.ERR_CONSERVATION_PASS

*attribute* · *module attribute*

```python
ERR_CONSERVATION_PASS: int = 11
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L83-L83)

## particula.gpu.kernels._super_droplet_resident.ERR_DEPLETED

*attribute* · *module attribute*

```python
ERR_DEPLETED: int = 1
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L73-L73)

## particula.gpu.kernels._super_droplet_resident.ERR_INVALID_SLOT_STATE

*attribute* · *module attribute*

```python
ERR_INVALID_SLOT_STATE: int = 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L74-L74)

## particula.gpu.kernels._super_droplet_resident.ERR_LATTICE_OUT_OF_RANGE

*attribute* · *module attribute*

```python
ERR_LATTICE_OUT_OF_RANGE: int = 3
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L75-L75)

## particula.gpu.kernels._super_droplet_resident.ERR_PROB_BOUNDS

*attribute* · *module attribute*

```python
ERR_PROB_BOUNDS: int = 9
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L81-L81)

## particula.gpu.kernels._super_droplet_resident.ERR_RATE_BOUNDS

*attribute* · *module attribute*

```python
ERR_RATE_BOUNDS: int = 8
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L80-L80)

## particula.gpu.kernels._super_droplet_resident.ERR_RNG_POOL_EXHAUSTED

*attribute* · *module attribute*

```python
ERR_RNG_POOL_EXHAUSTED: int = 7
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L79-L79)

## particula.gpu.kernels._super_droplet_resident._ADMISSION_CEILING

*attribute* · *module attribute*

```python
_ADMISSION_CEILING: float = 0.25
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L70-L70)

## particula.gpu.kernels._super_droplet_resident._BOX_BLOCK_STRIDE

*attribute* · *module attribute*

```python
_BOX_BLOCK_STRIDE: int = 256
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L68-L68)

## particula.gpu.kernels._super_droplet_resident._CUDA_CONTEXT_RESERVE_BYTES

*attribute* · *module attribute*

```python
_CUDA_CONTEXT_RESERVE_BYTES: int = 514 * 2 ** 20
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L129-L129)

## particula.gpu.kernels._super_droplet_resident._DENSITY

*attribute* · *module attribute*

```python
_DENSITY: float = 1400.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L51-L51)

## particula.gpu.kernels._super_droplet_resident._INIT_MEMBERS

*attribute* · *module attribute*

```python
_INIT_MEMBERS: int = 8192
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L54-L54)

## particula.gpu.kernels._super_droplet_resident._INIT_MONOMERS_A

*attribute* · *module attribute*

```python
_INIT_MONOMERS_A: int = 4096
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L55-L55)

## particula.gpu.kernels._super_droplet_resident._INIT_MONOMERS_B

*attribute* · *module attribute*

```python
_INIT_MONOMERS_B: int = 4096
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L56-L56)

## particula.gpu.kernels._super_droplet_resident._INIT_SPECIES_0

*attribute* · *module attribute*

```python
_INIT_SPECIES_0: float = _INIT_MONOMERS_A * _MASS_A
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L57-L57)

## particula.gpu.kernels._super_droplet_resident._INIT_SPECIES_1

*attribute* · *module attribute*

```python
_INIT_SPECIES_1: float = _INIT_MONOMERS_B * _MASS_B
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L58-L58)

## particula.gpu.kernels._super_droplet_resident._INIT_VOLUME

*attribute* · *module attribute*

```python
_INIT_VOLUME: float = _INIT_SPECIES_0 + _INIT_SPECIES_1 / _DENSITY
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L59-L59)

## particula.gpu.kernels._super_droplet_resident._KERNELS_PER_PASS

*attribute* · *module attribute*

```python
_KERNELS_PER_PASS: int = 9
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L133-L133)

## particula.gpu.kernels._super_droplet_resident._MASS_A

*attribute* · *module attribute*

```python
_MASS_A: float = 4.0 * pi / 3.0 * _DENSITY * 1e-08 ** 3
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L52-L52)

## particula.gpu.kernels._super_droplet_resident._MASS_B

*attribute* · *module attribute*

```python
_MASS_B: float = 8.0 * _MASS_A
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L53-L53)

## particula.gpu.kernels._super_droplet_resident._MAX_ALLOWED_VOLUME_INDEX

*attribute* · *module attribute*

```python
_MAX_ALLOWED_VOLUME_INDEX: int = _INIT_MONOMERS_A + 8 * _INIT_MONOMERS_B
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L61-L61)

## particula.gpu.kernels._super_droplet_resident._MAX_VRAM_CAP_BYTES

*attribute* · *module attribute*

```python
_MAX_VRAM_CAP_BYTES: int = 4 * 2 ** 30
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L130-L130)

## particula.gpu.kernels._super_droplet_resident._N_CHUNKS

*attribute* · *module attribute*

```python
_N_CHUNKS: int = 128
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L64-L64)

## particula.gpu.kernels._super_droplet_resident._N_SHUFFLE_CHUNKS

*attribute* · *module attribute*

```python
_N_SHUFFLE_CHUNKS: int = 16
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L135-L135)

## particula.gpu.kernels._super_droplet_resident._PASS_F64_LEN

*attribute* · *module attribute*

```python
_PASS_F64_LEN: int = 5
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L126-L126)

## particula.gpu.kernels._super_droplet_resident._PASS_I32_LEN

*attribute* · *module attribute*

```python
_PASS_I32_LEN: int = 6
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L123-L123)

## particula.gpu.kernels._super_droplet_resident._PI_FAILED_PASS

*attribute* · *module attribute*

```python
_PI_FAILED_PASS: int = 5
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L122-L122)

## particula.gpu.kernels._super_droplet_resident._PI_STATUS

*attribute* · *module attribute*

```python
_PI_STATUS: int = 4
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L121-L121)

## particula.gpu.kernels._super_droplet_resident._PREFLIGHT_KERNELS_PER_SEGMENT

*attribute* · *module attribute*

```python
_PREFLIGHT_KERNELS_PER_SEGMENT: int = 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L132-L132)

## particula.gpu.kernels._super_droplet_resident._RNG_STATE_LEN

*attribute* · *module attribute*

```python
_RNG_STATE_LEN: int = 4
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L117-L117)

## particula.gpu.kernels._super_droplet_resident._TOTALS_F64_LEN

*attribute* · *module attribute*

```python
_TOTALS_F64_LEN: int = 3
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L114-L114)

## particula.gpu.kernels._super_droplet_resident._TOTALS_I64_LEN

*attribute* · *module attribute*

```python
_TOTALS_I64_LEN: int = 4
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L111-L111)

## particula.gpu.kernels._super_droplet_resident._VOLUME

*attribute* · *module attribute*

```python
_VOLUME: float = 8192.0 / 10000000000000.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L50-L50)

## particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState

*class*

```python
class _ResidentBatchDeviceState
```

Device-resident buffers and launch lists for a batch of G2 boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1386-L1880)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._admit_shuffle_inputs

*attribute* · *instance attribute*

```python
_admit_shuffle_inputs = [self._optimized, self.swap_j, _VOLUME, self.h, pi, self.ceiling, self.pool_size, self.raw_pool, self.active_slots, self.group_sizes, self.group_max, self._batch_rng_state, self._batch_totals_i64, self.pass_i32, self.pass_f64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1644-L1660)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._apply_swap_inputs

*attribute* · *instance attribute*

```python
_apply_swap_inputs = [self.swap_j, self.perm_chunks, self.pass_i32]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1666-L1670)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._batch_backup_mass

*attribute* · *instance attribute*

```python
_batch_backup_mass: Any = wp.empty_like(self._batch_mass)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1546-L1546)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._batch_backup_rng_state

*attribute* · *instance attribute*

```python
_batch_backup_rng_state: Any = wp.empty_like(self._batch_rng_state)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1550-L1550)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._batch_backup_tag_a

*attribute* · *instance attribute*

```python
_batch_backup_tag_a: Any = wp.empty_like(self._batch_tag_a)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1548-L1548)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._batch_backup_tag_b

*attribute* · *instance attribute*

```python
_batch_backup_tag_b: Any = wp.empty_like(self._batch_tag_b)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1549-L1549)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._batch_backup_totals_f64

*attribute* · *instance attribute*

```python
_batch_backup_totals_f64: Any = wp.empty_like(self._batch_totals_f64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1554-L1556)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._batch_backup_totals_i64

*attribute* · *instance attribute*

```python
_batch_backup_totals_i64: Any = wp.empty_like(self._batch_totals_i64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1551-L1553)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._batch_backup_vol_idx

*attribute* · *instance attribute*

```python
_batch_backup_vol_idx: Any = wp.empty_like(self._batch_vol_idx)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1547-L1547)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._batch_backup_w

*attribute* · *instance attribute*

```python
_batch_backup_w: Any = wp.empty_like(self._batch_w)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1545-L1545)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._batch_mass

*attribute* · *instance attribute*

```python
_batch_mass: Any = wp.array(masses, dtype=wp.float64, device=self.device, copy=True)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1444-L1446)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._batch_rng_state

*attribute* · *instance attribute*

```python
_batch_rng_state: Any = wp.array(init_rng, dtype=wp.int64, device=self.device, copy=True)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1524-L1526)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._batch_tag_a

*attribute* · *instance attribute*

```python
_batch_tag_a: Any = wp.array(tag_a, dtype=wp.int32, device=self.device, copy=True)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1450-L1452)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._batch_tag_b

*attribute* · *instance attribute*

```python
_batch_tag_b: Any = wp.array(tag_b, dtype=wp.int32, device=self.device, copy=True)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1453-L1455)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._batch_totals_f64

*attribute* · *instance attribute*

```python
_batch_totals_f64: Any = wp.array(init_tf, dtype=wp.float64, device=self.device, copy=True)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1530-L1532)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._batch_totals_i64

*attribute* · *instance attribute*

```python
_batch_totals_i64: Any = wp.array(init_ti, dtype=wp.int64, device=self.device, copy=True)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1527-L1529)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._batch_vol_idx

*attribute* · *instance attribute*

```python
_batch_vol_idx: Any = wp.array(vol_idx, dtype=wp.int32, device=self.device, copy=True)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1447-L1449)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._batch_w

*attribute* · *instance attribute*

```python
_batch_w: Any = wp.array(counts, dtype=wp.float64, device=self.device, copy=True)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1441-L1443)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._collide_inputs

*attribute* · *instance attribute*

```python
_collide_inputs = [self.max_volume_index, _VOLUME, self.h, pi, self._batch_w, self._batch_mass, self._batch_vol_idx, self._batch_tag_a, self._batch_tag_b, self.transport, self.raw_pool, self.active_slots, self._batch_rng_state, self._batch_totals_i64, self.pass_i32, self.pass_f64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1671-L1688)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._compact_inputs

*attribute* · *instance attribute*

```python
_compact_inputs = [self.chunk_len, self._batch_w, self._batch_vol_idx, self.transport, self.chunk_counts, self.chunk_offsets, self.active_slots, self.chunk_group_sizes, self.chunk_group_max, self.pass_i32, self.pass_f64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1623-L1635)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._dim_box_serial

*attribute* · *instance attribute*

```python
_dim_box_serial = (self.batch_size, _BOX_BLOCK_STRIDE)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1728-L1728)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._dim_chunks

*attribute* · *instance attribute*

```python
_dim_chunks = (self.batch_size, _N_CHUNKS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1727-L1727)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._dim_groups

*attribute* · *instance attribute*

```python
_dim_groups = (self.batch_size, _BOX_BLOCK_STRIDE)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1729-L1729)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._dim_pairs

*attribute* · *instance attribute*

```python
_dim_pairs = (self.batch_size, self.max_pairs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1735-L1735)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._dim_shuffle_chunks

*attribute* · *instance attribute*

```python
_dim_shuffle_chunks = (self.batch_size * _N_SHUFFLE_CHUNKS, _BOX_BLOCK_STRIDE)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1731-L1734)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._dim_slots

*attribute* · *instance attribute*

```python
_dim_slots = (self.batch_size, self.n_slots)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1730-L1730)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._finalize_inputs

*attribute* · *instance attribute*

```python
_finalize_inputs = [_N_CHUNKS, _INIT_SPECIES_0, _INIT_SPECIES_1, _INIT_VOLUME, self.chunk_counts, self.chunk_offsets, self.chunk_min_lr, self.chunk_max_lr, self.chunk_val_i64, self.chunk_val_f64, self._batch_totals_i64, self._batch_totals_f64, self.pass_i32, self.pass_f64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1710-L1725)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._host_mass

*attribute* · *instance attribute*

```python
_host_mass: Any = wp.empty((self.batch_size, self.n_slots, 2), dtype=wp.float64, device='cpu')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1592-L1594)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._host_pass_i32

*attribute* · *instance attribute*

```python
_host_pass_i32: Any = wp.empty(self.batch_size * _PASS_I32_LEN, dtype=wp.int32, device='cpu')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1577-L1579)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._host_rng_state

*attribute* · *instance attribute*

```python
_host_rng_state: Any = wp.empty((self.batch_size, _RNG_STATE_LEN), dtype=wp.int64, device='cpu')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1586-L1588)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._host_totals_f64

*attribute* · *instance attribute*

```python
_host_totals_f64: Any = wp.empty((self.batch_size, _TOTALS_F64_LEN), dtype=wp.float64, device='cpu')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1583-L1585)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._host_totals_i64

*attribute* · *instance attribute*

```python
_host_totals_i64: Any = wp.empty((self.batch_size, _TOTALS_I64_LEN), dtype=wp.int64, device='cpu')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1580-L1582)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._host_w

*attribute* · *instance attribute*

```python
_host_w: Any = wp.empty((self.batch_size, self.n_slots), dtype=wp.float64, device='cpu')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1589-L1591)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._optimized

*attribute* · *instance attribute*

```python
_optimized = optimized
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1405-L1405)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._perm_inputs

*attribute* · *instance attribute*

```python
_perm_inputs = [self.active_slots, self.perm_chunks, self.pass_i32]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1661-L1665)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._prefix_inputs

*attribute* · *instance attribute*

```python
_prefix_inputs = [_N_CHUNKS, self.chunk_counts, self.chunk_offsets, self.chunk_min_lr, self.chunk_max_lr, self._batch_totals_i64, self.pass_i32, self.pass_f64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1613-L1622)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._preflight_ready

*attribute* · *instance attribute*

```python
_preflight_ready: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1736-L1736)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._reduce_groups_inputs

*attribute* · *instance attribute*

```python
_reduce_groups_inputs = [_N_CHUNKS, self.chunk_group_sizes, self.chunk_group_max, self.group_sizes, self.group_max, self.pass_i32]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1636-L1643)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._scan_inputs

*attribute* · *instance attribute*

```python
_scan_inputs = [self.chunk_len, float(self.weight), self.max_volume_index, self._batch_w, self._batch_mass, self._batch_vol_idx, self._batch_tag_a, self._batch_tag_b, self.transport, self.chunk_counts, self.chunk_min_lr, self.chunk_max_lr, self._batch_totals_i64, self.pass_i32]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1597-L1612)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState._validate_chunks_inputs

*attribute* · *instance attribute*

```python
_validate_chunks_inputs = [self.chunk_len, float(self.weight), self.max_volume_index, _DENSITY, _MASS_A, _MASS_B, self._batch_w, self._batch_mass, self._batch_vol_idx, self._batch_tag_a, self._batch_tag_b, self.transport, self.chunk_counts, self.chunk_min_lr, self.chunk_max_lr, self.chunk_val_i64, self.chunk_val_f64, self._batch_totals_i64, self.pass_i32]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1689-L1709)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.active_slots

*attribute* · *instance attribute*

```python
active_slots: Any = wp.zeros((self.batch_size, self.n_slots), dtype=wp.int32, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1464-L1466)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.allocated_bytes

*attribute* · *instance attribute*

```python
allocated_bytes = _estimate_device_bytes(self.n_slots, self.max_volume_index, self.pool_size, batch_size=self.batch_size)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1430-L1435)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.backup_mass

*attribute* · *instance attribute*

```python
backup_mass: Any = self._batch_backup_mass
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1568-L1568)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.backup_rng_state

*attribute* · *instance attribute*

```python
backup_rng_state: Any = self._batch_backup_rng_state
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1572-L1572)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.backup_tag_a

*attribute* · *instance attribute*

```python
backup_tag_a: Any = self._batch_backup_tag_a
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1570-L1570)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.backup_tag_b

*attribute* · *instance attribute*

```python
backup_tag_b: Any = self._batch_backup_tag_b
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1571-L1571)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.backup_totals_f64

*attribute* · *instance attribute*

```python
backup_totals_f64: Any = self._batch_backup_totals_f64
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1574-L1574)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.backup_totals_i64

*attribute* · *instance attribute*

```python
backup_totals_i64: Any = self._batch_backup_totals_i64
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1573-L1573)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.backup_vol_idx

*attribute* · *instance attribute*

```python
backup_vol_idx: Any = self._batch_backup_vol_idx
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1569-L1569)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.backup_w

*attribute* · *instance attribute*

```python
backup_w: Any = self._batch_backup_w
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1567-L1567)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.batch_size

*attribute* · *instance attribute*

```python
batch_size = int(counts.shape[0])
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1409-L1409)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.ceiling

*attribute* · *instance attribute*

```python
ceiling = float(ceiling)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1429-L1429)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.chunk_counts

*attribute* · *instance attribute*

```python
chunk_counts: Any = wp.zeros((self.batch_size, _N_CHUNKS), dtype=wp.int32, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1481-L1483)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.chunk_group_max

*attribute* · *instance attribute*

```python
chunk_group_max: Any = wp.zeros((self.batch_size, _N_CHUNKS * 16, 5), dtype=wp.float64, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1498-L1502)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.chunk_group_sizes

*attribute* · *instance attribute*

```python
chunk_group_sizes: Any = wp.zeros((self.batch_size, _N_CHUNKS, 16), dtype=wp.int32, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1493-L1497)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.chunk_len

*attribute* · *instance attribute*

```python
chunk_len = self.n_slots // _N_CHUNKS
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1423-L1423)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.chunk_max_lr

*attribute* · *instance attribute*

```python
chunk_max_lr: Any = wp.zeros((self.batch_size, _N_CHUNKS), dtype=wp.float64, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1490-L1492)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.chunk_min_lr

*attribute* · *instance attribute*

```python
chunk_min_lr: Any = wp.zeros((self.batch_size, _N_CHUNKS), dtype=wp.float64, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1487-L1489)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.chunk_offsets

*attribute* · *instance attribute*

```python
chunk_offsets: Any = wp.zeros((self.batch_size, _N_CHUNKS), dtype=wp.int32, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1484-L1486)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.chunk_val_f64

*attribute* · *instance attribute*

```python
chunk_val_f64: Any = wp.zeros((self.batch_size, _N_CHUNKS, 3), dtype=wp.float64, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1506-L1510)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.chunk_val_i64

*attribute* · *instance attribute*

```python
chunk_val_i64: Any = wp.zeros((self.batch_size, _N_CHUNKS, 3), dtype=wp.int64, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1503-L1505)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.device

*attribute* · *instance attribute*

```python
device = _device()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1406-L1406)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.group_max

*attribute* · *instance attribute*

```python
group_max: Any = wp.zeros((self.batch_size, 16, 5), dtype=wp.float64, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1478-L1480)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.group_sizes

*attribute* · *instance attribute*

```python
group_sizes: Any = wp.zeros((self.batch_size, 16), dtype=wp.int32, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1475-L1477)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.h

*attribute* · *instance attribute*

```python
h = float(h)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1428-L1428)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.mass

*attribute* · *instance attribute*

```python
mass: Any = self._batch_mass
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1560-L1560)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.max_pairs

*attribute* · *instance attribute*

```python
max_pairs = self.n_slots // 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1424-L1424)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.max_volume_index

*attribute* · *instance attribute*

```python
max_volume_index = int(max_volume_index)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1425-L1425)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.n_slots

*attribute* · *instance attribute*

```python
n_slots = int(counts.shape[1])
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1410-L1410)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.pass_f64

*attribute* · *instance attribute*

```python
pass_f64: Any = wp.zeros((self.batch_size, _PASS_F64_LEN), dtype=wp.float64, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1538-L1542)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.pass_i32

*attribute* · *instance attribute*

```python
pass_i32: Any = wp.zeros(self.batch_size * _PASS_I32_LEN, dtype=wp.int32, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1533-L1537)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.perm_chunks

*attribute* · *instance attribute*

```python
perm_chunks: Any = wp.empty((self.batch_size, _N_SHUFFLE_CHUNKS, self.n_slots), dtype=wp.int32, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1470-L1474)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.pool_size

*attribute* · *instance attribute*

```python
pool_size = int(raw_pool.shape[1])
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1426-L1426)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.raw_pool

*attribute* · *instance attribute*

```python
raw_pool: Any = wp.array(raw_pool, dtype=wp.uint64, device=self.device, copy=True)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1459-L1461)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.rng_state

*attribute* · *instance attribute*

```python
rng_state: Any = self._batch_rng_state
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1564-L1564)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.swap_j

*attribute* · *instance attribute*

```python
swap_j: Any = wp.empty((self.batch_size, self.n_slots), dtype=wp.int32, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1467-L1469)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.tag_a

*attribute* · *instance attribute*

```python
tag_a: Any = self._batch_tag_a
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1562-L1562)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.tag_b

*attribute* · *instance attribute*

```python
tag_b: Any = self._batch_tag_b
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1563-L1563)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.totals_f64

*attribute* · *instance attribute*

```python
totals_f64: Any = self._batch_totals_f64
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1566-L1566)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.totals_i64

*attribute* · *instance attribute*

```python
totals_i64: Any = self._batch_totals_i64
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1565-L1565)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.transport

*attribute* · *instance attribute*

```python
transport: Any = wp.array(transport_host, dtype=wp.float64, device=self.device, copy=True)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1456-L1458)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.vol_idx

*attribute* · *instance attribute*

```python
vol_idx: Any = self._batch_vol_idx
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1561-L1561)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.w

*attribute* · *instance attribute*

```python
w: Any = self._batch_w
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1559-L1559)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.weight

*attribute* · *instance attribute*

```python
weight = int(weight)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1427-L1427)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.__init__

*method*

```python
def __init__(counts: NDArray[np.float64], masses: NDArray[np.float64], vol_idx: NDArray[np.int32], tag_a: NDArray[np.int32], tag_b: NDArray[np.int32], raw_pool: NDArray[np.uint64], weight: int, h: float, max_volume_index: int, ceiling: float = _ADMISSION_CEILING, optimized: bool) -> None
```

Allocate and upload all batched device-resident state once.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1389-L1740)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.enqueue_pass

*method*

```python
def enqueue_pass() -> None
```

Queue one resident pass, reusing carried exit scan in-segment.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1773-L1843)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.read_snapshot_arrays

*method*

```python
def read_snapshot_arrays() -> tuple[NDArray[np.float64], NDArray[np.float64]]
```

Borrow staging views until the next snapshot. Copy each row.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1870-L1880)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.reset_segment_preflight

*method*

```python
def reset_segment_preflight() -> None
```

Require full chunk scan/prefix preflight on the next pass.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1742-L1744)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.restore_backup

*method*

```python
def restore_backup() -> None
```

Restore committed device state for all boxes after any error.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1758-L1771)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.save_backup

*method*

```python
def save_backup() -> None
```

Snapshot committed live device buffers into device backup buffers.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1746-L1756)

### particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState.sync_and_read_batch_status

*method*

```python
def sync_and_read_batch_status() -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]]
```

Synchronize once at segment end and read compact batched status.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1845-L1868)

## particula.gpu.kernels._super_droplet_resident._ResidentDeviceState

*class*

```python
class _ResidentDeviceState(_ResidentBatchDeviceState)
```

Bases: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

Single-box view over the shared batched resident device state.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1883-L1964)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.active_slots

*attribute* · *instance attribute*

```python
active_slots = self.active_slots.reshape((self.n_slots))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1918-L1918)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.backup_mass

*attribute* · *instance attribute*

```python
backup_mass = self._batch_backup_mass.reshape((self.n_slots, 2))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1929-L1929)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.backup_rng_state

*attribute* · *instance attribute*

```python
backup_rng_state = self._batch_backup_rng_state.reshape((_RNG_STATE_LEN))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1935-L1937)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.backup_tag_a

*attribute* · *instance attribute*

```python
backup_tag_a = self._batch_backup_tag_a.reshape((self.n_slots))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1933-L1933)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.backup_tag_b

*attribute* · *instance attribute*

```python
backup_tag_b = self._batch_backup_tag_b.reshape((self.n_slots))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1934-L1934)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.backup_totals_f64

*attribute* · *instance attribute*

```python
backup_totals_f64 = self._batch_backup_totals_f64.reshape((_TOTALS_F64_LEN))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1941-L1943)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.backup_totals_i64

*attribute* · *instance attribute*

```python
backup_totals_i64 = self._batch_backup_totals_i64.reshape((_TOTALS_I64_LEN))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1938-L1940)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.backup_vol_idx

*attribute* · *instance attribute*

```python
backup_vol_idx = self._batch_backup_vol_idx.reshape((self.n_slots))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1930-L1932)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.backup_w

*attribute* · *instance attribute*

```python
backup_w = self._batch_backup_w.reshape((self.n_slots))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1928-L1928)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.mass

*attribute* · *instance attribute*

```python
mass = self._batch_mass.reshape((self.n_slots, 2))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1921-L1921)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.pass_f64

*attribute* · *instance attribute*

```python
pass_f64 = self.pass_f64.reshape((_PASS_F64_LEN))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1919-L1919)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.raw_pool

*attribute* · *instance attribute*

```python
raw_pool = self.raw_pool.reshape((self.pool_size))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1917-L1917)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.rng_state

*attribute* · *instance attribute*

```python
rng_state = self._batch_rng_state.reshape((_RNG_STATE_LEN))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1925-L1925)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.tag_a

*attribute* · *instance attribute*

```python
tag_a = self._batch_tag_a.reshape((self.n_slots))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1923-L1923)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.tag_b

*attribute* · *instance attribute*

```python
tag_b = self._batch_tag_b.reshape((self.n_slots))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1924-L1924)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.totals_f64

*attribute* · *instance attribute*

```python
totals_f64 = self._batch_totals_f64.reshape((_TOTALS_F64_LEN))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1927-L1927)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.totals_i64

*attribute* · *instance attribute*

```python
totals_i64 = self._batch_totals_i64.reshape((_TOTALS_I64_LEN))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1926-L1926)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.vol_idx

*attribute* · *instance attribute*

```python
vol_idx = self._batch_vol_idx.reshape((self.n_slots))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1922-L1922)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.w

*attribute* · *instance attribute*

```python
w = self._batch_w.reshape((self.n_slots))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1920-L1920)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._admit_shuffle_inputs

*attribute* · *instance attribute*

```python
_admit_shuffle_inputs = [self._optimized, self.swap_j, _VOLUME, self.h, pi, self.ceiling, self.pool_size, self.raw_pool, self.active_slots, self.group_sizes, self.group_max, self._batch_rng_state, self._batch_totals_i64, self.pass_i32, self.pass_f64]
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1644-L1660)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._apply_swap_inputs

*attribute* · *instance attribute*

```python
_apply_swap_inputs = [self.swap_j, self.perm_chunks, self.pass_i32]
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1666-L1670)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._batch_backup_mass

*attribute* · *instance attribute*

```python
_batch_backup_mass: Any = wp.empty_like(self._batch_mass)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1546-L1546)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._batch_backup_rng_state

*attribute* · *instance attribute*

```python
_batch_backup_rng_state: Any = wp.empty_like(self._batch_rng_state)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1550-L1550)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._batch_backup_tag_a

*attribute* · *instance attribute*

```python
_batch_backup_tag_a: Any = wp.empty_like(self._batch_tag_a)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1548-L1548)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._batch_backup_tag_b

*attribute* · *instance attribute*

```python
_batch_backup_tag_b: Any = wp.empty_like(self._batch_tag_b)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1549-L1549)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._batch_backup_totals_f64

*attribute* · *instance attribute*

```python
_batch_backup_totals_f64: Any = wp.empty_like(self._batch_totals_f64)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1554-L1556)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._batch_backup_totals_i64

*attribute* · *instance attribute*

```python
_batch_backup_totals_i64: Any = wp.empty_like(self._batch_totals_i64)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1551-L1553)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._batch_backup_vol_idx

*attribute* · *instance attribute*

```python
_batch_backup_vol_idx: Any = wp.empty_like(self._batch_vol_idx)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1547-L1547)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._batch_backup_w

*attribute* · *instance attribute*

```python
_batch_backup_w: Any = wp.empty_like(self._batch_w)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1545-L1545)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._batch_mass

*attribute* · *instance attribute*

```python
_batch_mass: Any = wp.array(masses, dtype=wp.float64, device=self.device, copy=True)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1444-L1446)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._batch_rng_state

*attribute* · *instance attribute*

```python
_batch_rng_state: Any = wp.array(init_rng, dtype=wp.int64, device=self.device, copy=True)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1524-L1526)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._batch_tag_a

*attribute* · *instance attribute*

```python
_batch_tag_a: Any = wp.array(tag_a, dtype=wp.int32, device=self.device, copy=True)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1450-L1452)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._batch_tag_b

*attribute* · *instance attribute*

```python
_batch_tag_b: Any = wp.array(tag_b, dtype=wp.int32, device=self.device, copy=True)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1453-L1455)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._batch_totals_f64

*attribute* · *instance attribute*

```python
_batch_totals_f64: Any = wp.array(init_tf, dtype=wp.float64, device=self.device, copy=True)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1530-L1532)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._batch_totals_i64

*attribute* · *instance attribute*

```python
_batch_totals_i64: Any = wp.array(init_ti, dtype=wp.int64, device=self.device, copy=True)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1527-L1529)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._batch_vol_idx

*attribute* · *instance attribute*

```python
_batch_vol_idx: Any = wp.array(vol_idx, dtype=wp.int32, device=self.device, copy=True)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1447-L1449)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._batch_w

*attribute* · *instance attribute*

```python
_batch_w: Any = wp.array(counts, dtype=wp.float64, device=self.device, copy=True)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1441-L1443)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._collide_inputs

*attribute* · *instance attribute*

```python
_collide_inputs = [self.max_volume_index, _VOLUME, self.h, pi, self._batch_w, self._batch_mass, self._batch_vol_idx, self._batch_tag_a, self._batch_tag_b, self.transport, self.raw_pool, self.active_slots, self._batch_rng_state, self._batch_totals_i64, self.pass_i32, self.pass_f64]
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1671-L1688)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._compact_inputs

*attribute* · *instance attribute*

```python
_compact_inputs = [self.chunk_len, self._batch_w, self._batch_vol_idx, self.transport, self.chunk_counts, self.chunk_offsets, self.active_slots, self.chunk_group_sizes, self.chunk_group_max, self.pass_i32, self.pass_f64]
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1623-L1635)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._dim_box_serial

*attribute* · *instance attribute*

```python
_dim_box_serial = (self.batch_size, _BOX_BLOCK_STRIDE)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1728-L1728)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._dim_chunks

*attribute* · *instance attribute*

```python
_dim_chunks = (self.batch_size, _N_CHUNKS)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1727-L1727)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._dim_groups

*attribute* · *instance attribute*

```python
_dim_groups = (self.batch_size, _BOX_BLOCK_STRIDE)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1729-L1729)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._dim_pairs

*attribute* · *instance attribute*

```python
_dim_pairs = (self.batch_size, self.max_pairs)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1735-L1735)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._dim_shuffle_chunks

*attribute* · *instance attribute*

```python
_dim_shuffle_chunks = (self.batch_size * _N_SHUFFLE_CHUNKS, _BOX_BLOCK_STRIDE)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1731-L1734)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._dim_slots

*attribute* · *instance attribute*

```python
_dim_slots = (self.batch_size, self.n_slots)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1730-L1730)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._finalize_inputs

*attribute* · *instance attribute*

```python
_finalize_inputs = [_N_CHUNKS, _INIT_SPECIES_0, _INIT_SPECIES_1, _INIT_VOLUME, self.chunk_counts, self.chunk_offsets, self.chunk_min_lr, self.chunk_max_lr, self.chunk_val_i64, self.chunk_val_f64, self._batch_totals_i64, self._batch_totals_f64, self.pass_i32, self.pass_f64]
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1710-L1725)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._host_mass

*attribute* · *instance attribute*

```python
_host_mass: Any = wp.empty((self.batch_size, self.n_slots, 2), dtype=wp.float64, device='cpu')
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1592-L1594)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._host_pass_i32

*attribute* · *instance attribute*

```python
_host_pass_i32: Any = wp.empty(self.batch_size * _PASS_I32_LEN, dtype=wp.int32, device='cpu')
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1577-L1579)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._host_rng_state

*attribute* · *instance attribute*

```python
_host_rng_state: Any = wp.empty((self.batch_size, _RNG_STATE_LEN), dtype=wp.int64, device='cpu')
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1586-L1588)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._host_totals_f64

*attribute* · *instance attribute*

```python
_host_totals_f64: Any = wp.empty((self.batch_size, _TOTALS_F64_LEN), dtype=wp.float64, device='cpu')
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1583-L1585)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._host_totals_i64

*attribute* · *instance attribute*

```python
_host_totals_i64: Any = wp.empty((self.batch_size, _TOTALS_I64_LEN), dtype=wp.int64, device='cpu')
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1580-L1582)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._host_w

*attribute* · *instance attribute*

```python
_host_w: Any = wp.empty((self.batch_size, self.n_slots), dtype=wp.float64, device='cpu')
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1589-L1591)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._optimized

*attribute* · *instance attribute*

```python
_optimized = optimized
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1405-L1405)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._perm_inputs

*attribute* · *instance attribute*

```python
_perm_inputs = [self.active_slots, self.perm_chunks, self.pass_i32]
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1661-L1665)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._prefix_inputs

*attribute* · *instance attribute*

```python
_prefix_inputs = [_N_CHUNKS, self.chunk_counts, self.chunk_offsets, self.chunk_min_lr, self.chunk_max_lr, self._batch_totals_i64, self.pass_i32, self.pass_f64]
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1613-L1622)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._preflight_ready

*attribute* · *instance attribute*

```python
_preflight_ready: bool = False
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1736-L1736)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._reduce_groups_inputs

*attribute* · *instance attribute*

```python
_reduce_groups_inputs = [_N_CHUNKS, self.chunk_group_sizes, self.chunk_group_max, self.group_sizes, self.group_max, self.pass_i32]
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1636-L1643)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._scan_inputs

*attribute* · *instance attribute*

```python
_scan_inputs = [self.chunk_len, float(self.weight), self.max_volume_index, self._batch_w, self._batch_mass, self._batch_vol_idx, self._batch_tag_a, self._batch_tag_b, self.transport, self.chunk_counts, self.chunk_min_lr, self.chunk_max_lr, self._batch_totals_i64, self.pass_i32]
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1597-L1612)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState._validate_chunks_inputs

*attribute* · *instance attribute*

```python
_validate_chunks_inputs = [self.chunk_len, float(self.weight), self.max_volume_index, _DENSITY, _MASS_A, _MASS_B, self._batch_w, self._batch_mass, self._batch_vol_idx, self._batch_tag_a, self._batch_tag_b, self.transport, self.chunk_counts, self.chunk_min_lr, self.chunk_max_lr, self.chunk_val_i64, self.chunk_val_f64, self._batch_totals_i64, self.pass_i32]
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1689-L1709)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.allocated_bytes

*attribute* · *instance attribute*

```python
allocated_bytes = _estimate_device_bytes(self.n_slots, self.max_volume_index, self.pool_size, batch_size=self.batch_size)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1430-L1435)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.batch_size

*attribute* · *instance attribute*

```python
batch_size = int(counts.shape[0])
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1409-L1409)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.ceiling

*attribute* · *instance attribute*

```python
ceiling = float(ceiling)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1429-L1429)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.chunk_counts

*attribute* · *instance attribute*

```python
chunk_counts: Any = wp.zeros((self.batch_size, _N_CHUNKS), dtype=wp.int32, device=self.device)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1481-L1483)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.chunk_group_max

*attribute* · *instance attribute*

```python
chunk_group_max: Any = wp.zeros((self.batch_size, _N_CHUNKS * 16, 5), dtype=wp.float64, device=self.device)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1498-L1502)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.chunk_group_sizes

*attribute* · *instance attribute*

```python
chunk_group_sizes: Any = wp.zeros((self.batch_size, _N_CHUNKS, 16), dtype=wp.int32, device=self.device)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1493-L1497)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.chunk_len

*attribute* · *instance attribute*

```python
chunk_len = self.n_slots // _N_CHUNKS
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1423-L1423)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.chunk_max_lr

*attribute* · *instance attribute*

```python
chunk_max_lr: Any = wp.zeros((self.batch_size, _N_CHUNKS), dtype=wp.float64, device=self.device)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1490-L1492)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.chunk_min_lr

*attribute* · *instance attribute*

```python
chunk_min_lr: Any = wp.zeros((self.batch_size, _N_CHUNKS), dtype=wp.float64, device=self.device)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1487-L1489)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.chunk_offsets

*attribute* · *instance attribute*

```python
chunk_offsets: Any = wp.zeros((self.batch_size, _N_CHUNKS), dtype=wp.int32, device=self.device)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1484-L1486)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.chunk_val_f64

*attribute* · *instance attribute*

```python
chunk_val_f64: Any = wp.zeros((self.batch_size, _N_CHUNKS, 3), dtype=wp.float64, device=self.device)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1506-L1510)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.chunk_val_i64

*attribute* · *instance attribute*

```python
chunk_val_i64: Any = wp.zeros((self.batch_size, _N_CHUNKS, 3), dtype=wp.int64, device=self.device)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1503-L1505)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.device

*attribute* · *instance attribute*

```python
device = _device()
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1406-L1406)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.group_max

*attribute* · *instance attribute*

```python
group_max: Any = wp.zeros((self.batch_size, 16, 5), dtype=wp.float64, device=self.device)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1478-L1480)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.group_sizes

*attribute* · *instance attribute*

```python
group_sizes: Any = wp.zeros((self.batch_size, 16), dtype=wp.int32, device=self.device)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1475-L1477)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.h

*attribute* · *instance attribute*

```python
h = float(h)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1428-L1428)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.max_pairs

*attribute* · *instance attribute*

```python
max_pairs = self.n_slots // 2
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1424-L1424)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.max_volume_index

*attribute* · *instance attribute*

```python
max_volume_index = int(max_volume_index)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1425-L1425)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.n_slots

*attribute* · *instance attribute*

```python
n_slots = int(counts.shape[1])
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1410-L1410)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.pass_i32

*attribute* · *instance attribute*

```python
pass_i32: Any = wp.zeros(self.batch_size * _PASS_I32_LEN, dtype=wp.int32, device=self.device)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1533-L1537)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.perm_chunks

*attribute* · *instance attribute*

```python
perm_chunks: Any = wp.empty((self.batch_size, _N_SHUFFLE_CHUNKS, self.n_slots), dtype=wp.int32, device=self.device)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1470-L1474)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.pool_size

*attribute* · *instance attribute*

```python
pool_size = int(raw_pool.shape[1])
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1426-L1426)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.swap_j

*attribute* · *instance attribute*

```python
swap_j: Any = wp.empty((self.batch_size, self.n_slots), dtype=wp.int32, device=self.device)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1467-L1469)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.transport

*attribute* · *instance attribute*

```python
transport: Any = wp.array(transport_host, dtype=wp.float64, device=self.device, copy=True)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1456-L1458)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.weight

*attribute* · *instance attribute*

```python
weight = int(weight)
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1427-L1427)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.__init__

*method*

```python
def __init__(counts: NDArray[np.float64], masses: NDArray[np.float64], vol_idx: NDArray[np.int32], tag_a: NDArray[np.int32], tag_b: NDArray[np.int32], raw_pool: NDArray[np.uint64], weight: int, h: float, max_volume_index: int, ceiling: float = _ADMISSION_CEILING, optimized: bool) -> None
```

Allocate and upload a single-box resident state (batch_size=1).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1886-L1943)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.sync_and_read_status

*method*

```python
def sync_and_read_status() -> tuple[int, int, NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]]
```

Synchronize once at segment end and read single-box status.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1945-L1964)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.enqueue_pass

*method*

```python
def enqueue_pass() -> None
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

Queue one resident pass, reusing carried exit scan in-segment.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1773-L1843)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.read_snapshot_arrays

*method*

```python
def read_snapshot_arrays() -> tuple[NDArray[np.float64], NDArray[np.float64]]
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

Borrow staging views until the next snapshot. Copy each row.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1870-L1880)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.reset_segment_preflight

*method*

```python
def reset_segment_preflight() -> None
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

Require full chunk scan/prefix preflight on the next pass.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1742-L1744)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.restore_backup

*method*

```python
def restore_backup() -> None
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

Restore committed device state for all boxes after any error.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1758-L1771)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.save_backup

*method*

```python
def save_backup() -> None
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

Snapshot committed live device buffers into device backup buffers.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1746-L1756)

### particula.gpu.kernels._super_droplet_resident._ResidentDeviceState.sync_and_read_batch_status

*method*

```python
def sync_and_read_batch_status() -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]]
```

Inherited from: `particula.gpu.kernels._super_droplet_resident._ResidentBatchDeviceState`

Synchronize once at segment end and read compact batched status.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1845-L1868)

## particula.gpu.kernels._super_droplet_resident._admit_and_shuffle_pass

*function*

```python
def _admit_and_shuffle_pass(optimized: wp.bool, swap_j: wp.array2d(dtype=wp.int32), volume: wp.float64, h: wp.float64, circle: wp.float64, ceiling: wp.float64, pool_size: wp.int64, raw_pool: wp.array2d(dtype=wp.uint64), active_slots: wp.array2d(dtype=wp.int32), group_sizes: wp.array2d(dtype=wp.int32), group_max: wp.array3d(dtype=wp.float64), rng_state: wp.array2d(dtype=wp.int64), totals_i64: wp.array2d(dtype=wp.int64), pass_i32: wp.array(dtype=wp.int32), pass_f64: wp.array2d(dtype=wp.float64))
```

Evaluate 16-bin grouped admission and run exact PCG64 Fisher-Yates.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L529-L762)

## particula.gpu.kernels._super_droplet_resident._apply_swap_chunks

*function*

```python
def _apply_swap_chunks(swap_j: wp.array2d(dtype=wp.int32), perm_chunks: wp.array3d(dtype=wp.int32), pass_i32: wp.array(dtype=wp.int32))
```

Apply one disjoint Fisher-Yates swap slice per box and chunk.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L792-L823)

## particula.gpu.kernels._super_droplet_resident._build_lattice_transport

*function* · *cached*

```python
def _build_lattice_transport(max_volume_index: int) -> NDArray[np.float64]
```

Precompute read-only (r, D, |g|, v, log r) for integer s = a + 8*b.

**Parameters**

- `max_volume_index` (`int`) — Inclusive maximum lattice volume index ``s >= 8``.

**Returns**

- (`NDArray[np.float64]`) — Read-only C-contiguous float64 array of shape
- (`NDArray[np.float64]`) — ``(max_volume_index + 1, 5)``. Row 0 is zero and never queried for
- (`NDArray[np.float64]`) — active slots. Rows ``1..max_volume_index`` hold SI radius [m],
- (`NDArray[np.float64]`) — diffusivity [m^2/s], absolute collection length [m], thermal speed
- (`NDArray[np.float64]`) — [m/s], and natural log of radius.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L157-L198)

## particula.gpu.kernels._super_droplet_resident._check_vram_budget

*function*

```python
def _check_vram_budget(device, allocated_bytes: int) -> None
```

Enforce total device allocation + reserve < min(4 GiB, half free).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1375-L1383)

## particula.gpu.kernels._super_droplet_resident._compact_and_group_chunks

*function*

```python
def _compact_and_group_chunks(chunk_len: wp.int32, w: wp.array2d(dtype=wp.float64), vol_idx: wp.array2d(dtype=wp.int32), transport: wp.array2d(dtype=wp.float64), chunk_counts: wp.array2d(dtype=wp.int32), chunk_offsets: wp.array2d(dtype=wp.int32), active_slots: wp.array2d(dtype=wp.int32), chunk_group_sizes: wp.array3d(dtype=wp.int32), chunk_group_max: wp.array3d(dtype=wp.float64), pass_i32: wp.array(dtype=wp.int32), pass_f64: wp.array2d(dtype=wp.float64))
```

Compact active slots per box in ascending order and build chunk bins.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L403-L481)

## particula.gpu.kernels._super_droplet_resident._compose_perm_chunks

*function*

```python
def _compose_perm_chunks(active_slots: wp.array2d(dtype=wp.int32), perm_chunks: wp.array3d(dtype=wp.int32), pass_i32: wp.array(dtype=wp.int32))
```

Trace each destination back through the chunks in reverse order.

Chunk zero carries the original slot IDs. The other chunks are local
permutations of positions. Positions above each chunk's largest swap
index are unchanged and never read from its scratch space.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L826-L857)

## particula.gpu.kernels._super_droplet_resident._device

*function*

```python
def _device()
```

Require the verified Warp 1.11.1 / RTX 5060 / fp64-options device.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L138-L154)

## particula.gpu.kernels._super_droplet_resident._estimate_device_bytes

*function*

```python
def _estimate_device_bytes(n_slots: int, max_volume_index: int, pool_size: int, batch_size: int = 1) -> int
```

Return requested array bytes for a batch, excluding runtime overhead.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1336-L1372)

## particula.gpu.kernels._super_droplet_resident._finalize_pass_conservation

*function*

```python
def _finalize_pass_conservation(n_chunks: wp.int32, init_species_0: wp.float64, init_species_1: wp.float64, init_volume: wp.float64, chunk_counts: wp.array2d(dtype=wp.int32), chunk_offsets: wp.array2d(dtype=wp.int32), chunk_min_lr: wp.array2d(dtype=wp.float64), chunk_max_lr: wp.array2d(dtype=wp.float64), chunk_val_i64: wp.array3d(dtype=wp.int64), chunk_val_f64: wp.array3d(dtype=wp.float64), totals_i64: wp.array2d(dtype=wp.int64), totals_f64: wp.array2d(dtype=wp.float64), pass_i32: wp.array(dtype=wp.int32), pass_f64: wp.array2d(dtype=wp.float64))
```

Reduce conservation totals and carry chunk prefix metadata forward.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L1178-L1333)

## particula.gpu.kernels._super_droplet_resident._fuchs_pair_kernel

*function*

```python
def _fuchs_pair_kernel(r0: wp.float64, d0: wp.float64, g0: wp.float64, v0: wp.float64, r1: wp.float64, d1: wp.float64, g1: wp.float64, v1: wp.float64, circle: wp.float64) -> wp.float64
```

Evaluate the Fuchs Brownian pair kernel [m^3/s] for one pair.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L201-L222)

## particula.gpu.kernels._super_droplet_resident._init_perm_chunks

*function*

```python
def _init_perm_chunks(active_slots: wp.array2d(dtype=wp.int32), perm_chunks: wp.array3d(dtype=wp.int32), pass_i32: wp.array(dtype=wp.int32))
```

Initialize chunk 0 from active slots and active chunk identities.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L765-L789)

## particula.gpu.kernels._super_droplet_resident._prefix_chunks_pass

*function*

```python
def _prefix_chunks_pass(n_chunks: wp.int32, chunk_counts: wp.array2d(dtype=wp.int32), chunk_offsets: wp.array2d(dtype=wp.int32), chunk_min_lr: wp.array2d(dtype=wp.float64), chunk_max_lr: wp.array2d(dtype=wp.float64), totals_i64: wp.array2d(dtype=wp.int64), pass_i32: wp.array(dtype=wp.int32), pass_f64: wp.array2d(dtype=wp.float64))
```

Compute per-box exclusive chunk offsets, active count and log-r span.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L338-L400)

## particula.gpu.kernels._super_droplet_resident._reduce_groups_pass

*function*

```python
def _reduce_groups_pass(n_chunks: wp.int32, chunk_group_sizes: wp.array3d(dtype=wp.int32), chunk_group_max: wp.array3d(dtype=wp.float64), group_sizes: wp.array2d(dtype=wp.int32), group_max: wp.array3d(dtype=wp.float64), pass_i32: wp.array(dtype=wp.int32))
```

Reduce chunk 16-bin sizes and transport maxima per box and group.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L484-L526)

## particula.gpu.kernels._super_droplet_resident._resident_collide

*function*

```python
def _resident_collide(s_max: wp.int32, volume: wp.float64, h: wp.float64, circle: wp.float64, w: wp.array2d(dtype=wp.float64), mass: wp.array3d(dtype=wp.float64), vol_idx: wp.array2d(dtype=wp.int32), tag_a: wp.array2d(dtype=wp.int32), tag_b: wp.array2d(dtype=wp.int32), transport: wp.array2d(dtype=wp.float64), raw_pool: wp.array2d(dtype=wp.uint64), active_slots: wp.array2d(dtype=wp.int32), rng_state: wp.array2d(dtype=wp.int64), totals_i64: wp.array2d(dtype=wp.int64), pass_i32: wp.array(dtype=wp.int32), pass_f64: wp.array2d(dtype=wp.float64))
```

Evaluate and update one disjoint active pair per box on device.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L860-L995)

## particula.gpu.kernels._super_droplet_resident._scan_chunks_pass

*function*

```python
def _scan_chunks_pass(chunk_len: wp.int32, max_weight: wp.float64, s_max: wp.int32, w: wp.array2d(dtype=wp.float64), mass: wp.array3d(dtype=wp.float64), vol_idx: wp.array2d(dtype=wp.int32), tag_a: wp.array2d(dtype=wp.int32), tag_b: wp.array2d(dtype=wp.int32), transport: wp.array2d(dtype=wp.float64), chunk_counts: wp.array2d(dtype=wp.int32), chunk_min_lr: wp.array2d(dtype=wp.float64), chunk_max_lr: wp.array2d(dtype=wp.float64), totals_i64: wp.array2d(dtype=wp.int64), pass_i32: wp.array(dtype=wp.int32))
```

Validate one slot chunk per box and find active count and log-r span.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L225-L335)

## particula.gpu.kernels._super_droplet_resident._validate_chunks_conservation

*function*

```python
def _validate_chunks_conservation(chunk_len: wp.int32, max_weight: wp.float64, s_max: wp.int32, density: wp.float64, mass_a: wp.float64, mass_b: wp.float64, w: wp.array2d(dtype=wp.float64), mass: wp.array3d(dtype=wp.float64), vol_idx: wp.array2d(dtype=wp.int32), tag_a: wp.array2d(dtype=wp.int32), tag_b: wp.array2d(dtype=wp.int32), transport: wp.array2d(dtype=wp.float64), chunk_counts: wp.array2d(dtype=wp.int32), chunk_min_lr: wp.array2d(dtype=wp.float64), chunk_max_lr: wp.array2d(dtype=wp.float64), chunk_val_i64: wp.array3d(dtype=wp.int64), chunk_val_f64: wp.array3d(dtype=wp.float64), totals_i64: wp.array2d(dtype=wp.int64), pass_i32: wp.array(dtype=wp.int32))
```

Validate slots, sum Neumaier totals, and record next chunk scan.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_super_droplet_resident.py#L998-L1175)
