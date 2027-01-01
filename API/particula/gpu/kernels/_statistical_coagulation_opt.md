# particula.gpu.kernels._statistical_coagulation_opt

*module*

Optimized device kernels for resident statistical coagulation.

Provides transport-reusing, block-cooperative tiled kernels and O(S)
incremental multi-event updates for ``algorithm_mode="optimized"`` across
standalone full-pair, standalone size-first, and coupled-pipeline execution.
All kernels are portable across CUDA (multi-thread cooperating blocks via
``wp.launch_tiled``) and Warp CPU (``wp.block_dim() == 1``) and compatible
with CUDA graph capture.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L1-L1)

## particula.gpu.kernels._statistical_coagulation_opt.BOX_BLOCK_DIM

*attribute* · *module attribute*

```python
BOX_BLOCK_DIM = 256
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L67-L67)

## particula.gpu.kernels._statistical_coagulation_opt.ROW_BLOCK_DIM

*attribute* · *module attribute*

```python
ROW_BLOCK_DIM = 256
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L66-L66)

## particula.gpu.kernels._statistical_coagulation_opt._BIN_COUNT

*attribute* · *module attribute*

```python
_BIN_COUNT = wp.constant(wp.int32(ssf.BIN_COUNT))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L57-L57)

## particula.gpu.kernels._statistical_coagulation_opt._BOUND_PAD

*attribute* · *module attribute*

```python
_BOUND_PAD = wp.constant(wp.float64(1.0 + 32.0 * 2.220446049250313e-16))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L59-L59)

## particula.gpu.kernels._statistical_coagulation_opt._LAST_FOUR

*attribute* · *module attribute*

```python
_LAST_FOUR = wp.constant(wp.uint64(2 ** 64 - 5))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L60-L60)

## particula.gpu.kernels._statistical_coagulation_opt._MAX_PAIR_BUDGET

*attribute* · *module attribute*

```python
_MAX_PAIR_BUDGET = wp.constant(wp.int64(2 ** 62))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L61-L61)

## particula.gpu.kernels._statistical_coagulation_opt._PI

*attribute* · *module attribute*

```python
_PI = wp.constant(wp.float64(math.pi))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L54-L54)

## particula.gpu.kernels._statistical_coagulation_opt._REFRESH_PERIOD

*attribute* · *module attribute*

```python
_REFRESH_PERIOD = wp.constant(wp.int32(64))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L62-L62)

## particula.gpu.kernels._statistical_coagulation_opt._SHEAR_PREFACTOR

*attribute* · *module attribute*

```python
_SHEAR_PREFACTOR = wp.constant(wp.float64(math.sqrt(8.0 * math.pi / 15.0)))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L56-L56)

## particula.gpu.kernels._statistical_coagulation_opt._SPHERE

*attribute* · *module attribute*

```python
_SPHERE = wp.constant(wp.float64(4.0 / 3.0 * math.pi))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L55-L55)

## particula.gpu.kernels._statistical_coagulation_opt._TILE_SLOTS

*attribute* · *module attribute*

```python
_TILE_SLOTS = wp.constant(wp.int32(ssf.TILE_SLOTS))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L58-L58)

## particula.gpu.kernels._statistical_coagulation_opt.Transport

*class*

```python
class Transport
```

Precomputed per-box gas and per-cohort transport quantities.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L70-L83)

### particula.gpu.kernels._statistical_coagulation_opt.Transport.collection_length

*attribute* · *instance attribute*

```python
collection_length: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L78-L78)

### particula.gpu.kernels._statistical_coagulation_opt.Transport.collection_length_sq

*attribute* · *instance attribute*

```python
collection_length_sq: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L81-L81)

### particula.gpu.kernels._statistical_coagulation_opt.Transport.diffusivity

*attribute* · *instance attribute*

```python
diffusivity: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L77-L77)

### particula.gpu.kernels._statistical_coagulation_opt.Transport.gas

*attribute* · *instance attribute*

```python
gas: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L76-L76)

### particula.gpu.kernels._statistical_coagulation_opt.Transport.row_sed_rate

*attribute* · *instance attribute*

```python
row_sed_rate: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L83-L83)

### particula.gpu.kernels._statistical_coagulation_opt.Transport.settling_speed

*attribute* · *instance attribute*

```python
settling_speed: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L80-L80)

### particula.gpu.kernels._statistical_coagulation_opt.Transport.thermal_speed

*attribute* · *instance attribute*

```python
thermal_speed: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L79-L79)

### particula.gpu.kernels._statistical_coagulation_opt.Transport.thermal_speed_sq

*attribute* · *instance attribute*

```python
thermal_speed_sq: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L82-L82)

## particula.gpu.kernels._statistical_coagulation_opt._add_tile_weight

*function*

```python
def _add_tile_weight(box: wp.int32, bin_id: wp.int32, slot_idx: wp.int32, delta: wp.float64, n_tiles: wp.int32, envelope: ssf.Envelope)
```

Apply an O(n_tiles) weight delta to one bin's tile prefix and total.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L2382-L2400)

## particula.gpu.kernels._statistical_coagulation_opt._apply_collision_tid0

*function*

```python
def _apply_collision_tid0(box: wp.int32, first: wp.int32, second: wp.int32, sg1: wp.int32, sg2: wp.int32, delay_pick: wp.float64, extent: wp.int32, slots: wp.int32, total_pop: wp.float64, total_live: wp.int32, duration: wp.float64, pair_budget: wp.int64, mask: wp.int32, mean_settling: wp.bool, state: sck.Cohorts, density: wp.array(dtype=wp.float64), race: sck.Race, forcing: sck.Forcing, transport: Transport, counter: wp.array(dtype=wp.uint64), row_recompute: wp.array2d(dtype=wp.int32))
```

Thread-0 debit, compaction, daughter insertion, and transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L1096-L1237)

## particula.gpu.kernels._statistical_coagulation_opt._brownian_pair_fast

*function*

```python
def _brownian_pair_fast(r1: wp.float64, r2: wp.float64, d1: wp.float64, d2: wp.float64, g1_sq: wp.float64, g2: wp.float64, v1_sq: wp.float64, v2: wp.float64)
```

Algebraically equivalent 1-division Fuchs Brownian kernel.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L86-L119)

## particula.gpu.kernels._statistical_coagulation_opt._brownian_propensity_fast

*function*

```python
def _brownian_propensity_fast(box: wp.int32, first: wp.int32, second: wp.int32, state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, transport: Transport)
```

Compact Brownian-only pair propensity using precomputed transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L256-L286)

## particula.gpu.kernels._statistical_coagulation_opt._daughter_bin_ok

*function*

```python
def _daughter_bin_ok(box: wp.int32, d_slot: wp.int32, extent: wp.int32, fn: wp.int32, sn: wp.int32, race: sck.Race, transport: Transport, envelope: ssf.Envelope)
```

Update bin maxima in-place if daughter fits within current bounds.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L2403-L2451)

## particula.gpu.kernels._statistical_coagulation_opt._fill_box_gas

*function*

```python
def _fill_box_gas(box: wp.int32, forcing: sck.Forcing, mask: wp.int32, transport: Transport)
```

Populate per-box gas transport and precomputed mechanism factors.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L122-L168)

## particula.gpu.kernels._statistical_coagulation_opt._fill_member_transport

*function*

```python
def _fill_member_transport(box: wp.int32, slot: wp.int32, state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, mask: wp.int32, transport: Transport)
```

Populate per-cohort transport fields using precomputed parcel gas.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L171-L202)

## particula.gpu.kernels._statistical_coagulation_opt._general_propensity_fast

*function*

```python
def _general_propensity_fast(box: wp.int32, first: wp.int32, second: wp.int32, state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, mask: wp.int32, capture: CaptureData, transport: Transport)
```

General pair propensity using precomputed transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L424-L447)

## particula.gpu.kernels._statistical_coagulation_opt._general_rate_from_transport

*function*

```python
def _general_rate_from_transport(box: wp.int32, first: wp.int32, second: wp.int32, state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, mask: wp.int32, capture: CaptureData, transport: Transport)
```

Evaluate additive pair kernel (m³/s) from precomputed transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L289-L421)

## particula.gpu.kernels._statistical_coagulation_opt._ordered_counts

*function*

```python
def _ordered_counts(box: wp.int32, extent: wp.int32, state: sck.Cohorts, race: sck.Race)
```

Rebuild grouped counts in reference slot order on the writer thread.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L478-L493)

## particula.gpu.kernels._statistical_coagulation_opt._parallel_compact_and_insert

*function*

```python
def _parallel_compact_and_insert(box: wp.int32, tid: wp.int32, bdim: wp.int32, first: wp.int32, second: wp.int32, sg1: wp.int32, sg2: wp.int32, delay_pick: wp.float64, extent: wp.int32, slots: wp.int32, total_pop: wp.float64, total_live: wp.int32, duration: wp.float64, pair_budget: wp.int64, mask: wp.int32, mean_settling: wp.bool, state: sck.Cohorts, density: wp.array(dtype=wp.float64), race: sck.Race, forcing: sck.Forcing, transport: Transport, counter: wp.array(dtype=wp.uint64), row_recompute: wp.array2d(dtype=wp.int32))
```

Block-cooperative debit, parallel compaction, and daughter insert.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L850-L1093)

## particula.gpu.kernels._statistical_coagulation_opt._scale_pair_propensity

*function*

```python
def _scale_pair_propensity(box: wp.int32, first: wp.int32, second: wp.int32, rate: wp.float64, state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing)
```

Apply finite-population weights and parcel volume to a pair kernel.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L205-L253)

## particula.gpu.kernels._statistical_coagulation_opt._select_first_2level

*function*

```python
def _select_first_2level(box: wp.int32, tid: wp.int32, bdim: wp.int32, extent: wp.int32, target: wp.float64, race: sck.Race, slice_sums: wp.array2d(dtype=wp.float64))
```

2-level block-parallel row CDF inversion.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L1240-L1290)

## particula.gpu.kernels._statistical_coagulation_opt._select_second_from_slices

*function*

```python
def _select_second_from_slices(box: wp.int32, tid: wp.int32, bdim: wp.int32, first: wp.int32, extent: wp.int32, c_chunk: wp.int32, target_in_row: wp.float64, race: sck.Race, col_scratch: wp.array2d(dtype=wp.float64), slice_sums: wp.array2d(dtype=wp.float64))
```

Finish 2-level column CDF inversion after col_scratch/slice_sums fill.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L1293-L1331)

## particula.gpu.kernels._statistical_coagulation_opt.admit_pairs_tiled

*function*

```python
def admit_pairs_tiled(max_batch_size: wp.float64, state: sck.Cohorts, race: sck.Race, pair_budget: wp.int64, density_override: wp.float64, sg_last: wp.array2d(dtype=wp.int32))
```

Block-cooperative admit_pairs that also records per-subgroup max slot.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L496-L559)

## particula.gpu.kernels._statistical_coagulation_opt.finish_pipeline_status

*function*

```python
def finish_pipeline_status(race: sck.Race)
```

Convert completed status 1 back to 0 for StatisticalWorkspace.scatter.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L2144-L2150)

## particula.gpu.kernels._statistical_coagulation_opt.general_post_update_tiled

*function*

```python
def general_post_update_tiled(state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, mask: wp.int32, capture: CaptureData, transport: Transport, row_recompute: wp.array2d(dtype=wp.int32), event_meta: wp.array2d(dtype=wp.int32))
```

Low-register post-debit O(S) row update for general mechanisms.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L1905-L2028)

## particula.gpu.kernels._statistical_coagulation_opt.general_select_and_collide_tiled

*function*

```python
def general_select_and_collide_tiled(state: sck.Cohorts, density: wp.array(dtype=wp.float64), race: sck.Race, forcing: sck.Forcing, mask: wp.int32, capture: CaptureData, transport: Transport, key: wp.array(dtype=wp.uint64), counter: wp.array(dtype=wp.uint64), duration: wp.float64, max_events: wp.int32, pair_budget: wp.int64, density_override: wp.float64, col_scratch: wp.array2d(dtype=wp.float64), row_recompute: wp.array2d(dtype=wp.int32), sg_last: wp.array2d(dtype=wp.int32), slice_sums: wp.array2d(dtype=wp.float64), event_meta: wp.array2d(dtype=wp.int32))
```

Low-register select + pre-debit + collide for general mechanisms.

``event_meta[box, :]`` stores
``[first_new, second_new, daughter, sg1, sg2, active_flag]``.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L1727-L1902)

## particula.gpu.kernels._statistical_coagulation_opt.multi_event_brownian_tiled

*function*

```python
def multi_event_brownian_tiled(state: sck.Cohorts, density: wp.array(dtype=wp.float64), race: sck.Race, forcing: sck.Forcing, transport: Transport, key: wp.array(dtype=wp.uint64), counter: wp.array(dtype=wp.uint64), duration: wp.float64, max_events: wp.int32, pair_budget: wp.int64, col_scratch: wp.array2d(dtype=wp.float64), row_recompute: wp.array2d(dtype=wp.int32), sg_last: wp.array2d(dtype=wp.int32), slice_sums: wp.array2d(dtype=wp.float64))
```

Block-cooperative O(S) incremental multi-event Brownian sampler.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L1334-L1724)

## particula.gpu.kernels._statistical_coagulation_opt.pipeline_compact_and_prepare_tiled

*function*

```python
def pipeline_compact_and_prepare_tiled(state: sck.Cohorts, density: wp.array(dtype=wp.float64), race: sck.Race, forcing: sck.Forcing, mask: wp.int32, transport: Transport, pair_budget: wp.int64, density_override: wp.float64, sg_last: wp.array2d(dtype=wp.int32))
```

Compact pipeline holes, compute properties, admit pairs and transport.

Used by StatisticalWorkspace.collide (CUDA graph capture compatible!).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L2031-L2141)

## particula.gpu.kernels._statistical_coagulation_opt.pipeline_general_races_tiled

*function*

```python
def pipeline_general_races_tiled(state: sck.Cohorts, density: wp.array(dtype=wp.float64), race: sck.Race, forcing: sck.Forcing, mask: wp.int32, capture: CaptureData, transport: Transport, key: wp.array(dtype=wp.uint64), counter: wp.array(dtype=wp.uint64), duration: wp.float64, max_events: wp.int32, pair_budget: wp.int64, density_override: wp.float64, col_scratch: wp.array2d(dtype=wp.float64), row_recompute: wp.array2d(dtype=wp.int32), slice_sums: wp.array2d(dtype=wp.float64))
```

Capture-safe block-cooperative general multi-event loop.

Uses only 2 call sites to ``_general_propensity_fast`` to keep register
pressure low and compilation fast, while parallelizing across all threads
in the block.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L2153-L2379)

## particula.gpu.kernels._statistical_coagulation_opt.prepare_gas_transport

*function*

```python
def prepare_gas_transport(forcing: sck.Forcing, race: sck.Race, mask: wp.int32, transport: Transport)
```

Evaluate per-box gas transport once per step.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L450-L459)

## particula.gpu.kernels._statistical_coagulation_opt.prepare_member_transport

*function*

```python
def prepare_member_transport(state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, mask: wp.int32, transport: Transport)
```

Evaluate per-cohort transport in parallel for occupied slots.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L462-L475)

## particula.gpu.kernels._statistical_coagulation_opt.row_hazards_brownian_tiled

*function*

```python
def row_hazards_brownian_tiled(state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, transport: Transport)
```

Block-per-row Brownian upper-triangle hazards with hoisted registers.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L562-L655)

## particula.gpu.kernels._statistical_coagulation_opt.row_hazards_charged_tiled

*function*

```python
def row_hazards_charged_tiled(state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, mask: wp.int32, transport: Transport)
```

Specialized register-hoisted block-per-row charged Brownian hazards.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L658-L779)

## particula.gpu.kernels._statistical_coagulation_opt.row_hazards_general_tiled

*function*

```python
def row_hazards_general_tiled(state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, mask: wp.int32, capture: CaptureData, transport: Transport)
```

Block-per-row general upper-triangle hazards using cached transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L782-L825)

## particula.gpu.kernels._statistical_coagulation_opt.size_first_device_loop_tiled

*function*

```python
def size_first_device_loop_tiled(state: sck.Cohorts, density: wp.array(dtype=wp.float64), race: sck.Race, forcing: sck.Forcing, transport: Transport, envelope: ssf.Envelope, key: wp.array(dtype=wp.uint64), counter: wp.array(dtype=wp.uint64), duration: wp.float64, max_events: wp.int32, max_proposals: wp.int32, init_slots: wp.int32, row_recompute: wp.array2d(dtype=wp.int32), slice_sums: wp.array2d(dtype=wp.float64))
```

Device-resident Brownian size-first sampler with cached transport.

Retains exact RNG consumption and event law of the reference 9-kernel loop
while eliminating host synchronization between accepted events and
applying O(1) incremental tile updates when radius bounds are unchanged.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L2454-L2907)

## particula.gpu.kernels._statistical_coagulation_opt.size_first_proposal_rate_tiled

*function*

```python
def size_first_proposal_rate_tiled(state: sck.Cohorts, density: wp.array(dtype=wp.float64), race: sck.Race, forcing: sck.Forcing, transport: Transport, envelope: ssf.Envelope)
```

Evaluate Brownian size-first proposal rate in ONE tiled kernel.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L2910-L3038)

## particula.gpu.kernels._statistical_coagulation_opt.sum_hazards_tiled

*function*

```python
def sum_hazards_tiled(race: sck.Race)
```

Parallel per-box row-hazard reduction.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_opt.py#L828-L847)
