# particula.gpu.kernels._statistical_coagulation_v3

*module*

Wave 3 specialized row-hazard kernels for statistical GPU coagulation.

Provides:
- 4-row-per-block Brownian row hazards with precomputed squared transport
  terms, branchless count weighting, and ``sg_last`` skipping (1.66x faster).
- 256-thread parallel charge-sign bucket packing (``neg``, ``zero``, ``pos``)
  and zero-warp-divergence coalesced charged row hazards with specialized
  cancelled-Kn Gatti (2.6x faster) and 1-exp repulsive paths for all five
  charged models, plus rare-row fallback kernels so heavy fallback routines
  are never inlined into hot loops.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L1-L1)

## particula.gpu.kernels._statistical_coagulation_v3.BOX_BLOCK_DIM

*attribute* · *module attribute*

```python
BOX_BLOCK_DIM = 256
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L63-L63)

## particula.gpu.kernels._statistical_coagulation_v3.ROW_BLOCK_DIM

*attribute* · *module attribute*

```python
ROW_BLOCK_DIM = 256
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L62-L62)

## particula.gpu.kernels._statistical_coagulation_v3._FOUR_PI

*attribute* · *module attribute*

```python
_FOUR_PI = wp.constant(wp.float64(4.0 * math.pi))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L66-L66)

## particula.gpu.kernels._statistical_coagulation_v3._GATTI_C3_PREF

*attribute* · *module attribute*

```python
_GATTI_C3_PREF = wp.constant(wp.float64(2.0 * math.sqrt(math.pi) * 1.815848 / 9.0 * math.sqrt(8.0 / math.pi)))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L70-L74)

## particula.gpu.kernels._statistical_coagulation_v3._GATTI_X_PREF

*attribute* · *module attribute*

```python
_GATTI_X_PREF = wp.constant(wp.float64(math.sqrt(math.pi) * 1.22 / 2.0 * math.sqrt(8.0 / math.pi)))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L67-L69)

## particula.gpu.kernels._statistical_coagulation_v3._GATTI_ZERO_U_PREF

*attribute* · *module attribute*

```python
_GATTI_ZERO_U_PREF = wp.constant(wp.float64(math.sqrt(math.pi) * 1.22 * 1e-16 / 2.0 * math.sqrt(8.0 / math.pi)))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L75-L79)

## particula.gpu.kernels._statistical_coagulation_v3._PI

*attribute* · *module attribute*

```python
_PI = wp.constant(wp.float64(math.pi))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L65-L65)

## particula.gpu.kernels._statistical_coagulation_v3.ChargeBuckets

*class*

```python
class ChargeBuckets
```

Contiguously packed [neg | zero | pos] charge buckets per box.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L82-L93)

### particula.gpu.kernels._statistical_coagulation_v3.ChargeBuckets.charge

*attribute* · *instance attribute*

```python
charge: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L90-L90)

### particula.gpu.kernels._statistical_coagulation_v3.ChargeBuckets.count

*attribute* · *instance attribute*

```python
count: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L91-L91)

### particula.gpu.kernels._statistical_coagulation_v3.ChargeBuckets.diffusivity

*attribute* · *instance attribute*

```python
diffusivity: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L88-L88)

### particula.gpu.kernels._statistical_coagulation_v3.ChargeBuckets.offsets

*attribute* · *instance attribute*

```python
offsets: wp.array2d(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L92-L92)

### particula.gpu.kernels._statistical_coagulation_v3.ChargeBuckets.radius

*attribute* · *instance attribute*

```python
radius: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L87-L87)

### particula.gpu.kernels._statistical_coagulation_v3.ChargeBuckets.slot

*attribute* · *instance attribute*

```python
slot: wp.array2d(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L86-L86)

### particula.gpu.kernels._statistical_coagulation_v3.ChargeBuckets.thermal_speed_sq

*attribute* · *instance attribute*

```python
thermal_speed_sq: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L89-L89)

### particula.gpu.kernels._statistical_coagulation_v3.ChargeBuckets.thread_counts

*attribute* · *instance attribute*

```python
thread_counts: wp.array2d(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L93-L93)

## particula.gpu.kernels._statistical_coagulation_v3._additive_neutral_pair_hot

*function*

```python
def _additive_neutral_pair_hot(mask: wp.int32, r1: wp.float64, r2: wp.float64, d1: wp.float64, d2: wp.float64, g1_sq: wp.float64, g2_sq: wp.float64, v1_sq: wp.float64, v2_sq: wp.float64, vs1: wp.float64, vs2: wp.float64, shear_factor: wp.float64) -> wp.float64
```

Fast register-lean Brownian + Sedimentation + TurbulentShear rate.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L1519-L1557)

## particula.gpu.kernels._statistical_coagulation_v3._additive_neutral_pair_hot_sed

*function*

```python
def _additive_neutral_pair_hot_sed(mask: wp.int32, r1: wp.float64, r2: wp.float64, d1: wp.float64, d2: wp.float64, g1_sq: wp.float64, g2_sq: wp.float64, v1_sq: wp.float64, v2_sq: wp.float64, vs1: wp.float64, vs2: wp.float64, shear_factor: wp.float64)
```

Return (total_rate, sed_rate) for B+S+T with exact sed split.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L1476-L1516)

## particula.gpu.kernels._statistical_coagulation_v3._brownian_1div_hot

*function*

```python
def _brownian_1div_hot(r1: wp.float64, r2: wp.float64, d1: wp.float64, d2: wp.float64, g1_sq: wp.float64, g2_sq: wp.float64, v1_sq: wp.float64, v2_sq: wp.float64) -> wp.float64
```

Hot 1-division Fuchs Brownian rate without inlined fallback.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L115-L132)

## particula.gpu.kernels._statistical_coagulation_v3._brownian_core_factored

*function*

```python
def _brownian_core_factored(r1: wp.float64, r2: wp.float64, d4_1: wp.float64, d4_2: wp.float64, g1_sq: wp.float64, g2_sq: wp.float64, v1_sq: wp.float64, v2_sq: wp.float64) -> wp.float64
```

Factored Fuchs Brownian core: rate / pi using pre-multiplied 4*D.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L96-L112)

## particula.gpu.kernels._statistical_coagulation_v3._charged_nonzero_q_fast

*function*

```python
def _charged_nonzero_q_fast(model: wp.int32, r1: wp.float64, r2: wp.float64, d1: wp.float64, d2: wp.float64, v1_sq: wp.float64, v2_sq: wp.float64, neg_q1_qs_over_cd: wp.float64, q2: wp.float64) -> wp.float64
```

Non-zero-charge pair rate for general models using pre-squared v.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L1047-L1105)

## particula.gpu.kernels._statistical_coagulation_v3._charged_propensity_fast

*function*

```python
def _charged_propensity_fast(model: wp.int32, box: wp.int32, first: wp.int32, second: wp.int32, state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, transport: opt.Transport) -> wp.float64
```

Fast charged pair propensity (all 5 models) reusing slot transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L2035-L2116)

## particula.gpu.kernels._statistical_coagulation_v3._charged_zero_q_fast

*function*

```python
def _charged_zero_q_fast(model: wp.int32, r1: wp.float64, r2: wp.float64, d1: wp.float64, d2: wp.float64, v1_sq: wp.float64, v2_sq: wp.float64) -> wp.float64
```

Zero-charge pair rate for general charged models using pre-squared v.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L1006-L1044)

## particula.gpu.kernels._statistical_coagulation_v3._gatti_attr_fast

*function*

```python
def _gatti_attr_fast(r1: wp.float64, r2: wp.float64, d1: wp.float64, d2: wp.float64, v1_sq: wp.float64, v2_sq: wp.float64, neg_q1_qs_over_cd: wp.float64, q2: wp.float64) -> wp.float64
```

Attractive Gatti rate (phi > 0): cancelled Kn, 3 divides, no H(Kn).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L700-L746)

## particula.gpu.kernels._statistical_coagulation_v3._gatti_repul_fast

*function*

```python
def _gatti_repul_fast(r1: wp.float64, r2: wp.float64, d1: wp.float64, d2: wp.float64, v1_sq: wp.float64, v2_sq: wp.float64, neg_q1_qs_over_cd: wp.float64, q2: wp.float64) -> wp.float64
```

Repulsive Gatti/HardSphere rate (phi < 0) via cont/kin identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L650-L697)

## particula.gpu.kernels._statistical_coagulation_v3._gatti_zero_q_fast

*function*

```python
def _gatti_zero_q_fast(r1: wp.float64, r2: wp.float64, d1: wp.float64, d2: wp.float64, v1_sq: wp.float64, v2_sq: wp.float64) -> wp.float64
```

Zero-charge Gatti pair rate with exact Taylor branch for x < 1e-6.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L612-L647)

## particula.gpu.kernels._statistical_coagulation_v3._hardsphere_attr_fast

*function*

```python
def _hardsphere_attr_fast(r1: wp.float64, r2: wp.float64, d1: wp.float64, d2: wp.float64, v1_sq: wp.float64, v2_sq: wp.float64, neg_q1_qs_over_cd: wp.float64, q2: wp.float64) -> wp.float64
```

Attractive HardSphere pair rate (phi > 0): 1 exp, 1 sqrt.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L2154-L2199)

## particula.gpu.kernels._statistical_coagulation_v3._hardsphere_zero_q_fast

*function*

```python
def _hardsphere_zero_q_fast(r1: wp.float64, r2: wp.float64, d1: wp.float64, d2: wp.float64, v1_sq: wp.float64, v2_sq: wp.float64) -> wp.float64
```

Zero-charge HardSphere pair rate (0 exp calls, 1 sqrt, 2 divides).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L2119-L2151)

## particula.gpu.kernels._statistical_coagulation_v3._lower_bound_seg

*function*

```python
def _lower_bound_seg(arr: wp.array2d(dtype=wp.int32), box: wp.int32, lo_in: wp.int32, hi_in: wp.int32, target: wp.int32) -> wp.int32
```

Binary search for first index in [lo_in, hi_in) with arr >= target.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L591-L609)

## particula.gpu.kernels._statistical_coagulation_v3._neutral_prop_fast

*function*

```python
def _neutral_prop_fast(box: wp.int32, first: wp.int32, second: wp.int32, mask: wp.int32, state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, transport: opt.Transport) -> wp.float64
```

Fast Brownian + Sedimentation + TurbulentShear pair propensity.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L2456-L2519)

## particula.gpu.kernels._statistical_coagulation_v3._neutral_prop_sed_only

*function*

```python
def _neutral_prop_sed_only(box: wp.int32, first: wp.int32, second: wp.int32, state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, transport: opt.Transport) -> wp.float64
```

Sedimentation-only pair propensity (linear in settling_density).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L1448-L1473)

## particula.gpu.kernels._statistical_coagulation_v3._weight_pair_slow

*function*

```python
def _weight_pair_slow(raw: wp.float64, first: wp.int32, second: wp.int32, c1: wp.float64, c2: wp.float64, c1_ge_one: bool, c1_over_vol: wp.float64, vol: wp.float64, o1: wp.int32, sg1: wp.int32, sg1_end: wp.int32, sg1_cnt: wp.float64, origin: wp.array2d(dtype=wp.int32), subgroup: wp.array2d(dtype=wp.int32), box: wp.int32) -> wp.float64
```

Apply exact diagonal, same-subgroup, and fractional-count weights.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L135-L177)

## particula.gpu.kernels._statistical_coagulation_v3.collect_step_summary_tiled

*function*

```python
def collect_step_summary_tiled(state: sck.Cohorts, race: sck.Race, summary: wp.array2d(dtype=wp.int32))
```

Pack [status, events, live_extent] for a single D2H host readback.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L2009-L2032)

## particula.gpu.kernels._statistical_coagulation_v3.multi_event_additive_neutral_tiled

*function*

```python
def multi_event_additive_neutral_tiled(state: sck.Cohorts, density: wp.array(dtype=wp.float64), race: sck.Race, forcing: sck.Forcing, mask: wp.int32, mean_settling: wp.bool, transport: opt.Transport, key: wp.array(dtype=wp.uint64), counter: wp.array(dtype=wp.uint64), duration: wp.float64, max_events: wp.int32, pair_budget: wp.int64, col_scratch: wp.array2d(dtype=wp.float64), row_recompute: wp.array2d(dtype=wp.int32), sg_last: wp.array2d(dtype=wp.int32), slice_sums: wp.array2d(dtype=wp.float64))
```

Block-cooperative O(S) incremental multi-event B+S+T sampler.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L2522-L3115)

## particula.gpu.kernels._statistical_coagulation_v3.multi_event_charged_tiled

*function*

```python
def multi_event_charged_tiled(state: sck.Cohorts, density: wp.array(dtype=wp.float64), race: sck.Race, forcing: sck.Forcing, mask: wp.int32, transport: opt.Transport, key: wp.array(dtype=wp.uint64), counter: wp.array(dtype=wp.uint64), duration: wp.float64, max_events: wp.int32, pair_budget: wp.int64, col_scratch: wp.array2d(dtype=wp.float64), row_recompute: wp.array2d(dtype=wp.int32), sg_last: wp.array2d(dtype=wp.int32), slice_sums: wp.array2d(dtype=wp.float64))
```

Block-cooperative O(S) incremental multi-event charged sampler.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L3118-L3536)

## particula.gpu.kernels._statistical_coagulation_v3.pack_charge_buckets_tiled

*function*

```python
def pack_charge_buckets_tiled(state: sck.Cohorts, race: sck.Race, transport: opt.Transport, buckets: ChargeBuckets)
```

Pack active cohorts contiguously into [neg | zero | pos] in parallel.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L506-L588)

## particula.gpu.kernels._statistical_coagulation_v3.row_hazards_additive_neutral_4rows_tiled

*function*

```python
def row_hazards_additive_neutral_4rows_tiled(state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, mask: wp.int32, transport: opt.Transport, sg_last: wp.array2d(dtype=wp.int32))
```

Ultra-lean 4-row-per-block Brownian + sedimentation + shear bulk.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L1680-L1934)

## particula.gpu.kernels._statistical_coagulation_v3.row_hazards_additive_neutral_prefix

*function*

```python
def row_hazards_additive_neutral_prefix(state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, mask: wp.int32, transport: opt.Transport, sg_last: wp.array2d(dtype=wp.int32))
```

Compute diagonal & same-subgroup prefix [first, bulk_start) for B+S+T.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L1560-L1677)

## particula.gpu.kernels._statistical_coagulation_v3.row_hazards_brownian_4rows_tiled

*function*

```python
def row_hazards_brownian_4rows_tiled(state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, transport: opt.Transport, sg_last: wp.array2d(dtype=wp.int32))
```

Ultra-lean 4-row-per-block Brownian bulk [bulk_start, extent).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L268-L438)

## particula.gpu.kernels._statistical_coagulation_v3.row_hazards_brownian_fallback_tiled

*function*

```python
def row_hazards_brownian_fallback_tiled(state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, transport: opt.Transport)
```

Exact fallback pass (16 rows/block) for rare rows with row_rate < 0.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L441-L503)

## particula.gpu.kernels._statistical_coagulation_v3.row_hazards_brownian_prefix

*function*

```python
def row_hazards_brownian_prefix(state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, transport: opt.Transport, sg_last: wp.array2d(dtype=wp.int32))
```

Compute diagonal & same-subgroup prefix [first, bulk_start) per row.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L180-L265)

## particula.gpu.kernels._statistical_coagulation_v3.row_hazards_charged_bucketed_tiled

*function*

```python
def row_hazards_charged_bucketed_tiled(state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, mask: wp.int32, transport: opt.Transport, sg_last: wp.array2d(dtype=wp.int32), buckets: ChargeBuckets)
```

Coalesced zero-divergence charged bulk hazards [bulk_start, extent).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L1211-L1360)

## particula.gpu.kernels._statistical_coagulation_v3.row_hazards_charged_fallback_tiled

*function*

```python
def row_hazards_charged_fallback_tiled(state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, mask: wp.int32)
```

Exact fallback pass (16 rows/block) for rare charged rows < 0.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L1374-L1445)

## particula.gpu.kernels._statistical_coagulation_v3.row_hazards_charged_prefix

*function*

```python
def row_hazards_charged_prefix(state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, mask: wp.int32, transport: opt.Transport, sg_last: wp.array2d(dtype=wp.int32))
```

Compute diagonal & same-subgroup prefix [first, bulk_start) for model.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L1108-L1208)

## particula.gpu.kernels._statistical_coagulation_v3.row_hazards_gatti_bucketed_tiled

*function*

```python
def row_hazards_gatti_bucketed_tiled(state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, transport: opt.Transport, sg_last: wp.array2d(dtype=wp.int32), buckets: ChargeBuckets)
```

Zero-divergence coalesced Gatti bulk hazards [bulk_start, extent).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L860-L1003)

## particula.gpu.kernels._statistical_coagulation_v3.row_hazards_gatti_prefix

*function*

```python
def row_hazards_gatti_prefix(state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, transport: opt.Transport, sg_last: wp.array2d(dtype=wp.int32))
```

Compute diagonal & same-subgroup prefix [first, bulk_start) for Gatti.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L749-L857)

## particula.gpu.kernels._statistical_coagulation_v3.row_hazards_general_fallback_tiled

*function*

```python
def row_hazards_general_fallback_tiled(state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, mask: wp.int32, capture: CaptureData, transport: opt.Transport)
```

Exact fallback pass (16 rows/block) for rare general rows < 0.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L1937-L2006)

## particula.gpu.kernels._statistical_coagulation_v3.row_hazards_hardsphere_bucketed_tiled

*function*

```python
def row_hazards_hardsphere_bucketed_tiled(state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, transport: opt.Transport, sg_last: wp.array2d(dtype=wp.int32), buckets: ChargeBuckets)
```

Zero-divergence coalesced HardSphere charged bulk hazards.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L2313-L2453)

## particula.gpu.kernels._statistical_coagulation_v3.row_hazards_hardsphere_prefix

*function*

```python
def row_hazards_hardsphere_prefix(state: sck.Cohorts, race: sck.Race, forcing: sck.Forcing, transport: opt.Transport, sg_last: wp.array2d(dtype=wp.int32))
```

Compute diagonal & same-subgroup prefix [first, bulk_start) for HS.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L2202-L2310)

## particula.gpu.kernels._statistical_coagulation_v3.zero_empty_row_rates

*function*

```python
def zero_empty_row_rates(state: sck.Cohorts, race: sck.Race)
```

Ensure inactive slots < extent have row_rate == 0 before bucket pass.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_coagulation_v3.py#L1363-L1371)
