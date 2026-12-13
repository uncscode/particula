# particula.gpu.kernels._statistical_ions_opt

*module*

Optimized block-cooperative kernels for statistical LF2013 ion kinetics.

Uses parallel block initialization of wet radii, LF2013 attachment rates,
and 3-level prefix weights (slot -> 256 slices -> 16 super-slices), followed
by O(1)-per-event incremental updates and a lowest-free-slot hint whenever
active ion pools are at least 1. Falls back transparently to the exact
parallel scan for rare fractional ion pools (0 < pool < 1).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_ions_opt.py#L1-L1)

## particula.gpu.kernels._statistical_ions_opt.BLOCK_DIM

*attribute* · *module attribute*

```python
BLOCK_DIM = 256
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_ions_opt.py#L31-L31)

## particula.gpu.kernels._statistical_ions_opt.SUPER_DIM

*attribute* · *module attribute*

```python
SUPER_DIM = 16
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_ions_opt.py#L32-L32)

## particula.gpu.kernels._statistical_ions_opt._UNCOMPUTED

*attribute* · *module attribute*

```python
_UNCOMPUTED = wp.constant(wp.float64(-2.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_ions_opt.py#L33-L33)

## particula.gpu.kernels._statistical_ions_opt._apply_attachment_daughter

*function*

```python
def _apply_attachment_daughter(box: int, parent: int, pol: int, transfer: wp.float64, positive: int, negative: int, slots: int, omitted: int, have_pol0: int, have_pol1: int, free_hint: int, stage: _IonArrays, tables: wp.array3d(dtype=wp.float64), cached_radius: wp.array2d(dtype=wp.float64), cached_attach: wp.array3d(dtype=wp.float64)) -> wp.vec2i
```

Place daughter in first vacant slot >= free_hint; return (slot, code).

code: 0=ok, 1=attachment table error, 4=capacity/transfer error.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_ions_opt.py#L143-L206)

## particula.gpu.kernels._statistical_ions_opt._init_polarity_parallel

*function*

```python
def _init_polarity_parallel(box: int, tid: int, bdim: int, pol: int, slots: int, slice_len: int, omitted: int, stage: _IonArrays, tables: wp.array3d(dtype=wp.float64), event_rates: wp.array2d(dtype=wp.float64), cached_radius: wp.array2d(dtype=wp.float64), cached_attach: wp.array3d(dtype=wp.float64), slice_w: wp.array3d(dtype=wp.float64), super_w: wp.array3d(dtype=wp.float64)) -> wp.int32
```

Populate cached_attach, unscaled weights, slice_w and super_w.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_ions_opt.py#L83-L140)

## particula.gpu.kernels._statistical_ions_opt._refresh_slice

*function*

```python
def _refresh_slice(box: int, slot: int, pol: int, slots: int, slice_len: int, event_rates: wp.array2d(dtype=wp.float64), slice_w: wp.array3d(dtype=wp.float64), super_w: wp.array3d(dtype=wp.float64)) -> wp.float64
```

Recompute one slice, its super-slice, and the box total drift-free.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_ions_opt.py#L49-L80)

## particula.gpu.kernels._statistical_ions_opt._slot_radius

*function*

```python
def _slot_radius(stage: _IonArrays, box: int, slot: int)
```

Compute volume-equivalent wet radius (m) for one occupied slot.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_ions_opt.py#L36-L46)

## particula.gpu.kernels._statistical_ions_opt.advance_ions_optimized_tiled

*function*

```python
def advance_ions_optimized_tiled(stage: _IonArrays, positive: int, negative: int, duration: wp.float64, production: wp.float64, recombination: wp.float64, omitted: int, max_events: int, tables: wp.array3d(dtype=wp.float64), event_rates: wp.array2d(dtype=wp.float64), cached_radius: wp.array2d(dtype=wp.float64), cached_attach: wp.array3d(dtype=wp.float64), slice_w: wp.array3d(dtype=wp.float64), super_w: wp.array3d(dtype=wp.float64), status: wp.array(dtype=wp.int32))
```

Simulate one box's LF2013 ion race using incremental O(1) updates.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_ions_opt.py#L209-L871)
