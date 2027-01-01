# particula.execution.particle_field_kernels

*module*

Resident particle-field lifecycle kernels using native event decisions.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L1-L1)

## particula.execution.particle_field_kernels._EPS

*attribute* · *module attribute*

```python
_EPS = wp.constant(wp.float64(2.220446049250313e-16))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L393-L393)

## particula.execution.particle_field_kernels._FULL_PRODUCT

*attribute* · *module attribute*

```python
_FULL_PRODUCT = wp.constant(wp.float64(2.0 ** -968))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L33-L33)

## particula.execution.particle_field_kernels._INVERSE_RTOL

*attribute* · *module attribute*

```python
_INVERSE_RTOL = wp.constant(wp.float64(1000000000000.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L391-L391)

## particula.execution.particle_field_kernels._MAX_PARTIALS

*attribute* · *module attribute*

```python
_MAX_PARTIALS = wp.constant(64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L29-L29)

## particula.execution.particle_field_kernels._MIN_NET

*attribute* · *module attribute*

```python
_MIN_NET = wp.constant(wp.float64(2.0 ** -1074 * 1000000000000.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L40-L40)

## particula.execution.particle_field_kernels._MIN_SPLIT_PRODUCT

*attribute* · *module attribute*

```python
_MIN_SPLIT_PRODUCT = wp.constant(wp.float64(1e-270))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L390-L390)

## particula.execution.particle_field_kernels._Partials

*attribute* · *module attribute*

```python
_Partials = wp.types.vector(length=_MAX_PARTIALS, dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L30-L30)

## particula.execution.particle_field_kernels._REMOVAL_INVERSE_RTOL

*attribute* · *module attribute*

```python
_REMOVAL_INVERSE_RTOL = wp.constant(wp.float64(20000000000000.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L39-L39)

## particula.execution.particle_field_kernels._RESCALE

*attribute* · *module attribute*

```python
_RESCALE = wp.constant(wp.float64(2.0 ** 128))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L34-L34)

## particula.execution.particle_field_kernels._SCALED_HALF

*attribute* · *module attribute*

```python
_SCALED_HALF = wp.constant(wp.float64(2.0 ** -947))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L36-L36)

## particula.execution.particle_field_kernels._SPLITTER

*attribute* · *module attribute*

```python
_SPLITTER = wp.constant(wp.float64(2 ** 27 + 1))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L388-L388)

## particula.execution.particle_field_kernels._SPLIT_LIMIT

*attribute* · *module attribute*

```python
_SPLIT_LIMIT = wp.constant(wp.float64(1e+300))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L389-L389)

## particula.execution.particle_field_kernels._TINY

*attribute* · *module attribute*

```python
_TINY = wp.constant(wp.float64(2.2250738585072014e-308))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L392-L392)

## particula.execution.particle_field_kernels._accumulate

*function*

```python
def _accumulate(parts: _Partials, size: int, term: wp.float64)
```

Keep nonoverlapping partial sums, smallest first, as in math.fsum.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L74-L89)

## particula.execution.particle_field_kernels._add_inventory

*function*

```python
def _add_inventory(total: wp.float64, low: wp.float64, uncertainty: wp.float64, count: wp.float64, tag: wp.float64, failure: wp.array(dtype=wp.int32))
```

Check represented products, independent of intermediate overlaps.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L447-L463)

## particula.execution.particle_field_kernels._add_weighted

*function*

```python
def _add_weighted(total: wp.float64, low: wp.float64, count: wp.float64, tag: wp.float64)
```

Return signed addition residuals and any product uncertainty.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L414-L444)

## particula.execution.particle_field_kernels._first_occupied

*function*

```python
def _first_occupied(values: wp.array3d(dtype=Any), before: wp.array2d(dtype=wp.float64), after: wp.array2d(dtype=wp.float64), box: int, channel: int)
```

Skip leading free slots only when both counts and label are zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L164-L181)

## particula.execution.particle_field_kernels._fma

*function*

```python
def _fma(a: wp.float64, b: wp.float64, c: wp.float64) -> wp.float64
```

Round once, including when recovering the residual of a product.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L43-L54)

## particula.execution.particle_field_kernels._lost_product_bits

*function*

```python
def _lost_product_bits(a: wp.float64, b: wp.float64, product: wp.float64, error: wp.float64)
```

Check whether the product residual itself rounded near underflow.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L57-L71)

## particula.execution.particle_field_kernels._overlap_weight

*function*

```python
def _overlap_weight(overlaps: wp.array2d(dtype=wp.float64), box: int, start: int, stop: int)
```

Sum the actual donor counts for one replacement.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L466-L477)

## particula.execution.particle_field_kernels._plan_retirement

*function*

```python
def _plan_retirement(values: wp.array3d(dtype=Any), before: wp.array2d(dtype=wp.float64), after: wp.array2d(dtype=wp.float64), removed: wp.array2d(dtype=wp.float64), additive: int, box: int, channel: int)
```

Check losses and retain the one-pass sum for single-sign labels.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L249-L330)

## particula.execution.particle_field_kernels._round_removal

*function*

```python
def _round_removal(parts: _Partials, size: int, scale: wp.float64, minimum: wp.float64)
```

Fold the partials and resolve any midpoint introduced by scaling.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L92-L113)

## particula.execution.particle_field_kernels._signed_removal

*function*

```python
def _signed_removal(values: wp.array3d(dtype=Any), before: wp.array2d(dtype=wp.float64), after: wp.array2d(dtype=wp.float64), prior: wp.float64, scale: wp.float64, box: int, channel: int)
```

Recompute a cancelling or tiny ledger, including its prior.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L116-L161)

## particula.execution.particle_field_kernels._split_high

*function*

```python
def _split_high(value: wp.float64)
```

Split a binary64 significand for Dekker's product residual.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L406-L411)

## particula.execution.particle_field_kernels._sum_with_error

*function*

```python
def _sum_with_error(left: wp.float64, right: wp.float64)
```

Return a rounded sum and the signed bits lost in that addition.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L396-L403)

## particula.execution.particle_field_kernels._uniform_removal

*function*

```python
def _uniform_removal(values: wp.array3d(dtype=Any), before: wp.array2d(dtype=wp.float64), after: wp.array2d(dtype=wp.float64), prior: wp.float64, box: int, channel: int)
```

Combine equal and opposite losses before weighting their balance.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L184-L246)

## particula.execution.particle_field_kernels.birth_fields

*function*

```python
def birth_fields(values: wp.array3d(dtype=Any), initial: Any, counts: wp.array2d(dtype=wp.float64), selected: wp.array2d(dtype=wp.int32), selected_counts: wp.array(dtype=wp.int32), source: wp.array2d(dtype=wp.float64), additive: int, failure: wp.array(dtype=wp.int32))
```

Initialize actual activated slots, including reused resampling slots.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L362-L384)

## particula.execution.particle_field_kernels.commit_remap_fields

*function*

```python
def commit_remap_fields(values: wp.array3d(dtype=wp.float64), staged: wp.array3d(dtype=wp.float64), entries: wp.array(dtype=wp.int32), failure: wp.array(dtype=wp.int32))
```

Publish staged tracers only when all boxes and fields passed.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L588-L599)

## particula.execution.particle_field_kernels.merge_fields

*function*

```python
def merge_fields(values: wp.array3d(dtype=wp.float64), pairs: wp.array3d(dtype=wp.int32), collisions: wp.array(dtype=wp.int32), failure: wp.array(dtype=wp.int32))
```

Sum extensive per-particle quantities along applied compacted pairs.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L8-L24)

## particula.execution.particle_field_kernels.preserve_activity

*function*

```python
def preserve_activity(before: wp.array2d(dtype=wp.float64), after: wp.array2d(dtype=wp.float64), failure: wp.array(dtype=wp.int32))
```

Custom value updates must preserve particle slot activity.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L635-L648)

## particula.execution.particle_field_kernels.remap_fields

*function*

```python
def remap_fields(values: wp.array3d(dtype=wp.float64), original: wp.array3d(dtype=wp.float64), entries: wp.array(dtype=wp.int32), targets: wp.array2d(dtype=wp.int32), donors: wp.array2d(dtype=wp.int32), overlaps: wp.array2d(dtype=wp.float64), retained: wp.array2d(dtype=wp.int32), replacement_counts: wp.array2d(dtype=wp.float64), counts: wp.array2d(dtype=wp.float64), failure: wp.array(dtype=wp.int32))
```

Stage each tracer channel and gate the whole remap on its inventory.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L480-L580)

## particula.execution.particle_field_kernels.retire_fields

*function*

```python
def retire_fields(values: wp.array3d(dtype=Any), zero: Any, before: wp.array2d(dtype=wp.float64), after: wp.array2d(dtype=wp.float64), removed: wp.array2d(dtype=wp.float64), additive: int, failure: wp.array(dtype=wp.int32))
```

Preserve per-particle values under count loss and clear retired slots.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L333-L359)

## particula.execution.particle_field_kernels.validate_fields

*function*

```python
def validate_fields(values: wp.array3d(dtype=Any), lower: Any, upper: Any, zero: Any, counts: wp.array2d(dtype=wp.float64), source: wp.array2d(dtype=wp.float64), removed: wp.array2d(dtype=wp.float64), additive: int, failure: wp.array(dtype=wp.int32))
```

Check active bounds, inactive clearing and finite inventory ledgers.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L602-L632)
