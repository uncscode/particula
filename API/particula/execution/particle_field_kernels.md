# particula.execution.particle_field_kernels

*module*

Resident particle-field lifecycle kernels using native event decisions.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L1-L1)

## particula.execution.particle_field_kernels._EPS

*attribute* · *module attribute*

```python
_EPS = wp.constant(wp.float64(2.220446049250313e-16))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L87-L87)

## particula.execution.particle_field_kernels._INVERSE_RTOL

*attribute* · *module attribute*

```python
_INVERSE_RTOL = wp.constant(wp.float64(1000000000000.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L85-L85)

## particula.execution.particle_field_kernels._MIN_SPLIT_PRODUCT

*attribute* · *module attribute*

```python
_MIN_SPLIT_PRODUCT = wp.constant(wp.float64(1e-270))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L84-L84)

## particula.execution.particle_field_kernels._SPLITTER

*attribute* · *module attribute*

```python
_SPLITTER = wp.constant(wp.float64(2 ** 27 + 1))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L82-L82)

## particula.execution.particle_field_kernels._SPLIT_LIMIT

*attribute* · *module attribute*

```python
_SPLIT_LIMIT = wp.constant(wp.float64(1e+300))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L83-L83)

## particula.execution.particle_field_kernels._TINY

*attribute* · *module attribute*

```python
_TINY = wp.constant(wp.float64(2.2250738585072014e-308))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L86-L86)

## particula.execution.particle_field_kernels._add_inventory

*function*

```python
def _add_inventory(total: wp.float64, low: wp.float64, uncertainty: wp.float64, count: wp.float64, tag: wp.float64, failure: wp.array(dtype=wp.int32))
```

Check represented products, independent of intermediate overlaps.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L141-L157)

## particula.execution.particle_field_kernels._add_weighted

*function*

```python
def _add_weighted(total: wp.float64, low: wp.float64, count: wp.float64, tag: wp.float64)
```

Return signed addition residuals and any product uncertainty.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L108-L138)

## particula.execution.particle_field_kernels._overlap_weight

*function*

```python
def _overlap_weight(overlaps: wp.array2d(dtype=wp.float64), box: int, start: int, stop: int)
```

Sum the actual donor counts for one replacement.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L160-L171)

## particula.execution.particle_field_kernels._split_high

*function*

```python
def _split_high(value: wp.float64)
```

Split a binary64 significand for Dekker's product residual.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L100-L105)

## particula.execution.particle_field_kernels._sum_with_error

*function*

```python
def _sum_with_error(left: wp.float64, right: wp.float64)
```

Return a rounded sum and the signed bits lost in that addition.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L90-L97)

## particula.execution.particle_field_kernels.birth_fields

*function*

```python
def birth_fields(values: wp.array3d(dtype=Any), initial: Any, counts: wp.array2d(dtype=wp.float64), selected: wp.array2d(dtype=wp.int32), selected_counts: wp.array(dtype=wp.int32), source: wp.array2d(dtype=wp.float64), additive: int, failure: wp.array(dtype=wp.int32))
```

Initialize actual activated slots, including reused resampling slots.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L56-L78)

## particula.execution.particle_field_kernels.commit_remap_fields

*function*

```python
def commit_remap_fields(values: wp.array3d(dtype=wp.float64), staged: wp.array3d(dtype=wp.float64), entries: wp.array(dtype=wp.int32), failure: wp.array(dtype=wp.int32))
```

Publish staged tracers only when all boxes and fields passed.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L282-L293)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L329-L342)

## particula.execution.particle_field_kernels.remap_fields

*function*

```python
def remap_fields(values: wp.array3d(dtype=wp.float64), original: wp.array3d(dtype=wp.float64), entries: wp.array(dtype=wp.int32), targets: wp.array2d(dtype=wp.int32), donors: wp.array2d(dtype=wp.int32), overlaps: wp.array2d(dtype=wp.float64), retained: wp.array2d(dtype=wp.int32), replacement_counts: wp.array2d(dtype=wp.float64), counts: wp.array2d(dtype=wp.float64), failure: wp.array(dtype=wp.int32))
```

Stage each tracer channel and gate the whole remap on its inventory.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L174-L274)

## particula.execution.particle_field_kernels.retire_fields

*function*

```python
def retire_fields(values: wp.array3d(dtype=Any), zero: Any, before: wp.array2d(dtype=wp.float64), after: wp.array2d(dtype=wp.float64), removed: wp.array2d(dtype=wp.float64), additive: int, failure: wp.array(dtype=wp.int32))
```

Preserve per-particle values under count loss and clear retired slots.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L27-L53)

## particula.execution.particle_field_kernels.validate_fields

*function*

```python
def validate_fields(values: wp.array3d(dtype=Any), lower: Any, upper: Any, zero: Any, counts: wp.array2d(dtype=wp.float64), source: wp.array2d(dtype=wp.float64), removed: wp.array2d(dtype=wp.float64), additive: int, failure: wp.array(dtype=wp.int32))
```

Check active bounds, inactive clearing and finite inventory ledgers.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/particle_field_kernels.py#L296-L326)
