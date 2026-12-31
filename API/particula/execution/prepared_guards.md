# particula.execution.prepared_guards

*module*

Persistent device failure admission for prepared scientific sequences.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_guards.py#L1-L1)

## particula.execution.prepared_guards._GAS_CONSTANT

*attribute* · *module attribute*

```python
_GAS_CONSTANT = wp.constant(wp.float64(GAS_CONSTANT))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_guards.py#L13-L13)

## particula.execution.prepared_guards._HALF_RANGE

*attribute* · *module attribute*

```python
_HALF_RANGE = wp.constant(wp.float64(2.0 ** 1023))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_guards.py#L19-L19)

## particula.execution.prepared_guards._MIN_NORMAL

*attribute* · *module attribute*

```python
_MIN_NORMAL = wp.constant(wp.float64(float_info.min))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_guards.py#L14-L14)

## particula.execution.prepared_guards._MIN_RESOLVABLE

*attribute* · *module attribute*

```python
_MIN_RESOLVABLE = wp.constant(wp.float64(float_info.min * 2.0 ** 53))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_guards.py#L20-L20)

## particula.execution.prepared_guards._NEAR_OVERFLOW

*attribute* · *module attribute*

```python
_NEAR_OVERFLOW = wp.constant(wp.float64(float_info.max - 3 * ulp(float_info.max)))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_guards.py#L22-L24)

## particula.execution.prepared_guards._SCALE_DOWN

*attribute* · *module attribute*

```python
_SCALE_DOWN = wp.constant(wp.float64(2.0 ** -28))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_guards.py#L18-L18)

## particula.execution.prepared_guards._SPLITTER

*attribute* · *module attribute*

```python
_SPLITTER = wp.constant(wp.float64(2.0 ** 27 + 1.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_guards.py#L15-L15)

## particula.execution.prepared_guards._SPLIT_LIMIT

*attribute* · *module attribute*

```python
_SPLIT_LIMIT = wp.constant(wp.float64(2.0 ** 996))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_guards.py#L17-L17)

## particula.execution.prepared_guards._product_error

*function*

```python
def _product_error(a: wp.float64, b: wp.float64, product: wp.float64)
```

Recover a*b - product using Dekker's binary64 split.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_guards.py#L27-L37)

## particula.execution.prepared_guards.advance_clock

*function*

```python
def advance_clock(clock: wp.array(dtype=wp.float64), time_step: wp.float64, failure: wp.array(dtype=wp.int32))
```

Advance absolute time only after a successful complete process cycle.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_guards.py#L174-L183)

## particula.execution.prepared_guards.equal_active_counts

*function*

```python
def equal_active_counts(counts: wp.array2d(dtype=wp.float64), failure: wp.array(dtype=wp.int32))
```

Reject an evolving unequal-weight cohort before any collision writer.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_guards.py#L40-L59)

## particula.execution.prepared_guards.latch_nucleation_failure

*function*

```python
def latch_nucleation_failure(pipeline: wp.array(dtype=wp.int32), p1: wp.array(dtype=wp.int32), p2: wp.array(dtype=wp.int32), p3: wp.array(dtype=wp.int32), molecule: wp.array(dtype=wp.int32), p4: wp.array(dtype=wp.int32), resampling_invalid: wp.array(dtype=wp.int32), resampling_failed: wp.array(dtype=wp.int32), scaling: wp.array(dtype=wp.int32), final: wp.array(dtype=wp.int32), commit: wp.array(dtype=wp.int32), saved: wp.array(dtype=wp.int32), failure: wp.array(dtype=wp.int32))
```

Retain the first source failure and its phase diagnostics forever.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_guards.py#L62-L96)

## particula.execution.prepared_guards.refresh_saturation

*function*

```python
def refresh_saturation(concentration: wp.array2d(dtype=wp.float64), molar_mass: wp.array(dtype=wp.float64), vapor_pressure: wp.array2d(dtype=wp.float64), temperature: wp.array(dtype=wp.float64), saturation: wp.array2d(dtype=wp.float64), gated_precursor: int, failure: wp.array(dtype=wp.int32))
```

Refresh full-gas ratios only while the sequence remains valid.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_guards.py#L99-L171)
