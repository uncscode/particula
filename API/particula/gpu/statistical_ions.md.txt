# particula.gpu.statistical_ions

*module*

Staged Warp event races for explicit ions and statistical aerosols.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L1-L1)

## particula.gpu.statistical_ions._DEPLETION_ROUNDOFF

*attribute* · *module attribute*

```python
_DEPLETION_ROUNDOFF = wp.constant(wp.float64(DEPLETION_ROUNDOFF))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L18-L18)

## particula.gpu.statistical_ions._LIMIT

*attribute* · *module attribute*

```python
_LIMIT = wp.constant(wp.uint64(2 ** 64 - 1))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L21-L21)

## particula.gpu.statistical_ions._NEGATIVE

*attribute* · *module attribute*

```python
_NEGATIVE = wp.constant(wp.float64(NEGATIVE_ION_MASS))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L20-L20)

## particula.gpu.statistical_ions._ONE

*attribute* · *module attribute*

```python
_ONE = wp.constant(wp.float64(1.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L23-L23)

## particula.gpu.statistical_ions._POSITIVE

*attribute* · *module attribute*

```python
_POSITIVE = wp.constant(wp.float64(POSITIVE_ION_MASS))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L19-L19)

## particula.gpu.statistical_ions._ZERO

*attribute* · *module attribute*

```python
_ZERO = wp.constant(wp.float64(0.0))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L22-L22)

## particula.gpu.statistical_ions._IonArrays

*class*

```python
class _IonArrays
```

Trial aerosol cohorts, separate ion counts, ledgers and RNG state.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L26-L39)

### particula.gpu.statistical_ions._IonArrays.charge

*attribute* · *instance attribute*

```python
charge: wp.array2d(dtype=wp.int64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L32-L32)

### particula.gpu.statistical_ions._IonArrays.count

*attribute* · *instance attribute*

```python
count: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L31-L31)

### particula.gpu.statistical_ions._IonArrays.counters

*attribute* · *instance attribute*

```python
counters: wp.array(dtype=wp.uint64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L37-L37)

### particula.gpu.statistical_ions._IonArrays.density

*attribute* · *instance attribute*

```python
density: wp.array(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L38-L38)

### particula.gpu.statistical_ions._IonArrays.keys

*attribute* · *instance attribute*

```python
keys: wp.array(dtype=wp.uint64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L36-L36)

### particula.gpu.statistical_ions._IonArrays.ledger

*attribute* · *instance attribute*

```python
ledger: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L35-L35)

### particula.gpu.statistical_ions._IonArrays.mass

*attribute* · *instance attribute*

```python
mass: wp.array3d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L30-L30)

### particula.gpu.statistical_ions._IonArrays.origin

*attribute* · *instance attribute*

```python
origin: wp.array2d(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L33-L33)

### particula.gpu.statistical_ions._IonArrays.pools

*attribute* · *instance attribute*

```python
pools: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L34-L34)

### particula.gpu.statistical_ions._IonArrays.volume

*attribute* · *instance attribute*

```python
volume: wp.array(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L39-L39)

## particula.gpu.statistical_ions._add

*function*

```python
def _add(values: wp.array2d(dtype=wp.float64), box: int, column: int, amount: wp.float64)
```

Apply a checked count change with the NumPy depletion convention.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L120-L134)

## particula.gpu.statistical_ions._advance

*function*

```python
def _advance(stage: _IonArrays, positive: int, negative: int, duration: wp.float64, production: wp.float64, recombination: wp.float64, omitted: int, max_events: int, tables: wp.array3d(dtype=wp.float64), prefix: wp.array2d(dtype=wp.float64), status: wp.array(dtype=wp.int32))
```

Simulate one independent ion event race per box.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L226-L275)

## particula.gpu.statistical_ions._apply

*function*

```python
def _apply(stage: _IonArrays, box: int, event: int, positive: int, negative: int)
```

Stage one ion-pair source, recombination or weighted attachment.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L137-L185)

## particula.gpu.statistical_ions._build_prefix

*function*

```python
def _build_prefix(stage: _IonArrays, box: int, production: wp.float64, recombination: wp.float64, omitted: int, tables: wp.array3d(dtype=wp.float64), prefix: wp.array2d(dtype=wp.float64))
```

Accumulate pair and attachment rates in stable polarity order (s⁻¹).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L61-L105)

## particula.gpu.statistical_ions._frequency

*function*

```python
def _frequency(coefficient: wp.float64, left: wp.float64, right: wp.float64, volume: wp.float64)
```

Scale a binary collision rate by the inverse represented event count.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L42-L58)

## particula.gpu.statistical_ions._select_event

*function*

```python
def _select_event(box: int, prefix: wp.array2d(dtype=wp.float64), draw: wp.float64, total: wp.float64)
```

Select the first cumulative rate above the draw, guarding roundoff.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L188-L200)

## particula.gpu.statistical_ions._valid_transfer

*function*

```python
def _valid_transfer(before: wp.float64, after: wp.float64, amount: wp.float64)
```

Ensure the signed count or mass change survives float64 rounding.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L108-L117)

## particula.gpu.statistical_ions.advance_ion_stage

*function*

```python
def advance_ion_stage(stage, columns, duration, production, recombination, omitted, max_events, *, device, algorithm_mode='optimized')
```

Advance detached scratch on Warp and download only successful batches.

**Parameters**

- `stage` — Mutable NumPy cohort arrays and ion reservoirs.
- `columns` — Positive and negative dry material indices.
- `duration` — Physical elapsed seconds.
- `production` — Pairs per m³ per second.
- `recombination` — Recombination coefficient (m³/s).
- `omitted` — LF2013 repulsive-rate policy.
- `max_events` — Per-parcel work limit.
- `device` — Explicit Warp CPU or CUDA device.
- `algorithm_mode` (default: `'optimized'`) — Implementation mode: ``"optimized"`` (default, cached per-slot radii/attachment rates and block-cooperative prefix) or ``"reference"`` (textbook single-thread per-event rebuild).

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L278-L391)

## particula.gpu.statistical_ions.validate_ion_targets

*function*

```python
def validate_ion_targets(stage: _IonArrays, positive: int, negative: int, status: wp.array(dtype=wp.int32))
```

Check live cores and LF2013 charges after upstream split operators.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_ions.py#L203-L223)
