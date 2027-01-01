# particula.gpu.kernels._statistical_pipeline

*module*

Fixed-address transport between statistical endpoints and event cohorts.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L1-L1)

## particula.gpu.kernels._statistical_pipeline._DEBIT_RTOL

*attribute* · *module attribute*

```python
_DEBIT_RTOL = wp.constant(wp.float64(SOURCE_GAS_DEBIT_RTOL))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L24-L24)

## particula.gpu.kernels._statistical_pipeline._EXACT_CHARGE

*attribute* · *module attribute*

```python
_EXACT_CHARGE = wp.constant(wp.int64(2 ** 53))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L20-L20)

## particula.gpu.kernels._statistical_pipeline._MAX_COUNT

*attribute* · *module attribute*

```python
_MAX_COUNT = wp.constant(wp.float64(float_info.max))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L19-L19)

## particula.gpu.kernels._statistical_pipeline._MAX_ORIGIN

*attribute* · *module attribute*

```python
_MAX_ORIGIN = wp.constant(wp.int64(2 ** 63 - 1))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L23-L23)

## particula.gpu.kernels._statistical_pipeline._MIN_COUNT

*attribute* · *module attribute*

```python
_MIN_COUNT = wp.constant(wp.float64(MIN_POSITIVE_COUNT))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L18-L18)

## particula.gpu.kernels._statistical_pipeline._MIN_EXACT_CHARGE

*attribute* · *module attribute*

```python
_MIN_EXACT_CHARGE = wp.constant(wp.int64(-2 ** 53))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L21-L21)

## particula.gpu.kernels._statistical_pipeline._POOL_LIMIT

*attribute* · *module attribute*

```python
_POOL_LIMIT = wp.constant(wp.float64(2 ** 52))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L22-L22)

## particula.gpu.kernels._statistical_pipeline.Edges

*class*

```python
class Edges
```

Endpoint pairs with row, template group, draws, resolution and origin.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L27-L35)

### particula.gpu.kernels._statistical_pipeline.Edges.counters

*attribute* · *instance attribute*

```python
counters: wp.array(dtype=wp.uint64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L34-L34)

### particula.gpu.kernels._statistical_pipeline.Edges.labels

*attribute* · *instance attribute*

```python
labels: wp.array3d(dtype=wp.int64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L32-L32)

### particula.gpu.kernels._statistical_pipeline.Edges.next_origin

*attribute* · *instance attribute*

```python
next_origin: wp.array(dtype=wp.int64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L35-L35)

### particula.gpu.kernels._statistical_pipeline.Edges.particles

*attribute* · *instance attribute*

```python
particles: WarpParticleData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L31-L31)

### particula.gpu.kernels._statistical_pipeline.Edges.pools

*attribute* · *instance attribute*

```python
pools: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L33-L33)

## particula.gpu.kernels._statistical_pipeline._check_exchange_counts

*function*

```python
def _check_exchange_counts(trial: Edges, receiver: int, used: int, failure: wp.array(dtype=wp.int32))
```

Check each occupied slot after matching flanks combine.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L538-L547)

## particula.gpu.kernels._statistical_pipeline._check_inventories

*function*

```python
def _check_inventories(live: Edges, box: int, next_origin: wp.int64, failure: wp.array(dtype=wp.int32))
```

Report exhausted product identifiers or invalid free ion counts.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L208-L223)

## particula.gpu.kernels._statistical_pipeline._collision_group

*function*

```python
def _collision_group(live: Edges, box: int, slot: int, collision: bool)
```

Map a persistent origin to a bounded index for finite pair counts.

Local template groups occupy the first half of the workspace. Exchange
writes retained flanks first, so a returning fraction can use its local
group even when the two flanks have grown to different masses.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L38-L62)

## particula.gpu.kernels._statistical_pipeline._destination

*function*

```python
def _destination(live: Edges, trial: Edges, donor: int, receiver: int, source: int, used: int)
```

Find an exact incoming match or use the next available slot.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L417-L429)

## particula.gpu.kernels._statistical_pipeline._matches

*function*

```python
def _matches(live: Edges, trial: Edges, donor: int, receiver: int, source: int, target: int)
```

Combine only identical charged flanks of matching resolution.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L385-L414)

## particula.gpu.kernels._statistical_pipeline._receive

*function*

```python
def _receive(live: Edges, trial: Edges, donor: int, receiver: int, source: int, used: int, share: wp.float64)
```

Keep local rows first, adding physical counts from a frozen donor.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L432-L475)

## particula.gpu.kernels._statistical_pipeline._stage_sidecars

*function*

```python
def _stage_sidecars(live: Edges, trial: Edges, box: int)
```

Stage each box's random counter, free ions and shared origin range.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L65-L81)

## particula.gpu.kernels._statistical_pipeline._subgroup_total

*function*

```python
def _subgroup_total(trial: Edges, receiver: int, used: int, origin: wp.int64)
```

Sum flanks in snapshot order, including fractions returning home.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L492-L503)

## particula.gpu.kernels._statistical_pipeline._survive

*function*

```python
def _survive(live: Edges, trial: Edges, box: int, slot: int, origin: int, total: wp.float64, charge: wp.int64, failure: wp.array(dtype=wp.int32))
```

Preserve shape and composition while changing multiplicity.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L146-L205)

## particula.gpu.kernels._statistical_pipeline._transfer_group

*function*

```python
def _transfer_group(edges: Edges, box: int, slot: int)
```

Keep the fitted donor address for checkpoint validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L373-L382)

## particula.gpu.kernels._statistical_pipeline._transfer_pools

*function*

```python
def _transfer_pools(live: Edges, trial: Edges, receiver: int, donor: int, share: wp.float64)
```

Reject an unrepresentable free ion inventory before publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L478-L489)

## particula.gpu.kernels._statistical_pipeline._valid_staged_count

*function*

```python
def _valid_staged_count(trial: Edges, box: int, slot: int, slots: int)
```

Check one completed flank and its subgroup after counts combine.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L506-L524)

## particula.gpu.kernels._statistical_pipeline.attenuate

*function*

```python
def attenuate(amount: wp.array2d(dtype=wp.float64), depth: wp.float64, failure: wp.array(dtype=wp.int32))
```

Dilute a concentration or physical count by the same survival law.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L590-L601)

## particula.gpu.kernels._statistical_pipeline.check_domain

*function*

```python
def check_domain(precursor: wp.array(dtype=wp.float64), temperature: wp.array(dtype=wp.float64), saturation: wp.array2d(dtype=wp.float64), lane: int, lower: wp.float64, upper: wp.float64, minimum: wp.float64, maximum: wp.float64, ceiling: wp.float64, invalid: wp.array(dtype=wp.int32), failure: wp.array(dtype=wp.int32))
```

Recheck the birth law after earlier operators change local forcing.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L612-L638)

## particula.gpu.kernels._statistical_pipeline.cleanup

*function*

```python
def cleanup(pools: wp.array2d(dtype=wp.float64))
```

Export neutral pairs after the positive interval's ion events.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L604-L609)

## particula.gpu.kernels._statistical_pipeline.debit_source

*function*

```python
def debit_source(concentration: wp.array2d(dtype=wp.float64), removal: wp.array2d(dtype=wp.float64), status: wp.array(dtype=wp.int32), failure: wp.array(dtype=wp.int32))
```

Apply the validated debit only for successfully admitted points.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L359-L370)

## particula.gpu.kernels._statistical_pipeline.exchange

*function*

```python
def exchange(live: Edges, trial: Edges, order: wp.array(dtype=wp.int32), matrix: wp.array2d(dtype=wp.float64), failure: wp.array(dtype=wp.int32))
```

Transfer extensive endpoint and free ion counts without cascading.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L550-L587)

## particula.gpu.kernels._statistical_pipeline.gather

*function*

```python
def gather(live: Edges, trial: Edges, state: Cohorts, point: wp.array2d(dtype=wp.bool), radius: wp.array2d(dtype=wp.float64), effective: wp.array2d(dtype=wp.float64), status: wp.array(dtype=wp.int32), collision: bool, failure: wp.array(dtype=wp.int32))
```

Integrate flanks for event selection, retaining their origins.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L84-L143)

## particula.gpu.kernels._statistical_pipeline.publish

*function*

```python
def publish(live: Edges, trial: Edges, transport: bool, failure: wp.array(dtype=wp.int32))
```

Commit endpoints and continuation state only after all boxes passed.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L284-L314)

## particula.gpu.kernels._statistical_pipeline.scatter

*function*

```python
def scatter(live: Edges, trial: Edges, state: Cohorts, role: int, status: wp.array(dtype=wp.int32), failure: wp.array(dtype=wp.int32))
```

Scale survivor endpoint counts and append new exact point products.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L226-L281)

## particula.gpu.kernels._statistical_pipeline.validate_birth_counts

*function*

```python
def validate_birth_counts(trial: Edges, failure: wp.array(dtype=wp.int32))
```

Check matching points after all flanks have finished scattering.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L527-L535)

## particula.gpu.kernels._statistical_pipeline.validate_source_debit

*function*

```python
def validate_source_debit(concentration: wp.array2d(dtype=wp.float64), removal: wp.array2d(dtype=wp.float64), event_mass: wp.array(dtype=wp.float64), admitted: wp.array(dtype=wp.float64), invalid: wp.array(dtype=wp.int32), failure: wp.array(dtype=wp.int32))
```

Reject a rounded or unrepresentable gas debit before admitting points.

Compare the actual change in kg/m³ to the requested debit for every
vapor. The kernel boundary keeps all gas lanes unchanged on failure.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_pipeline.py#L317-L356)
