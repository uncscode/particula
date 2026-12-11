# particula.gpu.kernels._statistical_size_first

*module*

Brownian size-stratified Poisson proposals for weighted cohort collisions.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L1-L1)

## particula.gpu.kernels._statistical_size_first.BIN_COUNT

*attribute* · *module attribute*

```python
BIN_COUNT = 32
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L23-L23)

## particula.gpu.kernels._statistical_size_first.TILE_SLOTS

*attribute* · *module attribute*

```python
TILE_SLOTS = 128
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L24-L24)

## particula.gpu.kernels._statistical_size_first._BOUND_PAD

*attribute* · *module attribute*

```python
_BOUND_PAD = wp.constant(wp.float64(1.0 + 32.0 * 2.220446049250313e-16))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L26-L26)

## particula.gpu.kernels._statistical_size_first._LAST_FOUR

*attribute* · *module attribute*

```python
_LAST_FOUR = wp.constant(wp.uint64(2 ** 64 - 5))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L25-L25)

## particula.gpu.kernels._statistical_size_first.Envelope

*class*

```python
class Envelope
```

Size bin assignment, maxima, proposal CDF and per-box work counts.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L29-L39)

### particula.gpu.kernels._statistical_size_first.Envelope.bin_index

*attribute* · *instance attribute*

```python
bin_index: wp.array2d(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L33-L33)

### particula.gpu.kernels._statistical_size_first.Envelope.cumulative

*attribute* · *instance attribute*

```python
cumulative: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L36-L36)

### particula.gpu.kernels._statistical_size_first.Envelope.maxima

*attribute* · *instance attribute*

```python
maxima: wp.array3d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L35-L35)

### particula.gpu.kernels._statistical_size_first.Envelope.proposals

*attribute* · *instance attribute*

```python
proposals: wp.array(dtype=wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L37-L37)

### particula.gpu.kernels._statistical_size_first.Envelope.radius_range

*attribute* · *instance attribute*

```python
radius_range: wp.array2d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L38-L38)

### particula.gpu.kernels._statistical_size_first.Envelope.tile_prefix

*attribute* · *instance attribute*

```python
tile_prefix: wp.array3d(dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L39-L39)

## particula.gpu.kernels._statistical_size_first._draw_members

*function*

```python
def _draw_members(state: exact.Cohorts, race: exact.Race, envelope: Envelope, box: wp.int32, key: wp.uint64, cursor: wp.uint64)
```

Choose an ordered pair of size bins, then one physical cohort in each.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L256-L287)

## particula.gpu.kernels._statistical_size_first._kernel_bound

*function*

```python
def _kernel_bound(envelope: Envelope, box: wp.int32, first: wp.int32, second: wp.int32)
```

Bound the encounter rate (m³/s) of any members of two size bins.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L144-L160)

## particula.gpu.kernels._statistical_size_first._select_bin_pair

*function*

```python
def _select_bin_pair(envelope: Envelope, box: wp.int32, threshold: wp.float64)
```

Invert the ordered size-pair CDF, allowing for a rounded endpoint.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L201-L217)

## particula.gpu.kernels._statistical_size_first._select_member

*function*

```python
def _select_member(state: exact.Cohorts, envelope: Envelope, extent: wp.int32, box: wp.int32, group: wp.int32, uniform: wp.float64)
```

Sample an oriented flank inside a bin in stable physical slot order.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L220-L253)

## particula.gpu.kernels._statistical_size_first._try_candidate

*function*

```python
def _try_candidate(state: exact.Cohorts, race: exact.Race, forcing: exact.Forcing, envelope: Envelope, box: wp.int32, key: wp.uint64, cursor: wp.uint64, max_events: wp.int32, capture: CaptureData)
```

Thin an ordered proposal with the finite-population physical pair law.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L290-L340)

## particula.gpu.kernels._statistical_size_first.group_hazards

*function*

```python
def group_hazards(race: exact.Race, forcing: exact.Forcing, envelope: Envelope)
```

Evaluate up to 32² ordered size-bin proposal rates per parcel.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L163-L182)

## particula.gpu.kernels._statistical_size_first.group_members

*function*

```python
def group_members(race: exact.Race, forcing: exact.Forcing, envelope: Envelope)
```

Evaluate transport per flank and reduce four maxima by wet size bin.

Each term in the reciprocal Fuchs kernel decreases with radius, diffusion,
absolute collection length and speed. Independent maxima therefore bound
encounter rates even when members in a bin have different composition.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L65-L115)

## particula.gpu.kernels._statistical_size_first.live_extents

*function*

```python
def live_extents(state: exact.Cohorts, extent: wp.array(dtype=wp.int32))
```

Read the occupied prefix length per box after the staged update.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L393-L406)

## particula.gpu.kernels._statistical_size_first.prefix_hazards

*function*

```python
def prefix_hazards(race: exact.Race, envelope: Envelope)
```

Build a row-major size-pair CDF and store its total proposal rate.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L185-L198)

## particula.gpu.kernels._statistical_size_first.prefix_tiles

*function*

```python
def prefix_tiles(envelope: Envelope)
```

Store each bin's ordered tile CDF and total candidate weight.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L132-L141)

## particula.gpu.kernels._statistical_size_first.radius_bounds

*function*

```python
def radius_bounds(race: exact.Race, envelope: Envelope)
```

Reduce occupied wet radii (m) without a serial cohort scan.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L54-L62)

## particula.gpu.kernels._statistical_size_first.reset_ranges

*function*

```python
def reset_ranges(envelope: Envelope)
```

Reset bin maxima and parcel radius extrema before classifying cohorts.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L42-L51)

## particula.gpu.kernels._statistical_size_first.thin_until_collision

*function*

```python
def thin_until_collision(state: exact.Cohorts, race: exact.Race, forcing: exact.Forcing, envelope: Envelope, key: wp.array(dtype=wp.uint64), counter: wp.array(dtype=wp.uint64), duration: wp.float64, max_events: wp.int32, max_proposals: wp.int32, capture: CaptureData)
```

Reuse the envelope until a real product changes the size bins.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L343-L390)

## particula.gpu.kernels._statistical_size_first.tile_weights

*function*

```python
def tile_weights(state: exact.Cohorts, race: exact.Race, envelope: Envelope)
```

Accumulate stable, within-bin proposal weights for 128-slot tiles.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/kernels/_statistical_size_first.py#L118-L129)
