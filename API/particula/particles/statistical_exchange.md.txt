# particula.particles.statistical_exchange

*module*

Conservative exchange of fitted statistical shapes between fixed boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L1-L1)

## particula.particles.statistical_exchange.StatisticalExchange

*class* · *dataclass*

```python
class StatisticalExchange
```

Simultaneous, closed transport of aerosols and optional free ions.

**Attributes**

- `edges` (`tuple[tuple[int, int, float], ...]`) — Directed (donor ID, receiver ID, fractional rate in 1/s) triples. One explicit step transfers rate times duration of the initial physical count. The sum leaving a donor cannot exceed one. Gas, air volume and thermodynamic forcing remain local.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L21-L101)

### particula.particles.statistical_exchange.StatisticalExchange.edges

*attribute* · *instance attribute*

```python
edges: tuple[tuple[int, int, float], ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L32-L32)

### particula.particles.statistical_exchange.StatisticalExchange.__init__

*method*

```python
def __init__(edges: tuple[tuple[int, int, float], ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L0-L0)

### particula.particles.statistical_exchange.StatisticalExchange.apply

*method*

```python
def apply(particles, time_step, ions=None)
```

Commit all destination boxes only after successful reconstruction.

**Parameters**

- `particles` — Statistical population with a common registry.
- `time_step` — Transfer interval in seconds. Physics owns the clock.
- `ions` (default: `None`) — Optional free and neutral pools bound to these boxes.

**Returns**

- Detached updated ion inventory or None. Attached material travels
- only as part of the fitted shapes.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L72-L101)

### particula.particles.statistical_exchange.StatisticalExchange.matrix

*method*

```python
def matrix(box_ids, time_step)
```

Return receiver-by-donor fractions for a single synchronous step.

**Parameters**

- `box_ids` — Stable physical IDs in local storage order.
- `time_step` — Nonnegative interval in seconds.

**Returns**

- Column-stochastic transfer matrix including retained material.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L34-L70)

## particula.particles.statistical_exchange._close_exchange_counts

*function*

```python
def _close_exchange_counts(relative, totals, scale)
```

Close each split in place and reject nonfinite stored counts.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L443-L465)

## particula.particles.statistical_exchange._combine_flank

*function*

```python
def _combine_flank(mass, parts, draws, original)
```

Sum compatible fragments once, retaining the first diagnostic budget.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L636-L645)

## particula.particles.statistical_exchange._get_exchange_packets

*function*

```python
def _get_exchange_packets(particles)
```

Assign distinct network-local keys to newly fitted donor subgroups.

Surviving fractions keep their key through subsequent transfers and
checkpoints. Otherwise a bidirectional split doubles the number of
stored copies on every step. Fresh fits receive new keys.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L144-L168)

## particula.particles.statistical_exchange._get_rebuilt_origins

*function*

```python
def _get_rebuilt_origins(template, index, source_groups)
```

Retain surviving origins and allocate disjoint IDs for new products.

**Parameters**

- `template` — Frozen population before the operator advanced any box.
- `index` — Box position in the template.
- `source_groups` — Original subgroup index per output group. Indices beyond the original groups identify newly appended products.

**Returns**

- Network-wide IDs in output order, or None for a box that has never
- participated in exchange. Its first transfer assigns its IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L171-L201)

## particula.particles.statistical_exchange._group_products

*function*

```python
def _group_products(keys, wet_mass, counts)
```

Map flanks to products in encounter order before assigning buffer rows.

**Parameters**

- `keys` — One donor-scoped subgroup identifier per flank.
- `wet_mass` — Total wet mass per flank in kg.
- `counts` — Physical particle count per flank.

**Returns**

- First flank per product, product index per flank and mean wet mass
- per member of each product in kg.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L204-L224)

## particula.particles.statistical_exchange._limit_exchange_weights

*function*

```python
def _limit_exchange_weights(counts, totals, rows, weights, masses, edge_group)
```

Protect small endpoints and trace mass while limiting moment growth.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L243-L319)

## particula.particles.statistical_exchange._lost_trace

*function*

```python
def _lost_trace(masses, counts, relative, scale, rows, edge_group)
```

Return lost flanks, limits, alternatives and rows with wide sums.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L342-L440)

## particula.particles.statistical_exchange._next_exchange_origin

*function*

```python
def _next_exchange_origin(packets)
```

Return the first unused subgroup ID above the live network range.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L132-L141)

## particula.particles.statistical_exchange._pack_exchange_counts

*function*

```python
def _pack_exchange_counts(counts, totals, rows, weights, masses, originals=(), *, edge_group=None, repack_rows=None)
```

Pack physical flanks at their source totals, adjusting weights in place.

Each total comes from summing the source endpoints *before* scaling.
Independently scaled endpoints need not add back to that same value.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L468-L542)

## particula.particles.statistical_exchange._physical_count_sums

*function*

```python
def _physical_count_sums(keys, totals, size)
```

Sum the represented flank counts independently of packet order.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L227-L240)

## particula.particles.statistical_exchange._receiver

*function*

```python
def _receiver(particles, packets, index, weights)
```

Keep local rows and map incoming shapes by wet mass, without redraws.

Identical flanks within an incoming subgroup add their endpoint counts.
Separate donor subgroups keep their distinct-member corrections even
when the row budget places them together.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L648-L788)

## particula.particles.statistical_exchange._retain_donor

*function*

```python
def _retain_donor(box, packet, fraction)
```

Reuse the donor's geometry if scaling preserves counts and traces.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L560-L633)

## particula.particles.statistical_exchange._retained_count_drift

*function*

```python
def _retained_count_drift(relative, before, after, fraction, expected)
```

Detect lost integers and exactly representable shares of a count.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L545-L557)

## particula.particles.statistical_exchange._stored_trace_sums

*function*

```python
def _stored_trace_sums(amount, index, edge, edge_group)
```

Add the selected endpoint masses in the inventory readers' order.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L322-L339)

## particula.particles.statistical_exchange.mix_statistical_particles

*function*

```python
def mix_statistical_particles(particles, transfer)
```

Rebuild detached receivers from physical fractions of frozen sources.

**Parameters**

- `particles` — Original statistical source population.
- `transfer` — Nonnegative receiver-by-source fractions, one column per original box. May represent several consecutive transfer steps.

**Returns**

- Detached boxes with the same capacities, clocks and physical IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L104-L129)
