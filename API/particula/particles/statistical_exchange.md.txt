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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L19-L99)

### particula.particles.statistical_exchange.StatisticalExchange.edges

*attribute* · *instance attribute*

```python
edges: tuple[tuple[int, int, float], ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L30-L30)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L70-L99)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L32-L68)

## particula.particles.statistical_exchange._get_exchange_packets

*function*

```python
def _get_exchange_packets(particles)
```

Assign distinct network-local keys to newly fitted donor subgroups.

Surviving fractions keep their key through subsequent transfers and
checkpoints. Otherwise a bidirectional split doubles the number of
stored copies on every step. Fresh fits receive new keys.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L142-L166)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L169-L199)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L202-L222)

## particula.particles.statistical_exchange._next_exchange_origin

*function*

```python
def _next_exchange_origin(packets)
```

Return the first unused subgroup ID above the live network range.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L130-L139)

## particula.particles.statistical_exchange._receiver

*function*

```python
def _receiver(particles, packets, index, weights)
```

Keep local rows and map incoming shapes by wet mass, without redraws.

Identical flanks within an incoming subgroup add their endpoint counts.
Separate donor subgroups keep their distinct-member corrections even
when the row budget places them together.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L225-L346)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_exchange.py#L102-L127)
