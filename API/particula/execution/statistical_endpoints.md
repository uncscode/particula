# particula.execution.statistical_endpoints

*module*

Host boundaries of the fixed-capacity statistical endpoint carrier.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_endpoints.py#L1-L1)

## particula.execution.statistical_endpoints.StatisticalPipeline

*class* · *dataclass*

```python
class StatisticalPipeline
```

Binding metadata and device continuation arrays.

**Attributes**

- `state` (`Any`) — Detached initial fitted template with clock origins.
- `coupling` (`StatisticalCoupling`) — Frozen map, ion species and kinetic settings.
- `signature` (`tuple`) — Data-only identity of the ordered process configuration.
- `side` (`tuple`) — Labels, current pools, RNG keys and counters in box order, followed by the next unused network-wide product origin.
- `source` (`Any`) — Detached birth process for forcing-domain validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_endpoints.py#L247-L359)

### particula.execution.statistical_endpoints.StatisticalPipeline.coupling

*attribute* · *instance attribute*

```python
coupling: StatisticalCoupling
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_endpoints.py#L261-L261)

### particula.execution.statistical_endpoints.StatisticalPipeline.side

*attribute* · *instance attribute*

```python
side: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_endpoints.py#L263-L263)

### particula.execution.statistical_endpoints.StatisticalPipeline.signature

*attribute* · *instance attribute*

```python
signature: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_endpoints.py#L262-L262)

### particula.execution.statistical_endpoints.StatisticalPipeline.source

*attribute* · *instance attribute*

```python
source: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_endpoints.py#L264-L264)

### particula.execution.statistical_endpoints.StatisticalPipeline.state

*attribute* · *instance attribute*

```python
state: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_endpoints.py#L260-L260)

### particula.execution.statistical_endpoints.StatisticalPipeline.__init__

*method*

```python
def __init__(state: Any, coupling: StatisticalCoupling, signature: tuple, side: tuple, source: Any) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_endpoints.py#L0-L0)

### particula.execution.statistical_endpoints.StatisticalPipeline.checkpoint

*method*

```python
def checkpoint(inner)
```

Pair canonical native bytes with the fixed statistical topology.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_endpoints.py#L305-L317)

### particula.execution.statistical_endpoints.StatisticalPipeline.inventory

*method*

```python
def inventory()
```

Return a detached snapshot of the statistical ion inventory.

**Returns**

- A StatisticalIonInventory or None if no inventory is bound.
- Its counts array has shape (n_boxes, 3) with physical counts
- of positive ions, negative ions and neutral products, in that
- order, independent of the dry species order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_endpoints.py#L289-L303)

### particula.execution.statistical_endpoints.StatisticalPipeline.restore

*method*

```python
def restore(nodes, elapsed)
```

Download only at observation and advance the physical clocks once.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_endpoints.py#L266-L287)

### particula.execution.statistical_endpoints.StatisticalPipeline.validate_forcing

*method*

```python
def validate_forcing(owner, updates, concentration=None)
```

Check changes against current gas and temperature at a barrier.

A birth law can depend on the preceding gas depletion or heating.
Only read the small forcing arrays, never particle state, and only
when validating an explicit host update to a source simulation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_endpoints.py#L319-L359)

## particula.execution.statistical_endpoints._get_endpoint_intervals

*function*

```python
def _get_endpoint_intervals(state, growth, collision)
```

Validate the shared water lane and select the finer solver resolution.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_endpoints.py#L32-L55)

## particula.execution.statistical_endpoints._get_endpoint_packets

*function*

```python
def _get_endpoint_packets(particles, intervals, collision, capacity)
```

Bound the full-rank workspace before subdividing any packet.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_endpoints.py#L58-L103)

## particula.execution.statistical_endpoints._restore_box

*function*

```python
def _restore_box(particles, index, nodes, labels)
```

Rebuild native rows from live flanks, retaining each product's role.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_endpoints.py#L167-L244)

## particula.execution.statistical_endpoints.build_endpoints

*function*

```python
def build_endpoints(state, growth, collision, capacity)
```

Allocate two physical endpoints per flank with a fixed vacant reserve.

**Parameters**

- `state` — Detached statistical aerosol.
- `growth` — Optional fixed-step solver. Liquid water must be last.
- `collision` — Optional full-pair process with its own minimum resolution.
- `capacity` — Total flank slots per box, including initially idle slots.

**Returns**

- Native solver workspace and integer metadata for the fitted flanks.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_endpoints.py#L106-L164)

## particula.execution.statistical_endpoints.initial_side

*function*

```python
def initial_side(labels, particles, coupling, seed, logical_ids)
```

Initialize continuation state using stable box identities.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/statistical_endpoints.py#L362-L374)
