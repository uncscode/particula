# particula.execution.prepared_crossings

*module*

Bind diameter crossing counters to committed prepared process updates.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_crossings.py#L1-L1)

## particula.execution.prepared_crossings.PreparedCrossings

*class*

```python
class PreparedCrossings
```

Own pre-update slot volumes and the cumulative product ledger.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_crossings.py#L55-L139)

### particula.execution.prepared_crossings.PreparedCrossings.device

*attribute* · *instance attribute*

```python
device = device
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_crossings.py#L78-L78)

### particula.execution.prepared_crossings.PreparedCrossings.inputs

*attribute* · *instance attribute*

```python
inputs = volumes + [wp.float64(np.pi / 6 * diameter ** 3), counts, context.failure]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_crossings.py#L73-L77)

### particula.execution.prepared_crossings.PreparedCrossings.shape

*attribute* · *instance attribute*

```python
shape = shape
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_crossings.py#L82-L82)

### particula.execution.prepared_crossings.PreparedCrossings.volumes

*attribute* · *instance attribute*

```python
volumes = volumes
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_crossings.py#L81-L81)

### particula.execution.prepared_crossings.PreparedCrossings.wp

*attribute* · *instance attribute*

```python
wp = wp
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_crossings.py#L79-L79)

### particula.execution.prepared_crossings.PreparedCrossings.__init__

*method*

```python
def __init__(context, diameter)
```

Allocate buffers once for a fixed box and slot layout.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_crossings.py#L58-L82)

### particula.execution.prepared_crossings.PreparedCrossings.growth

*method*

```python
def growth()
```

Count new products and verify monotonicity after each substep.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_crossings.py#L95-L104)

### particula.execution.prepared_crossings.PreparedCrossings.save

*method*

```python
def save()
```

Save each slot's pre-update material volume [m³].

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_crossings.py#L84-L93)

### particula.execution.prepared_crossings.PreparedCrossings.wrap

*method*

```python
def wrap(operation, family, bindings)
```

Snapshot parents before each pass and inspect only applied pairs.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_crossings.py#L106-L139)

## particula.execution.prepared_crossings.compile_crossings

*function*

```python
def compile_crossings(_plan, _context)
```

Physical operations run the observer independent of composition order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_crossings.py#L19-L21)

## particula.execution.prepared_crossings.plan_crossings

*function*

```python
def plan_crossings(process, _aerosol)
```

Freeze the diameter and channel definition in restart metadata.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_crossings.py#L11-L16)

## particula.execution.prepared_crossings.validate_crossings

*function*

```python
def validate_crossings(plans, device)
```

Reject unsupported runners and physics before binding resident state.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_crossings.py#L24-L52)
