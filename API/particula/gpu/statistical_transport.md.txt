# particula.gpu.statistical_transport

*module*

Resident Warp exchange and regrouping of statistical particles.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L1-L1)

## particula.gpu.statistical_transport.WarpStatisticalParticleTransport

*class*

```python
class WarpStatisticalParticleTransport
```

Own the ledgers and layout workspace for statistical transport.

Calls on one session are sequential. Separate sessions own independent
scratch space and can be advanced in any order. Use to_cpu for an explicit
synchronized copy including the fitted conditional shapes.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L18-L336)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport._classes

*attribute* · *instance attribute*

```python
_classes: wp.array = wp.array(source._classes, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L50-L50)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport._count_terms

*attribute* · *instance attribute*

```python
_count_terms: wp.array = wp.array(source._count_terms, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L57-L59)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport._diameter

*attribute* · *instance attribute*

```python
_diameter: wp.array = wp.array(source._diameter, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L51-L53)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport._endpoint_minima

*attribute* · *instance attribute*

```python
_endpoint_minima: wp.array = wp.array(source._min_unit_counts, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L54-L56)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport._exact_minima

*attribute* · *instance attribute*

```python
_exact_minima = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L60-L60)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport._initial_order

*attribute* · *instance attribute*

```python
_initial_order: wp.array = wp.array(source._initial_order, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L44-L46)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport._inventory

*attribute* · *instance attribute*

```python
_inventory: wp.array = wp.array(np.column_stack((source._counts, source._water, source._cloud * source._counts, source._masses)), device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L61-L71)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport._length

*attribute* · *instance attribute*

```python
_length = len(source._counts)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L75-L75)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport._priority

*attribute* · *instance attribute*

```python
_priority = wp.empty(self._length, dtype=wp.float64, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L76-L78)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport._receive_order

*attribute* · *instance attribute*

```python
_receive_order: wp.array = wp.array(source._receive_order, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L47-L49)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport._scratch

*attribute* · *instance attribute*

```python
_scratch = kernels._RowWorkspace()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L79-L79)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport._source

*attribute* · *instance attribute*

```python
_source = deepcopy(source)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L35-L35)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport._staged_starts

*attribute* · *instance attribute*

```python
_staged_starts: wp.array = wp.empty_like(self._starts)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L42-L42)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport._staged_weights

*attribute* · *instance attribute*

```python
_staged_weights: wp.array = wp.empty_like(self._weights)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L41-L41)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport._starts

*attribute* · *instance attribute*

```python
_starts: wp.array = wp.array(source._starts.astype(np.int32), device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L37-L39)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport._status

*attribute* · *instance attribute*

```python
_status: wp.array = wp.zeros(3, dtype=wp.int32, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L43-L43)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport._totals

*attribute* · *instance attribute*

```python
_totals = wp.empty(self._inventory.shape[1], dtype=wp.float64, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L72-L74)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport._weights

*attribute* · *instance attribute*

```python
_weights: wp.array = wp.array(source._weights, device=self.device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L36-L36)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport.device

*attribute* · *instance attribute*

```python
device = str(wp.get_device(device))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L34-L34)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport.__init__

*method*

```python
def __init__(source: StatisticalParticleTransport, *, device: str)
```

Upload an independent transport session to Warp CPU or CUDA.

**Parameters**

- `source` (`StatisticalParticleTransport`) — Initialized single- or two-parcel CPU transport session.
- `device` (`str`) — Explicit Warp device, such as cpu or cuda:0.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L26-L91)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport._adjust

*method*

```python
def _adjust(weights, starts, parcel, applied, attempts, fill_only, status)
```

Adjust staged row boundaries using the current inventory totals.

**Parameters**

- `weights` — Candidate device ledger.
- `starts` — Candidate row boundary mask on the device.
- `parcel` — Target parcel index.
- `applied` — Updated cloud allocation fraction.
- `attempts` — Maximum requested moves.
- `fill_only` — Stop when the core budget is reached on admission.
- `status` — Device transaction error, arrival and move counters.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L118-L169)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport._stage_exchange

*method*

```python
def _stage_exchange(donor, fraction)
```

Check the proposed weights and layout before committing either.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L211-L268)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport._sum_inventory

*method*

```python
def _sum_inventory(weights, parcel)
```

Reduce resident count, water and dry species inventories.

**Parameters**

- `weights` — Device multiplicity ledger for the candidate state.
- `parcel` — Session-local parcel index.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L104-L116)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport.exchange

*method*

```python
def exchange(donor, fraction)
```

Transfer multiplicity on device and commit both parcel ledgers.

**Parameters**

- `donor` — Sending parcel index, zero or one.
- `fraction` — Fraction of each donor subgroup's physical multiplicity.

**Raises**

- `OverflowError` — The transfer exceeds capacity, float64 range or
multiplicity resolution.
- `ValueError` — Parcel index or fraction is invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L171-L209)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport.regroup

*method*

```python
def regroup(parcel, *, threshold=40.0, target=None)
```

Check the allocation and move feasible boundaries on device.

**Parameters**

- `parcel` — Session-local parcel index.
- `threshold` (default: `40.0`) — Allocation gap in points, or zero to disable.
- `target` (default: `None`) — Optional explicit cloud allocation fraction.

**Returns**

- Allocation gaps and counts of requested and completed row moves.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L270-L318)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport.to_cpu

*method*

```python
def to_cpu()
```

Download live boundaries and weights for CPU continuation.

**Returns**

- Independent CPU transport session including the applied allocations.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L93-L102)

### particula.gpu.statistical_transport.WarpStatisticalParticleTransport.to_resident_particles

*method*

```python
def to_resident_particles(parcel)
```

Export one parcel into the unified fixed-capacity resident carrier.

**Parameters**

- `parcel` — Session-local parcel index.

**Returns**

- ``WarpStatisticalParticleData`` on ``self.device``.

[View source](https://github.com/uncscode/particula/blob/main/particula/gpu/statistical_transport.py#L320-L336)
