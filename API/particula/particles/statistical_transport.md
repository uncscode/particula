# particula.particles.statistical_transport

*module*

Direct, deterministic transport of two fitted statistical populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L1-L1)

## particula.particles.statistical_transport.RegroupResult

*class* · *dataclass*

```python
class RegroupResult
```

Outcome of an allocation check in one box.

**Attributes**

- `gap` (`float`) — Allocation gap before the check, in points.
- `remaining_gap` (`float`) — Gap after updating the applied allocation, in points.
- `requested` (`int`) — Row moves requested by the controller.
- `moved` (`int`) — Feasible row moves performed.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L23-L37)

### particula.particles.statistical_transport.RegroupResult.gap

*attribute* · *instance attribute*

```python
gap: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L34-L34)

### particula.particles.statistical_transport.RegroupResult.moved

*attribute* · *instance attribute*

```python
moved: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L37-L37)

### particula.particles.statistical_transport.RegroupResult.remaining_gap

*attribute* · *instance attribute*

```python
remaining_gap: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L35-L35)

### particula.particles.statistical_transport.RegroupResult.requested

*attribute* · *instance attribute*

```python
requested: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L36-L36)

### particula.particles.statistical_transport.RegroupResult.__init__

*method*

```python
def __init__(gap: float, remaining_gap: float, requested: int, moved: int) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L0-L0)

## particula.particles.statistical_transport.StatisticalParticleTransport

*class*

```python
class StatisticalParticleTransport
```

Direct CPU transport over one or two owned statistical populations.

Construct through from_populations. Stable catalog indices identify source
subgroups. Only their parcel multiplicities and statistical row boundaries
change. A core or buffer slot holds a bounded mixture of these subgroups.
Input populations remain independently usable. Session species order is
ascending stable material ID. Volume is the original air volume in m³.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L259-L1005)

### particula.particles.statistical_transport.StatisticalParticleTransport._check_exchange

*method*

```python
def _check_exchange(donor)
```

Validate the donor and require two distinct physical parcels.

**Parameters**

- `donor` — Session-local index of the sending parcel.

**Raises**

- `ValueError` — The donor or the pair configuration is invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L528-L539)

### particula.particles.statistical_transport.StatisticalParticleTransport._check_parcel

*method*

```python
def _check_parcel(parcel)
```

Validate a session-local parcel index before staging a transaction.

**Parameters**

- `parcel` — Zero or one, in construction order.

**Raises**

- `ValueError` — The index does not identify either parcel.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L516-L526)

### particula.particles.statistical_transport.StatisticalParticleTransport._endpoints_underflow

*method*

```python
def _endpoints_underflow(*ledgers)
```

Check both proposed parcels with at most one full rank decode.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L498-L514)

### particula.particles.statistical_transport.StatisticalParticleTransport._exact_endpoint_minima

*method*

```python
def _exact_endpoint_minima()
```

Resolve coincident ranks and point flanks only near underflow.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L489-L496)

### particula.particles.statistical_transport.StatisticalParticleTransport._get_cloud_target

*method*

```python
def _get_cloud_target(parcel)
```

Get the cloud allocation from wet subgroup counts.

**Parameters**

- `parcel` — Validated session-local parcel index.

**Returns**

- Cloud allocation in [0, 1] from the wet representative diameter.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L940-L954)

### particula.particles.statistical_transport.StatisticalParticleTransport._get_priority

*method*

```python
def _get_priority(weights, applied)
```

Calculate allocation priority at candidate subgroup weights.

**Parameters**

- `weights` — Physical source weight per catalog subgroup.
- `applied` — Allocation fraction in [0, 1].

**Returns**

- One normalized priority per catalog subgroup.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L820-L835)

### particula.particles.statistical_transport.StatisticalParticleTransport._get_transport_origins

*method*

```python
def _get_transport_origins()
```

Return finite-parent IDs in concatenated source subgroup order.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L582-L605)

### particula.particles.statistical_transport.StatisticalParticleTransport._initialize_catalog

*method*

```python
def _initialize_catalog()
```

Index the owned source subgroups and initialize parcel ledgers.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L398-L487)

### particula.particles.statistical_transport.StatisticalParticleTransport._receiver_in_range

*method*

```python
def _receiver_in_range(arriving, volume)
```

Check both the inventory reduction and detached count ordering.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L837-L856)

### particula.particles.statistical_transport.StatisticalParticleTransport.exchange

*method*

```python
def exchange(donor, fraction)
```

Transfer an extensive fraction of each donor subgroup atomically.

**Parameters**

- `donor` — Sending parcel index; the other parcel receives the transfer.
- `fraction` — Fraction of physical multiplicity in [0, 1].

**Raises**

- `ValueError` — Invalid parcel or fraction.
- `OverflowError` — The receiving capacity or float64 range is exhausted.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L858-L938)

### particula.particles.statistical_transport.StatisticalParticleTransport.from_populations

*method* · *classmethod*

```python
def from_populations(first, second=None, *, boxes=None, diameter_ratio=1.1, subgroups_per_row=None)
```

Start transport from one or two boxes of fitted CPU particles.

Pass the same population twice with distinct box indices to retain
shared finite-population origins. Separate populations have independent
origins even when their local identifiers coincide. If transport
splits a parent between those independent inputs, the resulting
identifiers are local to the pair.

**Parameters**

- `first` — Native statistical population supplying parcel zero.
- `second` (default: `None`) — Optional second population for parcel exchange.
- `boxes` (default: `None`) — Source box indices in parcel order. Defaults to zero.
- `diameter_ratio` (default: `1.1`) — Maximum joint representative dry diameter ratio for a newly mapped or merged row.
- `subgroups_per_row` (default: `None`) — Compact subgroup limit in a newly formed row. Defaults to ``max(8, max_source_subgroups_per_row)`` so multi-charge rows are admitted without truncation.

**Returns**

- Independent session owning a copy of each source calibration.

**Raises**

- `ValueError` — Invalid source, material binding or layout control,
or a fitted endpoint count would underflow on detachment.
- `OverflowError` — The shared network has exhausted subgroup IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L269-L396)

### particula.particles.statistical_transport.StatisticalParticleTransport.get_distributions

*method*

```python
def get_distributions(parcel, diameter, fraction)
```

Integrate original conditional shapes at the current multiplicities.

**Parameters**

- `parcel` — Session-local parcel index.
- `diameter` — Ordered nonnegative dry diameter thresholds (m).
- `fraction` — Ordered dry species mass-fraction thresholds in [0, 1].

**Returns**

- Cumulative number and dry kg by diameter, and kg of each dry
- species by diameter and by its own mass fraction. Keys number and
- dry_mass have one value per diameter. Keys species_by_size and
- species_by_fraction have one row per material in session order.
- All cutoffs are inclusive. Values are extensive.

**Raises**

- `ValueError` — The parcel index or cutoff grids are invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L759-L818)

### particula.particles.statistical_transport.StatisticalParticleTransport.get_inventory

*method*

```python
def get_inventory(parcel)
```

Get the physical inventory of every core and buffered subgroup once.

**Parameters**

- `parcel` — Session-local parcel index.

**Returns**

- Represented number, dry species masses (kg), water (kg), net charge
- in elementary charges and number density (m⁻³).

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L541-L560)

### particula.particles.statistical_transport.StatisticalParticleTransport.get_row_inventories

*method*

```python
def get_row_inventories(parcel)
```

Read extensive counts, masses and charges for the current live rows.

**Parameters**

- `parcel` — Session-local parcel index.

**Returns**

- Arrays in get_row_members order. Number and charge (elementary
- charges) have one entry per row, water is in kg, and species_mass
- has shape (rows, dry species) in session material order. Role codes
- follow StatisticalParticleBox. Directly rebuilt overflow rows have
- incoming role 3.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L718-L757)

### particula.particles.statistical_transport.StatisticalParticleTransport.get_row_members

*method*

```python
def get_row_members(parcel)
```

Inspect stable source subgroup IDs in each live statistical row.

**Parameters**

- `parcel` — Session-local parcel index.

**Returns**

- Detached arrays of catalog indices in core then overflow row order.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L562-L580)

### particula.particles.statistical_transport.StatisticalParticleTransport.regroup

*method*

```python
def regroup(parcel, *, threshold=40.0, target=None)
```

Check the allocation gap and move feasible boundaries directly.

**Parameters**

- `parcel` — Session-local parcel index.
- `threshold` (default: `40.0`) — Trigger in points, 40 times the absolute allocation fraction change. Zero disables this check.
- `target` (default: `None`) — Optional explicit allocation in [0, 1]. By default use the cubic smoothstep of the wet cloud number fraction / 0.08.

**Returns**

- Allocation gaps in points and requested and actual move counts.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L956-L1005)

### particula.particles.statistical_transport.StatisticalParticleTransport.to_statistical_particles

*method*

```python
def to_statistical_particles(parcel)
```

Detach one live parcel for native condensation and future transport.

**Parameters**

- `parcel` — Session-local index in construction order.

**Returns**

- Independently owned single-box StatisticalParticleData with the
- physical multiplicities and current allocation. Fragments of
- one parent share a subgroup in its first live row, retaining
- their separate flanks. Empty rows are omitted. Material columns
- use the common stable registry order.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L607-L716)

## particula.particles.statistical_transport._get_allocation_update

*function*

```python
def _get_allocation_update(applied, target, threshold, core)
```

Move one quarter of the remaining allocation gap at each trigger.

**Parameters**

- `applied` — Current allocation fraction.
- `target` — Requested allocation fraction.
- `threshold` — Finite nonnegative trigger in allocation points.
- `core` — Statistical core row budget.

**Returns**

- Updated allocation and the requested number of direct moves.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L62-L91)

## particula.particles.statistical_transport._get_count_terms

*function*

```python
def _get_count_terms(packet)
```

Bound the terms rounded when detaching each compact subgroup.

Count each subgroup once for the ledger reduction. Split groups also
scale endpoints separately before summing them back into a subgroup.
Fitted ranks can each produce two flanks with two endpoints apiece.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L146-L165)

## particula.particles.statistical_transport._get_endpoint_minima

*function*

```python
def _get_endpoint_minima(packet, *, exact=False)
```

Bound the smallest positive detached count per unit subgroup weight.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L168-L187)

## particula.particles.statistical_transport._get_material_map

*function*

```python
def _get_material_map(populations, boxes)
```

Align dry material IDs, names and densities between two sources.

**Parameters**

- `populations` — Two native CPU statistical populations.
- `boxes` — Their selected fitted box states.

**Returns**

- Ordered material names and one local-to-common column map per source.

**Raises**

- `ValueError` — A shared ID or name has conflicting physical metadata.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L94-L131)

## particula.particles.statistical_transport._get_shape_inventory

*function*

```python
def _get_shape_inventory(packet)
```

Decode extensive fields once, without drawing physical members.

**Parameters**

- `packet` — Validated v3 or v4 statistical packet.

**Returns**

- Dry species kg and liquid kg per subgroup at unit source weight.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L134-L143)

## particula.particles.statistical_transport._get_shared_origin_starts

*function*

```python
def _get_shared_origin_starts(population, boxes)
```

Reserve fresh subgroup IDs as in a full closed exchange.

Disjoint sessions can select different boxes of the same frozen network.
Count all unlabelled groups in physical box order without decoding or
modifying the unselected packets.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L212-L232)

## particula.particles.statistical_transport._get_unit_interval

*function*

```python
def _get_unit_interval(value, name)
```

Validate a scalar fraction for exchange or allocation.

**Parameters**

- `value` — Candidate unitless real scalar.
- `name` — Quantity named in a validation error.

**Returns**

- Finite float in the closed unit interval.

**Raises**

- `ValueError` — The input lies outside its scalar domain.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L40-L59)

## particula.particles.statistical_transport._inspect_source_subgroups

*function*

```python
def _inspect_source_subgroups(sources)
```

Return max subgroups per row and whether any row holds mixed charges.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L190-L209)

## particula.particles.statistical_transport._reunite_origins

*function*

```python
def _reunite_origins(row, charge, origins, edge_group, role)
```

Keep all flanks of a finite parent in one detached subgroup.

Transport sorts and weights source fragments separately. In a mapped
receiver they can occupy different rows, but native coagulation applies
its finite-member correction once per subgroup. Keep first-encounter
order and compact only rows emptied by reunion.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L235-L256)
