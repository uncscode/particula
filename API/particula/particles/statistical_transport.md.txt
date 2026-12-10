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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L27-L41)

### particula.particles.statistical_transport.RegroupResult.gap

*attribute* · *instance attribute*

```python
gap: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L38-L38)

### particula.particles.statistical_transport.RegroupResult.moved

*attribute* · *instance attribute*

```python
moved: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L41-L41)

### particula.particles.statistical_transport.RegroupResult.remaining_gap

*attribute* · *instance attribute*

```python
remaining_gap: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L39-L39)

### particula.particles.statistical_transport.RegroupResult.requested

*attribute* · *instance attribute*

```python
requested: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L40-L40)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L156-L683)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L352-L363)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L340-L350)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L618-L632)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L528-L543)

### particula.particles.statistical_transport.StatisticalParticleTransport._initialize_catalog

*method*

```python
def _initialize_catalog()
```

Index the owned source subgroups and initialize parcel ledgers.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L259-L338)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L545-L616)

### particula.particles.statistical_transport.StatisticalParticleTransport.from_populations

*method* · *classmethod*

```python
def from_populations(first, second=None, *, boxes=None, diameter_ratio=1.1, subgroups_per_row=8)
```

Start a transport session from one or two independent CPU fits.

**Parameters**

- `first` — Native statistical population supplying parcel zero.
- `second` (default: `None`) — Optional second population for parcel exchange.
- `boxes` (default: `None`) — Source box indices in parcel order. Defaults to zero.
- `diameter_ratio` (default: `1.1`) — Maximum joint representative dry diameter ratio for a newly mapped or merged row.
- `subgroups_per_row` (default: `8`) — Compact subgroup limit in a newly formed row.

**Returns**

- Independent session owning a copy of each source calibration.

**Raises**

- `ValueError` — Invalid source, material binding or layout control.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L166-L257)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L447-L526)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L365-L384)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L406-L445)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L386-L404)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L634-L683)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L66-L95)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L98-L135)

## particula.particles.statistical_transport._get_shape_inventory

*function*

```python
def _get_shape_inventory(packet)
```

Decode extensive fields once, without drawing physical members.

**Parameters**

- `packet` — An M01 packet with exact singletons or fitted subgroups.

**Returns**

- Dry species kg and liquid kg per subgroup at unit source weight.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L138-L153)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport.py#L44-L63)
