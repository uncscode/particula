# particula.particles.statistical_particle_data

*module*

Native dry statistical particles, with separate liquid water and charge.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L1-L1)

## particula.particles.statistical_particle_data._SCHEMA

*attribute* · *module attribute*

```python
_SCHEMA = {'version': ('u1', ()), 'registry': ('i', ('S')), 'rho': ('f8', ('S')), 'count': ('i', ('G')), 'row': ('i', ('G')), 'charge': ('i', ('G')), 'total': ('f8', ('R')), 'dom': ('i', ('R')), 'free': ('f4', ('R', 'F')), 'cv': ('f4', ('G')), 'mode': ('f4', ('G')), 'slopes': ('f4', ('G', 'F')), 'target': ('f8', ('G')), 'water': ('f8', ('R')), 'shares': ('u2', ('R', 3, 'S1')), 'slope_dom': ('i', ('G')), 'parcel_d': ('f8', ()), 'cov_factor': ('f4', ('F', 'F')), 'row_sd': ('f4', ('R', 'F')), 'rank_scale': ('f4', ('R', 'F')), 'rank_codes': ('i1', ('R', 9, 'F')), 'rank_delta': ('f4', (65, 'S')), 'row_entropy': ('f4', ('R'))}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L18-L42)

## particula.particles.statistical_particle_data.StatisticalParticleBox

*class* · *dataclass*

```python
class StatisticalParticleBox
```

One fitted box and its continuation state.

The packet owns extensive dry mass (kg) and water (kg) per unit source
weight, subgroup counts, elementary charges per member, and conditional
mass/composition parameters. Each row's source weight converts its stored
inventories to physical extensive inventories. Role 0 is core, 1 is a
buffered daughter, 2 a source and 3 an incoming transfer.

**Attributes**

- `packet` (`dict[str, np.ndarray]`) — Row and subgroup arrays for the fitted mass and composition.
- `weight` (`np.ndarray`) — Physical multiplicity of each source member in a row.
- `role` (`np.ndarray`) — Core or buffer role of each live row.
- `row_ids` (`np.ndarray`) — Distinct nonnegative identifiers within the box.
- `window` (`float`) — Maximum dry-mass ratio allowed during initial grouping.
- `diameter_gain` (`float`) — Fraction of the diameter correction used in redraws.
- `allocation` (`np.ndarray`) — Two floating-point values retained for regrouping.
- `clock` (`float`) — Nonnegative simulation clock retained for restart.
- `rng` (`np.ndarray`) — Unsigned root seed and consumed physics draw count.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L123-L264)

### particula.particles.statistical_particle_data.StatisticalParticleBox.allocation

*attribute* · *instance attribute*

```python
allocation: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L151-L151)

### particula.particles.statistical_particle_data.StatisticalParticleBox.clock

*attribute* · *instance attribute*

```python
clock: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L152-L152)

### particula.particles.statistical_particle_data.StatisticalParticleBox.diameter_gain

*attribute* · *instance attribute*

```python
diameter_gain: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L150-L150)

### particula.particles.statistical_particle_data.StatisticalParticleBox.packet

*attribute* · *instance attribute*

```python
packet: dict[str, np.ndarray]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L145-L145)

### particula.particles.statistical_particle_data.StatisticalParticleBox.rng

*attribute* · *instance attribute*

```python
rng: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L153-L153)

### particula.particles.statistical_particle_data.StatisticalParticleBox.role

*attribute* · *instance attribute*

```python
role: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L147-L147)

### particula.particles.statistical_particle_data.StatisticalParticleBox.row_ids

*attribute* · *instance attribute*

```python
row_ids: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L148-L148)

### particula.particles.statistical_particle_data.StatisticalParticleBox.row_inventory

*attribute* · *class attribute* · *instance attribute*

```python
row_inventory = get_row_inventory
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L264-L264)

### particula.particles.statistical_particle_data.StatisticalParticleBox.weight

*attribute* · *instance attribute*

```python
weight: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L146-L146)

### particula.particles.statistical_particle_data.StatisticalParticleBox.window

*attribute* · *instance attribute*

```python
window: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L149-L149)

### particula.particles.statistical_particle_data.StatisticalParticleBox.__init__

*method*

```python
def __init__(packet: dict[str, np.ndarray], weight: np.ndarray, role: np.ndarray, row_ids: np.ndarray, window: float, diameter_gain: float, allocation: np.ndarray, clock: float, rng: np.ndarray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L0-L0)

### particula.particles.statistical_particle_data.StatisticalParticleBox._validate_live_state

*method*

```python
def _validate_live_state(row_count, capacity, buffer)
```

Validate row ownership, capacity and checkpoint continuation fields.

**Parameters**

- `row_count` — Number of occupied rows, including buffered rows.
- `capacity` — Maximum number of core rows per box.
- `buffer` — Maximum number of buffered rows per box.

**Raises**

- `ValueError` — Row identifiers, weights, roles, counters, allocation
or calibration fields violate their storage constraints.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L211-L254)

### particula.particles.statistical_particle_data.StatisticalParticleBox.from_packet

*method* · *classmethod*

```python
def from_packet(packet, *, weight=None, window=1.0, diameter_gain=1.0)
```

Copy the fitted arrays and initialize a box at the start of its run.

**Parameters**

- `packet` — Fitted box packet with row and subgroup arrays.
- `weight` (default: `None`) — Physical multiplicity per source member for each row. Defaults to one.
- `window` (default: `1.0`) — Upper bound on the ratio of member masses within one grouping window.
- `diameter_gain` (default: `1.0`) — Fraction of the diameter correction applied to a diagnostic draw, in [0, 1].

**Returns**

- Owned box with core row IDs in input order and zeroed allocation,
- clock and RNG state.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L155-L189)

### particula.particles.statistical_particle_data.StatisticalParticleBox.get_row_inventory

*method*

```python
def get_row_inventory()
```

Recover represented dry species mass for each occupied row.

**Returns**

- Array (live rows, dry species) in kg, including row multiplicities.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L256-L262)

### particula.particles.statistical_particle_data.StatisticalParticleBox.validate

*method*

```python
def validate(species, capacity, buffer)
```

Verify the packet schema, occupied subgroups and continuation state.

**Parameters**

- `species` — Number of ordered dry species.
- `capacity` — Maximum number of core rows per box.
- `buffer` — Maximum number of buffered rows per box.

**Raises**

- `ValueError` — A field, mass share, exact mass, row role or
continuation value is inconsistent with the layout.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L191-L209)

## particula.particles.statistical_particle_data.StatisticalParticleData

*class* · *dataclass*

```python
class StatisticalParticleData
```

Batched statistical storage with dry material names and box volumes (m³).

Core and buffer capacities count statistical rows per box. Empty boxes
contain zero live rows. The population read pads unused capacity with zero.

**Attributes**

- `boxes` (`tuple[StatisticalParticleBox, ...]`) — Fitted populations and continuation state in physical box order.
- `species` (`tuple[str, ...]`) — Dry material names in the common registry order.
- `volume` (`np.ndarray`) — Represented air volume (m³) per box.
- `capacity` (`int`) — Maximum core rows per box.
- `buffer_capacity` (`int`) — Additional rows reserved for incoming material, particle sources and coagulation daughters.
- `box_ids` (`tuple[int, ...] | None`) — Stable physical box identifiers used by the RNG streams.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L359-L809)

### particula.particles.statistical_particle_data.StatisticalParticleData.box_ids

*attribute* · *class attribute* · *instance attribute*

```python
box_ids: tuple[int, ...] | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L381-L381)

### particula.particles.statistical_particle_data.StatisticalParticleData.boxes

*attribute* · *instance attribute*

```python
boxes: tuple[StatisticalParticleBox, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L376-L376)

### particula.particles.statistical_particle_data.StatisticalParticleData.buffer_capacity

*attribute* · *class attribute* · *instance attribute*

```python
buffer_capacity: int = 384
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L380-L380)

### particula.particles.statistical_particle_data.StatisticalParticleData.capacity

*attribute* · *class attribute* · *instance attribute*

```python
capacity: int = 512
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L379-L379)

### particula.particles.statistical_particle_data.StatisticalParticleData.distribution_type

*attribute* · *class attribute*

```python
distribution_type: str = 'statistical_particle'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L382-L382)

### particula.particles.statistical_particle_data.StatisticalParticleData.distributions

*attribute* · *class attribute* · *instance attribute*

```python
distributions = get_distributions
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L808-L808)

### particula.particles.statistical_particle_data.StatisticalParticleData.mass_weighted_diameter

*attribute* · *class attribute* · *instance attribute*

```python
mass_weighted_diameter = get_mass_weighted_diameter
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L809-L809)

### particula.particles.statistical_particle_data.StatisticalParticleData.species

*attribute* · *instance attribute*

```python
species: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L377-L377)

### particula.particles.statistical_particle_data.StatisticalParticleData.volume

*attribute* · *instance attribute*

```python
volume: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L378-L378)

### particula.particles.statistical_particle_data.StatisticalParticleData.charge_inventory

*property*

```python
charge_inventory
```

Net elementary charges per box, including buffered particles.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L522-L533)

### particula.particles.statistical_particle_data.StatisticalParticleData.density

*property*

```python
density
```

Dry material densities (kg/m³), returned detached.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L486-L488)

### particula.particles.statistical_particle_data.StatisticalParticleData.n_boxes

*property*

```python
n_boxes
```

Number of independent physical boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L471-L473)

### particula.particles.statistical_particle_data.StatisticalParticleData.n_particles

*property*

```python
n_particles
```

Allocated row capacity per box, including the buffer.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L481-L483)

### particula.particles.statistical_particle_data.StatisticalParticleData.n_species

*property*

```python
n_species
```

Number of dry particle materials.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L476-L478)

### particula.particles.statistical_particle_data.StatisticalParticleData.number_density

*property*

```python
number_density
```

Total represented particle count per cubic metre of air, by box.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L500-L502)

### particula.particles.statistical_particle_data.StatisticalParticleData.population

*property*

```python
population
```

Detached extensive physical counts by box and statistical row.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L491-L497)

### particula.particles.statistical_particle_data.StatisticalParticleData.species_mass_density

*property*

```python
species_mass_density
```

Dry mass (kg/m³ of air), indexed by box and dry species.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L510-L512)

### particula.particles.statistical_particle_data.StatisticalParticleData.species_mass_inventory

*property*

```python
species_mass_inventory
```

Represented mass (kg), indexed by box and dry species.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L505-L507)

### particula.particles.statistical_particle_data.StatisticalParticleData.water_mass_inventory

*property*

```python
water_mass_inventory
```

Extensive liquid water in kg per box, including buffered material.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L515-L519)

### particula.particles.statistical_particle_data.StatisticalParticleData.__init__

*method*

```python
def __init__(boxes: tuple[StatisticalParticleBox, ...], species: tuple[str, ...], volume: np.ndarray, capacity: int = 512, buffer_capacity: int = 384, box_ids: tuple[int, ...] | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L0-L0)

### particula.particles.statistical_particle_data.StatisticalParticleData.__post_init__

*method*

```python
def __post_init__()
```

Assign positional box IDs when omitted and validate the population.

**Raises**

- `ValueError` — The supplied population fails representation
validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L384-L393)

### particula.particles.statistical_particle_data.StatisticalParticleData._validate_population

*method*

```python
def _validate_population(boxes_validated)
```

Check shared metadata and consistency across statistical boxes.

**Parameters**

- `boxes_validated` — True only when the restore loop has already checked each detached box, including physical multiplicities.

**Raises**

- `ValueError` — Invalid metadata, box state or material ordering.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L405-L468)

### particula.particles.statistical_particle_data.StatisticalParticleData.copy

*method*

```python
def copy()
```

Copy each physical box independently, even with a shared source box.

**Returns**

- Independent statistical population with the same box and row IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L535-L545)

### particula.particles.statistical_particle_data.StatisticalParticleData.from_resolved

*method* · *classmethod*

```python
def from_resolved(particles: ParticleData, *, species, water_index=None, registry=None, capacity=512, buffer_capacity=384, windows=None, attempts=20, max_subgroups_per_row=None)
```

Fit tagged resolved slots in each box independently.

Species names and optional integer registry IDs are in dry material
order. An optional water column is stored separately (kg, liquid water
density 1000 kg/m³). A box fitting in the row budget retains its exact
masses and arbitrary positive multiplicities. Larger boxes currently
require equal active source weights.

**Parameters**

- `particles` (`ParticleData`) — Resolved CPU data; masses are kg per member.
- `species` — Ordered names of the dry particle materials.
- `water_index` (default: `None`) — Optional index of the liquid-water lane.
- `registry` (default: `None`) — Optional stable integer material IDs in dry-species order.
- `capacity` (default: `512`) — Maximum number of live core statistical rows per box.
- `buffer_capacity` (default: `384`) — Reserved extra rows for subsequent processes.
- `windows` (default: `None`) — Candidate maximum/minimum dry-mass ratios per group. Defaults to the cubes of 1.05, 1.10 and 1.20.
- `attempts` (default: `20`) — Direct split/merge attempts per feasible candidate.
- `max_subgroups_per_row` (default: `None`) — Optional fit limit from 4 to 256. Leave unset for automatic capacity across integer charge classes.

**Returns**

- An independent population with a per-box selected mass window and
- diameter gain. Window selection uses four held-out calibration
- draws. Ties favor the narrower window.

**Raises**

- `ValueError` — For malformed inputs, unequal active weights in
a compressed fit, or an infeasible row budget.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L547-L682)

### particula.particles.statistical_particle_data.StatisticalParticleData.get_distributions

*method*

```python
def get_distributions(box, diameter, fraction)
```

Integrate the fitted population at dry diameter and mass-fraction
cutoffs.

**Parameters**

- `box` — Positional index of the physical box.
- `diameter` — Nondecreasing dry diameter cutoffs (m), including any zero cutoff.
- `fraction` — Nondecreasing dry species mass fractions in [0, 1].

**Returns**

- Cumulative extensive arrays. The number and dry_mass vectors give
- counts and kg by diameter. The species_by_size and
- species_by_fraction matrices give kg of each species by diameter
- and by its own fraction, respectively. An absent species
- contributes zero kg.

**Raises**

- `ValueError` — Cutoffs are nonfinite, unordered, outside their domains
or not one-dimensional.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L749-L791)

### particula.particles.statistical_particle_data.StatisticalParticleData.get_mass_weighted_diameter

*method*

```python
def get_mass_weighted_diameter()
```

Average stored subgroup dry diameters by represented dry mass.

**Returns**

- One diameter (m) per box, or NaN for an empty box.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L793-L805)

### particula.particles.statistical_particle_data.StatisticalParticleData.materialize

*method*

```python
def materialize(box, *, seed)
```

Reconstruct a detached resolved population for a single diagnostic
draw.

**Parameters**

- `box` — Positional index of the physical box.
- `seed` — Nonnegative seed for this diagnostic draw, independent of physics counters.

**Returns**

- One resolved CPU box with dry species in registry order, water in
- the final column. Exact and fitted rows use their source weights
- as multiplicities. Evolved rows divide each flank's physical
- count equally among its diagnostic draws. They stratify draws
- along the flank and balance their mean coordinate to preserve
- the represented number and each material inventory.

**Raises**

- `ValueError` — The diagnostic seed is negative or is not an integer.
- `OverflowError` — The combined draw budget of an evolved box exceeds
the NumPy index range.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L708-L747)

### particula.particles.statistical_particle_data.StatisticalParticleData.next_physics_seed

*method*

```python
def next_physics_seed(box)
```

Advance one box-local RNG counter and return its next physics seed.

**Parameters**

- `box` — Positional index of the physical box.

**Returns**

- Unsigned 64-bit seed as a Python integer, derived from root seed,
- stable box ID and counter before increment.

**Raises**

- `OverflowError` — The unsigned 64-bit draw counter is exhausted.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L684-L706)

### particula.particles.statistical_particle_data.StatisticalParticleData.validate_representation

*method*

```python
def validate_representation()
```

Check the common material registry, represented volumes and per-box
state.

**Raises**

- `ValueError` — Box IDs, materials, capacities, volumes or any packet
field violate the statistical storage contract.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L395-L403)

## particula.particles.statistical_particle_data._check_shares

*function*

```python
def _check_shares(packet, subgroups)
```

Validate encoded dry and water shares against subgroup occupancy.

**Parameters**

- `packet` — Fitted box packet with row and subgroup arrays.
- `subgroups` — Number of occupied subgroups per row.

**Raises**

- `ValueError` — An empty subgroup or absent species receives mass, or an
occupied subgroup contains no dry mass.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L943-L978)

## particula.particles.statistical_particle_data._check_singletons

*function*

```python
def _check_singletons(packet, row_count, species, by_row)
```

Verify exact singleton masses against the fitted row inventories.

**Parameters**

- `packet` — Fitted box packet with row and subgroup arrays.
- `row_count` — Occupied row count.
- `species` — Number of ordered dry species.
- `by_row` — Occupied subgroup count per statistical row.

**Raises**

- `ValueError` — Exact masses have invalid shape, dtype or inventory, or a
row represents multiple members.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L864-L888)

## particula.particles.statistical_particle_data._check_v3_field_schemas

*function*

```python
def _check_v3_field_schemas(packet, row_count, subgroup_count, species)
```

Validate array shapes, dtypes and finiteness for all v3 schema keys.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L267-L290)

## particula.particles.statistical_particle_data._get_active_members

*function*

```python
def _get_active_members(masses, multiplicities, charge, dry_columns, water_index)
```

Extract active resolved members in contiguous dry-species order.

**Parameters**

- `masses` — Resolved slot masses (kg), including the optional water column.
- `multiplicities` — Physical count represented by each source slot.
- `charge` — Signed charge per member in elementary-charge units.
- `dry_columns` — Boolean material-column mask selecting dry species.
- `water_index` — Source water column index, or None for a dry population.

**Returns**

- Dry masses (members, species) in kg, water masses (kg), signed
- elementary charges and positive multiplicities.

**Raises**

- `ValueError` — A slot has invalid charge, mass or weight, an inactive slot
retains material or charge, or an active slot lacks dry mass.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L812-L861)

## particula.particles.statistical_particle_data._get_field_shape

*function*

```python
def _get_field_shape(dimensions, axes)
```

Resolve a field’s schema axes to its concrete array shape.

**Parameters**

- `dimensions` — Mapping from schema dimension names to lengths.
- `axes` — Schema axes containing dimension names or fixed integer sizes.

**Returns**

- Tuple of axis lengths; scalar fields have an empty tuple.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L60-L70)

## particula.particles.statistical_particle_data._get_material_columns

*function*

```python
def _get_material_columns(particles, species, water_index, registry)
```

Bind the dry material columns, stable registry and optional liquid
water.

**Parameters**

- `particles` — Native CPU particle population.
- `species` — Names of the dry materials in source column order.
- `water_index` — Optional source water column; its density must be 1000 kg/m³.
- `registry` — Optional distinct nonnegative dry material IDs representable as int32.

**Returns**

- Boolean dry-column mask, tuple of dry species names and ordered integer
- registry.

**Raises**

- `ValueError` — The water index or density, dry species count or registry
IDs are invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L891-L940)

## particula.particles.statistical_particle_data._get_packet_dimensions

*function*

```python
def _get_packet_dimensions(rows, groups, species)
```

Resolve the named dimensions of a statistical particle packet.

**Parameters**

- `rows` — Number of occupied statistical rows.
- `groups` — Number of occupied subgroups.
- `species` — Number of ordered dry species.

**Returns**

- Dimension sizes for rows, subgroups, dry species, independent fractions
- and the dry-plus-water axis.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L45-L57)

## particula.particles.statistical_particle_data._get_singleton_packet

*function*

```python
def _get_singleton_packet(mass, water, charge, density, registry)
```

Encode one zero-width statistical row for every resolved member.

**Parameters**

- `mass` — Dry mass (kg) by member and species, with positive member totals.
- `water` — Liquid water mass (kg) per member.
- `charge` — Signed charge per member in elementary-charge units.
- `density` — Dry material densities (kg/m³) in species-column order.
- `registry` — Stable integer material IDs in dry-species order.

**Returns**

- Packet with detached exact masses (kg), one subgroup per member and no
- within-row spread. Empty inputs produce zero rows.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L73-L120)

## particula.particles.statistical_particle_data._reject_statistical_dynamics

*function*

```python
def _reject_statistical_dynamics(particles, process)
```

Reject statistical storage before a process reads ordinary particle
arrays.

**Parameters**

- `particles` — Native CPU particle population.
- `process` — Process name for the diagnostic message.

**Raises**

- `NotImplementedError` — The supplied process has no statistical particle
implementation.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L981-L996)

## particula.particles.statistical_particle_data._validate_v3_packet

*function*

```python
def _validate_v3_packet(packet, species)
```

Validate a version-three fitted or singleton statistical packet.

**Parameters**

- `packet` — Fitted box packet dictionary.
- `species` — Number of ordered dry species.

**Returns**

- Number of occupied rows in the validated packet.

**Raises**

- `ValueError` — A field, mass share, exact mass or subgroup count is
inconsistent with the version-three layout.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data.py#L293-L356)
