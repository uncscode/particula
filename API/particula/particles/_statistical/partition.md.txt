# particula.particles._statistical.partition

*module*

Species-aware partitioning with hard per-member dry-mass windows.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/partition.py#L1-L1)

## particula.particles._statistical.partition.LEVELS

*attribute* · *module attribute*

```python
LEVELS = np.r_[0, 1e-10, 1e-08, 1e-06, 0.0001, 0.001, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99, 1.0]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/partition.py#L5-L26)

## particula.particles._statistical.partition._allocate_window_rows

*function*

```python
def _allocate_window_rows(weight, minimum, capacity, total)
```

Assign an integer row budget within per-window bounds.

**Parameters**

- `weight` — Priority per mass window.
- `minimum` — Minimum number of rows in each window.
- `capacity` — Maximum row count per window.
- `total` — Total row budget to distribute.

**Returns**

- Integer allocation per window, starting at each minimum and
- distributing by priority per allocated row.

**Raises**

- `ValueError` — The total lies outside the combined minimum and capacity.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/partition.py#L438-L465)

## particula.particles._statistical.partition._get_chemistry_split

*function*

```python
def _get_chemistry_split(segment, fraction_coordinates, weight, row, counts, row_starts)
```

Find a two-population split along each row’s most variable coordinate.

**Parameters**

- `segment` — Grouped sum callable accepting values and group start indices.
- `fraction_coordinates` — Square roots of the dry species fractions by member.
- `weight` — Positive dry mass weight (kg) per member.
- `row` — Owning statistical row index per member.
- `counts` — Member counts for consecutive nonempty rows.
- `row_starts` — Indices of the first members in consecutive rows.

**Returns**

- Boolean upper-population assignment per member and weighted variance
- reduction per row. A negative score marks an ineligible split.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/partition.py#L194-L277)

## particula.particles._statistical.partition._get_chemistry_subgroups

*function*

```python
def _get_chemistry_subgroups(segment, species_masses, species_density, order, counts, split, *, charge=None, max_subgroups_per_row=4)
```

Allocate diameter-ordered and charge-pure subgroups per statistical row.

**Parameters**

- `segment` — Grouped sum callable accepting values and group start indices.
- `species_masses` — Dry mass (kg) by member and species, with positive member totals.
- `species_density` — Dry material densities (kg/m³) in species-column order.
- `order` — Source member indices in fitted row and subgroup order.
- `counts` — Member counts for consecutive nonempty rows.
- `split` — Whether to consider dividing a row into two chemistry populations.
- `charge` (default: `None`) — Optional signed elementary charges by source member. When a row contains multiple distinct charge states, subgroups are partitioned by exact charge state so net charge and charge-class counts are preserved without exhausting core rows.
- `max_subgroups_per_row` (default: `4`) — Upper bound on subgroups per row (at least 4).

**Returns**

- Reordered source indices, member counts per occupied subgroup and
- owning row indices.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/partition.py#L280-L435)

## particula.particles._statistical.partition._get_class_allocations

*function*

```python
def _get_class_allocations(species_masses, water_mass, member_charge, species_density, blend, row_budget, *, include_charge=True)
```

Allocate rows among charge, size and composition classes.

**Parameters**

- `species_masses` — Dry mass (kg) by member and species, with positive member totals.
- `water_mass` — Liquid water mass (kg) per member.
- `member_charge` — Signed charge per member in elementary-charge units.
- `species_density` — Dry material densities (kg/m³) in species-column order.
- `blend` — Dimensionless cloud allocation blend from zero to one.
- `row_budget` — Available statistical rows in this box.
- `include_charge` (default: `True`) — Include exact member charge in row class labels. When False, distinct charge states share a size/composition row and are separated into charge-pure subgroups.

**Returns**

- Class index per member, normalized member priorities and row count per
- class.

**Raises**

- `ValueError` — The row budget is below the class count or above the member
count.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/partition.py#L93-L191)

## particula.particles._statistical.partition._get_fraction_priority

*function*

```python
def _get_fraction_priority(mass, mass_fractions, levels)
```

Weight members by how rarely other dry mass shares their threshold
states.

**Parameters**

- `mass` — Total dry mass (kg) per member.
- `mass_fractions` — Dimensionless dry fractions by member and species.
- `levels` — Ordered dimensionless thresholds from zero to one.

**Returns**

- Normalized priority per member. If all threshold states coincide, the
- priorities reduce to dry mass shares.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/partition.py#L29-L52)

## particula.particles._statistical.partition._get_row_indices

*function*

```python
def _get_row_indices(counts)
```

Map contiguous row counts to their expanded member indices.

**Parameters**

- `counts` — Member counts for consecutive nonempty rows.

**Returns**

- Integer row index for each member.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/partition.py#L79-L90)

## particula.particles._statistical.partition._get_sort_coordinates

*function*

```python
def _get_sort_coordinates(mass_by_species, densities)
```

Get reproducible coordinates for dry-mass and volume ordering.

**Parameters**

- `mass_by_species` — Dry mass (kg) by member and species, with positive member totals.
- `densities` — Dry material densities (kg/m³) in species-column order.

**Returns**

- Member total dry mass (kg) and dry volume (m³). The volume sort key
- rounds away 12 significand bits to stabilize ties; the source masses
- retain full precision.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/partition.py#L55-L76)

## particula.particles._statistical.partition._partition_members

*function*

```python
def _partition_members(data, species_density, blend, ratio, ranks, budget, *, include_charge=True)
```

Partition a resolved box into species-aware rows bounded in dry mass.

**Parameters**

- `data` — Resolved member arrays: dry masses (members, species) in kg, water masses (kg), and signed elementary charges.
- `species_density` — Dry material densities (kg/m³) in species-column order.
- `blend` — Dimensionless cloud allocation blend from zero to one.
- `ratio` — Maximum allowed ratio of largest to smallest dry member mass within a row.
- `ranks` — Per-species empirical mass ranks, shaped (members, species).
- `budget` — Number of available statistical rows.
- `include_charge` (default: `True`) — Include exact member charge in row class labels.

**Returns**

- Concatenated source member indices, member count per fitted row and the
- class label of each source member.

**Raises**

- `ValueError` — The requested rows cannot accommodate the classes or hard
mass windows.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/partition.py#L468-L589)
