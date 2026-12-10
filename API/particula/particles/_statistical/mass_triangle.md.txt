# particula.particles._statistical.mass_triangle

*module*

Stratified per-member dry mass and conditional composition. All
material quantities are kg.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/mass_triangle.py#L1-L1)

## particula.particles._statistical.mass_triangle.QUANTILE_PROBABILITIES

*attribute* · *module attribute*

```python
QUANTILE_PROBABILITIES = np.linspace(0, 1, 65)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/mass_triangle.py#L397-L397)

## particula.particles._statistical.mass_triangle.TRIANGLE_MODES

*attribute* · *module attribute*

```python
TRIANGLE_MODES = np.linspace(1, 0, 1001)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/mass_triangle.py#L7-L7)

## particula.particles._statistical.mass_triangle.TRIANGLE_SKEWNESS

*attribute* · *module attribute*

```python
TRIANGLE_SKEWNESS = np.sqrt(2) * 1 - 2 * TRIANGLE_MODES * 1 + TRIANGLE_MODES * 2 - TRIANGLE_MODES / 5 * 1 - TRIANGLE_MODES + TRIANGLE_MODES ** 2 ** 1.5
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/mass_triangle.py#L8-L14)

## particula.particles._statistical.mass_triangle._draw_mass_triangles

*function*

```python
def _draw_mass_triangles(packet, seed)
```

Draw stratified mass triangles and restore each subgroup inventory.

**Parameters**

- `packet` — Decoded subgroup packet with means, nine chemistry ranks, composition slopes and dry diameter targets.
- `seed` — Nonnegative seed for this diagnostic draw, independent of physics counters.

**Returns**

- Dry species masses (members, species) in kg, water mass (kg) and signed
- elementary charges per member.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/mass_triangle.py#L96-L299)

## particula.particles._statistical.mass_triangle._get_closed_species_columns

*function*

```python
def _get_closed_species_columns(independent_columns, dependent_species, row_sum)
```

Restore the dependent species coordinate by closure.

**Parameters**

- `independent_columns` — Independent species coordinates in original column order.
- `dependent_species` — Index of the omitted species in each row.
- `row_sum` — Required row sum, one for fractions or zero for slopes.

**Returns**

- Dense row-by-species coordinates with the requested row sum.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/mass_triangle.py#L70-L93)

## particula.particles._statistical.mass_triangle._get_dry_mass_fractions

*function*

```python
def _get_dry_mass_fractions(species_masses)
```

Normalize each member by its own dry mass.

**Parameters**

- `species_masses` — Dry mass (kg) by member and species, with positive member totals.

**Returns**

- Dimensionless (members, species) array whose rows sum to one.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/mass_triangle.py#L42-L52)

## particula.particles._statistical.mass_triangle._get_group_totals

*function*

```python
def _get_group_totals(values, starts)
```

Sum contiguous groups along the member axis.

**Parameters**

- `values` — Member-first array ordered by group.
- `starts` — Indices of the first members in consecutive nonempty groups.

**Returns**

- Group totals with the input units and trailing axes preserved.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/mass_triangle.py#L29-L39)

## particula.particles._statistical.mass_triangle._get_independent_columns

*function*

```python
def _get_independent_columns(species_columns, dependent_species)
```

Omit one dependent species coordinate from each row.

**Parameters**

- `species_columns` — Dense row-by-species fractions or slopes.
- `dependent_species` — Index of the omitted species in each row.

**Returns**

- Independent coordinates with shape (rows, species minus one).

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/mass_triangle.py#L55-L67)

## particula.particles._statistical.mass_triangle._get_subgroup_indices

*function*

```python
def _get_subgroup_indices(count)
```

Expand consecutive subgroup counts into a member-to-subgroup index.

**Parameters**

- `count` — Member counts for consecutive nonempty subgroups.

**Returns**

- Integer subgroup index for every member, in input group order.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/mass_triangle.py#L17-L26)

## particula.particles._statistical.mass_triangle._regroup_for_rank_calibration

*function*

```python
def _regroup_for_rank_calibration(species_masses, water_mass, member_charge, packet)
```

Average nearby compositions within each subgroup for rank calibration.

**Parameters**

- `species_masses` — Dry mass (kg) by member and species, with positive member totals.
- `water_mass` — Liquid water mass (kg) per member.
- `member_charge` — Signed charge per member in elementary-charge units.
- `packet` — Fitted box packet with row and subgroup arrays.

**Returns**

- Dry species masses (kg), water (kg) and charge with the original member
- count. Merged states are repeated according to their counts.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/mass_triangle.py#L302-L394)
