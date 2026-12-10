# particula.particles._statistical.subgroups

*module*

Fit conditional dry mass, composition and diameter to occupied subgroups.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/subgroups.py#L1-L1)

## particula.particles._statistical.subgroups._fit_subgroup_triangles

*function*

```python
def _fit_subgroup_triangles(species_masses, water, charge, species_density, registry, order, row_counts, subgroup_counts, subgroup_rows)
```

Fit dry-mass triangles and conditional chemistry to ordered subgroups.

**Parameters**

- `species_masses` — Dry mass (kg) by member and species, with positive member totals.
- `water` — Liquid water mass (kg) per member.
- `charge` — Signed charge per member in elementary-charge units.
- `species_density` — Dry material densities (kg/m³) in species-column order.
- `registry` — Stable integer material IDs in dry-species order.
- `order` — Source member indices in fitted row and subgroup order.
- `row_counts` — Source member count per statistical row.
- `subgroup_counts` — Source member count per occupied subgroup.
- `subgroup_rows` — Owning row index for each occupied subgroup.

**Returns**

- Subgroup packet with mass and water inventories (kg), dry diameter
- targets (m), relative triangle modes, slopes and nine chemistry ranks
- per row.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/subgroups.py#L15-L121)
