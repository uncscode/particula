# particula.particles._statistical.redraw

*module*

Seeded, inventory-balanced diagnostic materialization.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/redraw.py#L1-L1)

## particula.particles._statistical.redraw._draw_statistical_members

*function*

```python
def _draw_statistical_members(packet, seed, gain=1.0)
```

Blend diameter-corrected draws and select rows by mixing entropy.

**Parameters**

- `packet` — Fitted box packet with row and subgroup arrays.
- `seed` — Nonnegative seed for this diagnostic draw, independent of physics counters.
- `gain` (default: `1.0`) — Interpolation weight in [0, 1] from the rank-corrected masses to the diameter-balanced masses.

**Returns**

- Dry species masses (members, species) in kg, water (kg) and signed
- elementary charges per member.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/redraw.py#L94-L142)

## particula.particles._statistical.redraw._get_member_rows

*function*

```python
def _get_member_rows(packet)
```

Locate statistical row boundaries in the expanded member ordering.

**Parameters**

- `packet` — Fitted box packet with row and subgroup arrays.

**Returns**

- Member-to-row indices and the index of the first member of each row.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/redraw.py#L8-L19)

## particula.particles._statistical.redraw._get_row_mixing_entropy

*function*

```python
def _get_row_mixing_entropy(species_masses, start)
```

Average member mixing entropies within rows, weighted by dry mass.

**Parameters**

- `species_masses` — Dry mass (kg) by member and species, with positive member totals.
- `start` — First expanded member index of each row.

**Returns**

- Dimensionless entropy per row using natural logarithms of dry species
- fractions.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/redraw.py#L22-L41)

## particula.particles._statistical.redraw._select_draws_by_entropy

*function*

```python
def _select_draws_by_entropy(packet, seed, draws)
```

Select a candidate draw per row using its fitted mixing entropy.

**Parameters**

- `packet` — Fitted box packet with row and subgroup arrays.
- `seed` — Nonnegative seed for this diagnostic draw, independent of physics counters.
- `draws` — Candidate (dry masses, water, charge) tuples sharing member order.

**Returns**

- Member dry masses (kg), water (kg) and signed charges assembled from
- the selected rows. Bracketed entropies are sampled by interpolation.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/redraw.py#L44-L91)
