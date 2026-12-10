# particula.particles._statistical.integrals

*module*

Analytic integrals of a compact mixture of chemistry ranks and mass
triangles.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/integrals.py#L1-L1)

## particula.particles._statistical.integrals._get_curve_family_errors

*function*

```python
def _get_curve_family_errors(error, grid)
```

Average absolute CDF errors within each of the four curve families.

**Parameters**

- `error` — Signed percentage-point residuals along the final cutoff axis.
- `grid` — Dry diameter thresholds (m) and a matrix of fraction thresholds, one row per species.

**Returns**

- Mean absolute errors for number, dry mass, species by diameter and dry
- mass by species fraction, in percentage points.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/integrals.py#L312-L340)

## particula.particles._statistical.integrals._get_fitted_row_cdfs

*function*

```python
def _get_fitted_row_cdfs(packet, grid, *, species_weighted=False)
```

Integrate count, dry mass and chemistry over the fitted rows.

**Parameters**

- `packet` — Fitted box packet with row and subgroup arrays.
- `grid` — Dry diameter thresholds (m) and a matrix of fraction thresholds, one row per species.
- `species_weighted` (default: `False`) — Use species mass for fraction cutoffs. The default weights each fraction cutoff by total dry mass for fit calibration.

**Returns**

- Matrix (rows, cutoffs) concatenating counts, dry kg, species kg by
- diameter, then kg by species fraction. Multiply by source weights to
- obtain physical inventories.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/integrals.py#L139-L156)

## particula.particles._statistical.integrals._get_linear_threshold_moments

*function*

```python
def _get_linear_threshold_moments(coefficient, bound, mode, low, span)
```

Integrate a linear threshold over a unit-mean mass triangle.

**Parameters**

- `coefficient` — Broadcastable coefficient multiplying dimensionless relative mass X.
- `bound` — Right-hand bound, in the same units as the coefficient.
- `mode` — Triangle peak as a fraction of its support width, in [0, 1].
- `low` — Lower support bound in units of the mean member mass.
- `span` — Support width in units of mean member mass; zero denotes a point.

**Returns**

- Probability and first moment on the region coefficient × X ≤ bound,
- including point masses and either sign of the slope.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/integrals.py#L43-L73)

## particula.particles._statistical.integrals._get_resolved_row_cdfs

*function*

```python
def _get_resolved_row_cdfs(data, order, counts, grid, species_density)
```

Accumulate the resolved counterpart of the four fitted curve families.

**Parameters**

- `data` — Resolved member arrays: dry masses (members, species) in kg, water masses (kg), and signed elementary charges.
- `order` — Source member indices in fitted row and subgroup order.
- `counts` — Member counts for consecutive nonempty rows.
- `grid` — Dry diameter thresholds (m) and a matrix of fraction thresholds, one row per species.
- `species_density` — Dry material densities (kg/m³) in species-column order.

**Returns**

- Row-by-cutoff matrix of counts, dry and species masses by diameter, and
- dry mass (kg) by species fraction, in fitted-curve order.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/integrals.py#L245-L309)

## particula.particles._statistical.integrals._get_subgroup_cdfs

*function*

```python
def _get_subgroup_cdfs(packet, grid, *, species_weighted)
```

Integrate each occupied subgroup before applying its parcel weight.

**Parameters**

- `packet` — Source fit containing the subgroup and chemistry rank data.
- `grid` — Dry diameter (m) and per-species mass-fraction cutoffs.
- `species_weighted` — Weight fraction curves by species kg when true.

**Returns**

- Per-subgroup counts and kg in the column order of the row integrals.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/integrals.py#L159-L242)

## particula.particles._statistical.integrals._get_triangle_basis

*function*

```python
def _get_triangle_basis(packet)
```

Decode a positive mass triangle and its conditional chemistry ranks.

**Parameters**

- `packet` — Fitted box packet with row and subgroup arrays.

**Returns**

- Decoded packet, relative mode, lower bound, width, rank centers and
- slopes. Centers and slopes have axes (subgroup, rank, species).

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/integrals.py#L76-L136)

## particula.particles._statistical.integrals._get_truncated_triangle_moments

*function*

```python
def _get_truncated_triangle_moments(mass_cutoff, mode, low, span)
```

Integrate a unit-mean mass triangle through a cutoff.

**Parameters**

- `mass_cutoff` — Upper threshold in units of mean member mass.
- `mode` — Triangle peak as a fraction of its support width, in [0, 1].
- `low` — Lower support bound in units of the mean member mass.
- `span` — Support width in units of mean member mass; zero denotes a point.

**Returns**

- Cumulative probability and truncated first moment E[X 1(X ≤
- mass_cutoff)], both dimensionless, broadcast over subgroups and
- thresholds.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/integrals.py#L10-L40)
