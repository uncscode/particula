# particula.particles._statistical.fit

*module*

Fit species-aware mass windows and calibrate independent diagnostic draws.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/fit.py#L1-L1)

## particula.particles._statistical.fit.FINE_LEVELS

*attribute* · *module attribute*

```python
FINE_LEVELS = np.r_[0, np.geomspace(1e-10, 1, 121)]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/fit.py#L20-L20)

## particula.particles._statistical.fit.WINDOWS

*attribute* · *module attribute*

```python
WINDOWS = (1.05 ** 3, 1.1 ** 3, 1.2 ** 3)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/fit.py#L19-L19)

## particula.particles._statistical.fit._adjust_member_groups

*function*

```python
def _adjust_member_groups(data, density, registry, groups, split, packet, ranks, labels, ratio, attempts, *, include_charge=True, max_subgroups_per_row=4)
```

Refit accepted split/merge proposals while guarding the diameter CDFs.

**Parameters**

- `data` — Resolved member arrays: dry masses (members, species) in kg, water masses (kg), and signed elementary charges.
- `density` — Dry material densities (kg/m³) in species-column order.
- `registry` — Stable integer material IDs in dry-species order.
- `groups` — Ordered sequence of arrays of source member indices, one per fitted row.
- `split` — Whether to consider dividing a row into two chemistry populations.
- `packet` — Fitted box packet with row and subgroup arrays.
- `ranks` — Per-species empirical mass ranks, shaped (members, species).
- `labels` — Source member class labels that merges must preserve.
- `ratio` — Maximum allowed ratio of largest to smallest dry member mass within a row.
- `attempts` — Maximum number of direct split/merge attempts per feasible candidate.
- `include_charge` (default: `True`) — Whether rows are charge-pure boundaries.
- `max_subgroups_per_row` (default: `4`) — Upper bound on subgroups per row.

**Returns**

- The accepted packet after the attempt budget, or the input packet when
- no proposal improves the score.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/fit.py#L104-L218)

## particula.particles._statistical.fit._fit_member_groups

*function*

```python
def _fit_member_groups(data, density, registry, groups, split, rank_delta=None, *, max_subgroups_per_row=4)
```

Fit subgroup mass triangles and calibrate composition within each row.

**Parameters**

- `data` — Resolved member arrays: dry masses (members, species) in kg, water masses (kg), and signed elementary charges.
- `density` — Dry material densities (kg/m³) in species-column order.
- `registry` — Stable integer material IDs in dry-species order.
- `groups` — Ordered sequence of arrays of source member indices, one per fitted row.
- `split` — Whether to consider dividing a row into two chemistry populations.
- `rank_delta` (default: `None`) — Optional previously calibrated fraction-quantile corrections (65, species).
- `max_subgroups_per_row` (default: `4`) — Upper bound on subgroups per row (at least 4).

**Returns**

- Calibrated row packet with subgroup membership, composition ranks,
- mixing entropies and dry-diameter targets.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/fit.py#L43-L101)

## particula.particles._statistical.fit._fit_statistical_box

*function*

```python
def _fit_statistical_box(data, density, registry, budget, windows, attempts, *, max_subgroups_per_row=None)
```

Select the mass window and diameter correction for one resolved box.

**Parameters**

- `data` — Resolved member arrays: dry masses (members, species) in kg, water masses (kg), and signed elementary charges.
- `density` — Dry material densities (kg/m³) in species-column order.
- `registry` — Stable integer material IDs in dry-species order.
- `budget` — Number of available statistical rows.
- `windows` — Candidate hard upper ratios of largest to smallest grouping mass.
- `attempts` — Maximum number of direct split/merge attempts per feasible candidate.
- `max_subgroups_per_row` (default: `None`) — Optional explicit upper bound on subgroups per row (in ``4..256``). Defaults to 4 for neutral/bipolar fits that separate charge by row, or expands automatically to keep multi-charge ladders within the row budget.

**Returns**

- Fitted packet, selected maximum mass ratio and diameter correction
- gain. Independent redraws score candidate windows, with narrower
- windows winning ties.

**Raises**

- `ValueError` — No candidate mass window fits the available rows.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/fit.py#L252-L414)

## particula.particles._statistical.fit._get_calibration_loss

*function*

```python
def _get_calibration_loss(packet, truth, gain, seeds, select_window)
```

Score seeded reconstructions against resolved fraction spectra.

**Parameters**

- `packet` — Fitted box packet with row and subgroup arrays.
- `truth` — Resolved dry-mass-weighted fraction CDFs (%) on the fine grid.
- `gain` — Diameter correction strength from zero to one.
- `seeds` — Independent integer seeds for the diagnostic draws.
- `select_window` — True to use the window score, False to score the diameter gain.

**Returns**

- Mean loss over seeds in percentage points. Window selection uses mean
- absolute error; diameter calibration sums RMS and peak absolute errors.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/fit.py#L221-L249)

## particula.particles._statistical.fit._get_dry_mass_fraction_cdfs

*function*

```python
def _get_dry_mass_fraction_cdfs(mass, levels)
```

Compute dry-mass-weighted CDFs of each dry species fraction.

**Parameters**

- `mass` — Dry mass (kg) by member and species, with positive member totals.
- `levels` — Ordered dimensionless thresholds from zero to one.

**Returns**

- Array (species, thresholds) of percentages of total dry mass carried by
- members at or below each fraction threshold.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/fit.py#L23-L40)
