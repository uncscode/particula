# particula.particles._statistical.optimize

*module*

Move and refit compact rows using integrated CDF residuals.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/optimize.py#L1-L1)

## particula.particles._statistical.optimize._DirectFitObjective

*class*

```python
class _DirectFitObjective
```

Score direct group moves against the original resolved distribution.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/optimize.py#L59-L344)

### particula.particles._statistical.optimize._DirectFitObjective.classes

*attribute* · *instance attribute*

```python
classes = classes
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/optimize.py#L143-L143)

### particula.particles._statistical.optimize._DirectFitObjective.curve_normalization

*attribute* · *instance attribute*

```python
curve_normalization = np.r_[np.full(len(diameter_cutoffs), len(mass)), np.full(len(diameter_cutoffs), mass.sum()), np.repeat(data[0].sum(0), len(diameter_cutoffs)), np.full(cuts.size, mass.sum())]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/optimize.py#L111-L116)

### particula.particles._statistical.optimize._DirectFitObjective.data

*attribute* · *instance attribute*

```python
data = data
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/optimize.py#L78-L78)

### particula.particles._statistical.optimize._DirectFitObjective.grid

*attribute* · *instance attribute*

```python
grid = (diameter_cutoffs, cuts)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/optimize.py#L110-L110)

### particula.particles._statistical.optimize._DirectFitObjective.label

*attribute* · *instance attribute*

```python
label = np.unique(np.column_stack(label_columns), axis=0, return_inverse=True)[1]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/optimize.py#L136-L140)

### particula.particles._statistical.optimize._DirectFitObjective.mass

*attribute* · *instance attribute*

```python
mass = mass
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/optimize.py#L141-L141)

### particula.particles._statistical.optimize._DirectFitObjective.ranks

*attribute* · *instance attribute*

```python
ranks = ranks
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/optimize.py#L142-L142)

### particula.particles._statistical.optimize._DirectFitObjective.ratio

*attribute* · *instance attribute*

```python
ratio = ratio
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/optimize.py#L144-L144)

### particula.particles._statistical.optimize._DirectFitObjective.species_density

*attribute* · *instance attribute*

```python
species_density = packet['rho']
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/optimize.py#L82-L82)

### particula.particles._statistical.optimize._DirectFitObjective.__init__

*method*

```python
def __init__(data, packet, ranks, classes, ratio, *, include_charge=True)
```

Build comparison grids and normalization from one resolved box.

**Parameters**

- `data` — Resolved member arrays: dry masses (members, species) in kg, water masses (kg), and signed elementary charges.
- `packet` — Fitted box packet with row and subgroup arrays.
- `ranks` — Per-species empirical mass ranks, shaped (members, species).
- `classes` — Partition label per source member, retained as a hard merge boundary.
- `ratio` — Maximum allowed ratio of largest to smallest dry member mass within a row.
- `include_charge` (default: `True`) — Include exact member charge in row merge labels.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/optimize.py#L62-L144)

### particula.particles._statistical.optimize._DirectFitObjective._get_curve_residuals

*method*

```python
def _get_curve_residuals(packet, groups)
```

Compare the analytic packet and resolved population on the same
cutoffs.

**Parameters**

- `packet` — Fitted box packet with row and subgroup arrays.
- `groups` — Ordered sequence of arrays of source member indices, one per fitted row.

**Returns**

- Four family losses (pp), signed row-by-cutoff residuals (pp), and
- the resolved and fitted extensive matrices (counts or kg).

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/optimize.py#L146-L171)

### particula.particles._statistical.optimize._DirectFitObjective._get_selection_score

*method*

```python
def _get_selection_score(metrics)
```

Combine the four CDF losses with double weight on chemistry
fractions.

**Parameters**

- `metrics` — Four family mean absolute errors in percentage points.

**Returns**

- Scalar weighted mean loss in percentage points.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/optimize.py#L191-L201)

### particula.particles._statistical.optimize._DirectFitObjective._get_threshold_weights

*method*

```python
def _get_threshold_weights()
```

Allocate comparison weight across diameter and species thresholds.

**Returns**

- One weight per concatenated cutoff. Fraction-spectrum thresholds
- receive twice the weight of each other curve family.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/optimize.py#L173-L189)

### particula.particles._statistical.optimize._DirectFitObjective._propose_group_moves

*method*

```python
def _propose_group_moves(groups, curve_errors, resolved_curves, budget, rank_offset=0)
```

Pair a low-cost adjacent merge with a split that targets signed
error.

**Parameters**

- `groups` — Ordered sequence of arrays of source member indices, one per fitted row.
- `curve_errors` — Signed fitted-minus-resolved error (pp) by row and cutoff.
- `resolved_curves` — Resolved cumulative counts and kg by row and cutoff.
- `budget` — Maximum number of paired moves in this proposal.
- `rank_offset` (default: `0`) — Number of eligible donors and recipients to rotate past after stalls.

**Returns**

- Updated groups and number of disjoint split/merge moves. The total
- row count stays fixed.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/optimize.py#L203-L344)

## particula.particles._statistical.optimize._apply_moves

*function*

```python
def _apply_moves(groups, merges, splits)
```

Apply disjoint donor merges and recipient splits in row order.

**Parameters**

- `groups` — Ordered sequence of arrays of source member indices, one per fitted row.
- `merges` — Map from the first donor row to the combined members of two rows.
- `splits` — Map from a recipient row to its two replacement member groups.

**Returns**

- New ordered list of source member groups.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/optimize.py#L347-L368)

## particula.particles._statistical.optimize._get_dry_coordinates

*function*

```python
def _get_dry_coordinates(data, species_density)
```

Compute the dry coordinates used to score candidate partitions.

**Parameters**

- `data` — Resolved member arrays: dry masses (members, species) in kg, water masses (kg), and signed elementary charges.
- `species_density` — Dry material densities (kg/m³) in species-column order.

**Returns**

- Member dry masses (kg), dimensionless species fractions and
- volume-equivalent dry diameters (m).

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/optimize.py#L13-L31)

## particula.particles._statistical.optimize._get_weighted_quantiles

*function*

```python
def _get_weighted_quantiles(values, weight, levels)
```

Select empirical quantiles by cumulative weight in stable sorted order.

**Parameters**

- `values` — One-dimensional member values.
- `weight` — Nonnegative weights with positive finite sum.
- `levels` — Cumulative probabilities in [0, 1].

**Returns**

- Observed values at the requested probabilities, in the input units.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/optimize.py#L34-L56)
