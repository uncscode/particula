# particula.particles._statistical.condensation_shape

*module*

Piecewise-linear transport of the two flanks of a fitted mass triangle.

Each flank runs from its outside endpoint to the mode. Its normalized number
density in that coordinate is 2t on [0, 1]. The two linear shape functions
therefore carry 1/3 and 2/3 of the flank count. Advancing their physical mass
vectors advances size, water and composition without drawing physical members.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L1-L1)

## particula.particles._statistical.condensation_shape._DIAMETER_NODES

*attribute* · *module attribute*

```python
_DIAMETER_NODES = _diameter_abscissa + 1 / 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L17-L17)

## particula.particles._statistical.condensation_shape._DIAMETER_WEIGHTS

*attribute* · *module attribute*

```python
_DIAMETER_WEIGHTS = _diameter_weight / 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L18-L18)

## particula.particles._statistical.condensation_shape._MIN_POSITIVE_COUNT

*attribute* · *module attribute*

```python
_MIN_POSITIVE_COUNT = float(np.finfo(np.float64).tiny)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L19-L19)

## particula.particles._statistical.condensation_shape._build_flank_arrays

*function*

```python
def _build_flank_arrays(vertices, mode, number, rank_weights, max_ranks)
```

Expand rank vertices into oriented flank group, mass and count arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L328-L389)

## particula.particles._statistical.condensation_shape._coarsen_ranks

*function*

```python
def _coarsen_ranks(centers, slopes, max_ranks)
```

Coarsen nine fitted chemistry ranks into at most ``max_ranks`` groups.

**Parameters**

- `centers` — Per-rank dry species mass fractions of shape ``(G, 9, S)``.
- `slopes` — Per-rank conditional chemistry slopes of shape ``(G, 9, S)``.
- `max_ranks` — Target rank count in ``1..9``, or ``None`` for all ranks.

**Returns**

- Coarsened ``(centers, slopes, weights)`` preserving exact subgroup mean
- composition and conditional chemistry slope.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L284-L325)

## particula.particles._statistical.condensation_shape._draw_shape_members

*function*

```python
def _draw_shape_members(packet, row_weight, seed)
```

Draw stratified diagnostic members from each positive triangle flank.

**Parameters**

- `packet` — Advected shape with endpoint masses in kg.
- `row_weight` — Source multiplicity per row.
- `seed` — Independent diagnostic seed.

**Returns**

- Per-member material masses including water, multiplicities and charges.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L766-L812)

## particula.particles._statistical.condensation_shape._get_condensation_shape

*function*

```python
def _get_condensation_shape(packet, *, max_ranks=1)
```

Decode exact members or fitted subgroups into positive triangle flanks.

By default (``max_ranks=1``), each subgroup's nine chemistry ranks are
combined into its exact mean composition while preserving its conditional
chemistry slope along both mass-triangle flanks (at most 3 evaluation nodes
per subgroup). Pass ``max_ranks=9`` or ``max_ranks=None`` to retain all
distinct chemistry ranks.

**Parameters**

- `packet` — Immutable fitted packet or an already advected packet.
- `max_ranks` (default: `1`) — Maximum chemistry ranks per subgroup (default ``1``).

**Returns**

- Version-four shape. A previously advected packet is reused read-only.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L392-L456)

## particula.particles._statistical.condensation_shape._get_cut_moments

*function*

```python
def _get_cut_moments(outer, change, intercept, gradient)
```

Integrate the portion of each segment below a threshold.

**Parameters**

- `outer` — Signed difference from the threshold at the start.
- `change` — Difference between the endpoint values.
- `intercept` — Segment number density at the start.
- `gradient` — Slope of the segment number density.

**Returns**

- Probability and first coordinate moment where the difference is ≤ 0.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L652-L685)

## particula.particles._statistical.condensation_shape._get_draw_repeats

*function*

```python
def _get_draw_repeats(draws)
```

Check the combined array length only when a sample is requested.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L755-L763)

## particula.particles._statistical.condensation_shape._get_edge_geometry

*function*

```python
def _get_edge_geometry(packet)
```

Get affine geometry, collapsing any retired end.

**Parameters**

- `packet` — Evolved shape with two endpoint weights per interval.

**Returns**

- Starting material masses (kg), mass differences and interval counts.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L637-L649)

## particula.particles._statistical.condensation_shape._get_initial_cloud_allocation

*function*

```python
def _get_initial_cloud_allocation(packet, row_weights)
```

Calculate the cloud allocation preceding the first physical change.

**Parameters**

- `packet` — Triangle shape before the first physical update.
- `row_weights` — Source multiplicity for each fitted row.

**Returns**

- Cloud allocation fraction using the transport controller's wet
- diameter and represented-number definition.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L150-L172)

## particula.particles._statistical.condensation_shape._get_node_inventory

*function*

```python
def _get_node_inventory(packet)
```

Get subgroup inventories before applying row multiplicity.

**Parameters**

- `packet` — Evolved shape packet with material masses and counts.

**Returns**

- Kilograms by subgroup and material, including liquid water.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L175-L190)

## particula.particles._statistical.condensation_shape._get_number_density

*function*

```python
def _get_number_density(count)
```

Recover the linear number density on each segment.

**Parameters**

- `count` — Physical weights for the two endpoints of each interval.

**Returns**

- Intercept and gradient on the unit coordinate.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L22-L34)

## particula.particles._statistical.condensation_shape._get_probability_coordinates

*function*

```python
def _get_probability_coordinates(quantile, intercept, gradient)
```

Invert a linear number density on the unit interval.

**Parameters**

- `quantile` — Cumulative number probability.
- `intercept` — Density at the beginning of the interval.
- `gradient` — Slope of the normalized density.

**Returns**

- Coordinates corresponding to the supplied probabilities.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L37-L56)

## particula.particles._statistical.condensation_shape._get_shape_cdfs

*function*

```python
def _get_shape_cdfs(packet, diameter, fraction, weights)
```

Integrate continuously along deformed flanks at inclusive thresholds.

**Parameters**

- `packet` — Advected shape packet in local dry material order.
- `diameter` — Dry diameter thresholds (m).
- `fraction` — Dry mass fraction thresholds.
- `weights` — Physical multiplicity per subgroup in the requested parcel.

**Returns**

- Extensive number and species mass (kg) CDFs in native diagnostic order.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L716-L752)

## particula.particles._statistical.condensation_shape._get_shape_packet

*function*

```python
def _get_shape_packet(registry, density, row, charge, group, mass, count, draws, *, resolution=None, controller=False, exchange_origin=None)
```

Build transport geometry and its derived row and subgroup inventories.

**Parameters**

- `registry` — Ordered stable dry species IDs.
- `density` — Dry species densities in kg/m³.
- `row` — Live row for each subgroup.
- `charge` — Elementary charges per member of each subgroup.
- `group` — Subgroup owning each oriented triangle flank.
- `mass` — Per-member endpoint masses (flanks, 2, dry species + water), kg.
- `count` — Endpoint counts per unit source weight (flanks, 2).
- `draws` — Diagnostic sample budget for each flank.
- `resolution` (default: `None`) — Number of spatial subdivisions of each original flank.
- `controller` (default: `False`) — Whether the previous transport allocation is initialized.
- `exchange_origin` (default: `None`) — Optional network identity for each surviving or new subgroup. Flank refinement leaves these identities unchanged.

**Returns**

- Version-four packet with authoritative endpoint state and derived
- count, dry kg, water kg and dry diameter for each occupied group.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L193-L281)

## particula.particles._statistical.condensation_shape._get_shape_size_moments

*function*

```python
def _get_shape_size_moments(packet, diameter, weights)
```

Integrate each flank before combining physical counts or dry masses.

**Parameters**

- `packet` — Evolved statistical shape in dry material order.
- `diameter` — Inclusive dry size thresholds (m).
- `weights` — Physical multiplicity per subgroup.

**Returns**

- Dry outer mass and mass change (kg per member), physical counts,
- cumulative probabilities and first moments by flank and threshold.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L688-L713)

## particula.particles._statistical.condensation_shape._pack_draw_budgets

*function*

```python
def _pack_draw_budgets(totals: list[int]) -> np.ndarray
```

Store exact per-segment sums in one integer dtype supported by v4.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L459-L465)

## particula.particles._statistical.condensation_shape._refine_flanks

*function*

```python
def _refine_flanks(packet, intervals)
```

Subdivide live nondegenerate flanks into equal-number intervals.

**Parameters**

- `packet` — Existing shape with affine per-member masses on each segment.
- `intervals` — Minimum requested subdivisions per original flank.

**Returns**

- Statistically equivalent continuous initial shape, with additional
- physical solver nodes where refinement is needed. Rebinding the same
- resolution leaves the segment count unchanged.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L59-L131)

## particula.particles._statistical.condensation_shape._sum_by_group

*function*

```python
def _sum_by_group(group, values, length)
```

Sum trailing inventory axes into each group.

**Parameters**

- `group` — Group index for each leading-axis entry.
- `values` — Extensive quantities to add.
- `length` — Number of output groups, including empty groups.

**Returns**

- Group totals with all trailing axes preserved.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L134-L147)

## particula.particles._statistical.condensation_shape._sum_draw_budgets

*function*

```python
def _sum_draw_budgets(draws, destination, size)
```

Sum incoming flank budgets independently of physical multiplicity.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L468-L481)

## particula.particles._statistical.condensation_shape._validate_shape

*function*

```python
def _validate_shape(packet, species, *, verify_cache=True)
```

Validate a version-four packet and optionally recompute cached inventory.

**Parameters**

- `packet` — Statistical packet read from memory or an archive.
- `species` — Number of dry material columns.
- `verify_cache` (default: `True`) — Recompute derived count, total, water and target fields to verify consistency with endpoint arrays.

**Raises**

- `ValueError` — A material binding, segment, physical value or cache fails.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L815-L917)

## particula.particles._statistical.condensation_shape.compress_shape_packet

*function*

```python
def compress_shape_packet(packet, *, mode='flank')
```

Project an evolved or refined v4 shape to bounded quadrature nodes.

Conserves exact represented particle count, every dry species mass, liquid
water mass and signed charge per subgroup (or per ``(row, charge)`` class
in ``row`` mode). Each projected segment inherits the sum of the
diagnostic draw budgets of the flanks it replaces.

**Parameters**

- `packet` — Validated v3 or v4 statistical packet.
- `mode` (default: `'flank'`) — Target compression level: - ``"flank"``: at most two flanks (<=3 nodes) per subgroup;   subgroups with >2 flanks are projected to a single mass-ordered   two-endpoint segment preserving exact subgroup inventory. - ``"subgroup"``: one integral-mean point per subgroup (<=G nodes). - ``"row"``: one integral-mean point per ``(row, charge)`` class   (<=R nodes for uniform-charge rows).

**Returns**

- Bounded version-four packet with exact conserved inventories.

**Raises**

- `OverflowError` — A projected segment requires more diagnostic draws
than a version-four packet can store as an unsigned 64-bit integer.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L484-L634)
