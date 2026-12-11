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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L429-L475)

## particula.particles._statistical.condensation_shape._get_condensation_shape

*function*

```python
def _get_condensation_shape(packet)
```

Decode exact members or fitted ranks into positive triangle flanks.

**Parameters**

- `packet` — Immutable fitted packet or an already advected packet.

**Returns**

- Version-four shape. A previously advected packet is reused read-only.
- Identical chemistry ranks coincide and use a single weighted shape.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L259-L327)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L345-L378)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L330-L342)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L139-L157)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L160-L170)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L21-L33)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L36-L55)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L381-L426)

## particula.particles._statistical.condensation_shape._get_shape_packet

*function*

```python
def _get_shape_packet(registry, density, row, charge, group, mass, count, draws, *, resolution=None, controller=False)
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

**Returns**

- Version-four packet with authoritative endpoint state and derived
- count, dry kg, water kg and dry diameter for each occupied group.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L173-L256)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L58-L120)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L123-L136)

## particula.particles._statistical.condensation_shape._validate_shape

*function*

```python
def _validate_shape(packet, species)
```

Validate a version-four packet and recompute its cached inventory.

**Parameters**

- `packet` — Statistical packet read from memory or an archive.
- `species` — Number of dry material columns.

**Raises**

- `ValueError` — A material binding, segment, physical value or cache fails.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_statistical/condensation_shape.py#L478-L564)
