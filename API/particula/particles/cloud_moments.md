# particula.particles.cloud_moments

*module*

Observe cloud and rain in a native CPU particle sample.

For each category, sum represented counts and count times liquid mass,
then divide both sums by the box's dry air mass. Multiply these specific
quantities by dry air mass divided by volume to recover number and liquid
mass per cubic metre. Dry cores contribute to neither classification nor
liquid mass. This diagnostic does not infer activation or evolve particles.

Reductions use float64. If a positive product or normalized inventory falls
below the normal range, that field and box are recomputed from the binary
inputs as exact fractions, rounding only after division by dry air mass.
This preserves representable subnormals and lets tiny contributions combine.
If independent reductions put rain water below the cutoff times rain
number, both rain fields in that box use the same exact reduction.
Overflow, invalid arithmetic and positive inventories that would round to
zero raise ValueError. No lower cutoff is applied to the population.

**Examples**

```pycon
>>> import numpy as np
>>> from particula.particles.particle_data import ParticleData
>>> from particula.particles.cloud_moments import project_cloud_moments
>>> drops = ParticleData(
...     masses=np.array([[[5e-13], [1e-12]]]),
...     population=np.array([[3.0, 2.0]]),
...     charge=np.zeros((1, 2)),
...     density=np.array([1000.0]),
...     volume=np.array([1.5]),
...     distribution_type="discrete",
... )
>>> observed = project_cloud_moments(
...     drops, water_index=0, materials=(("water", 1000.0),),
...     dry_air_mass=np.array([2.0]), liquid_mass_cutoff=1e-12,
... )
>>> observed.values["number", "cloud"]
array([1.5])
>>> observed.values["number", "rain"]
array([1.])
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L1-L1)

## particula.particles.cloud_moments._Field

*attribute* · *module attribute*

```python
_Field = tuple[str, str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L52-L52)

## particula.particles.cloud_moments._FloatArray

*attribute* · *module attribute*

```python
_FloatArray = NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L51-L51)

## particula.particles.cloud_moments._Materials

*attribute* · *module attribute*

```python
_Materials = tuple[tuple[str, float], ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L53-L53)

## particula.particles.cloud_moments.CloudMoments

*class* · *dataclass*

```python
class CloudMoments
```

Detached particle projection with one float64 value per box.

**Attributes**

- `values` (`Mapping[_Field, _FloatArray]`) — Liquid mass and represented number per kg dry air for cloud and rain. All four keys are present even for empty boxes. Missing keys denote unavailable quantities.
- `units` (`Mapping[_Field, str]`) — Units by field key, relative to dry air.
- `origin` (`str`) — Provenance shared by all four observed fields.
- `distribution_type` (`str`) — Native count representation.
- `volume` (`_FloatArray`) — Represented air volume (m³).
- `dry_air_mass` (`_FloatArray`) — Represented dry air mass (kg).
- `materials` (`_Materials`) — Ordered (name, density in kg/m³) pairs, including water.
- `water_index` (`int`) — Zero-based liquid lane.
- `liquid_mass_cutoff` (`float`) — Single-drop liquid mass threshold (kg).
- `equality_category` (`str`) — Category at the threshold.
- `eligibility` (`str`) — Whether all active pure drops or a caller mask was used.
- `dry_mass` (`Mapping[str, _FloatArray]`) — Selected dry cores by name (kg/kg dry air).
- `excluded_number` (`_FloatArray`) — Unselected number (#/kg dry air).
- `excluded_water` (`_FloatArray`) — Unselected liquid (kg/kg dry air).
- `excluded_dry_mass` (`Mapping[str, _FloatArray]`) — Unselected dry material by name (kg/kg dry air).

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L56-L102)

### particula.particles.cloud_moments.CloudMoments.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L81-L81)

### particula.particles.cloud_moments.CloudMoments.dry_air_mass

*attribute* · *instance attribute*

```python
dry_air_mass: _FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L83-L83)

### particula.particles.cloud_moments.CloudMoments.dry_mass

*attribute* · *instance attribute*

```python
dry_mass: Mapping[str, _FloatArray]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L88-L88)

### particula.particles.cloud_moments.CloudMoments.eligibility

*attribute* · *instance attribute*

```python
eligibility: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L87-L87)

### particula.particles.cloud_moments.CloudMoments.equality_category

*attribute* · *class attribute*

```python
equality_category: str = 'rain'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L94-L94)

### particula.particles.cloud_moments.CloudMoments.excluded_dry_mass

*attribute* · *instance attribute*

```python
excluded_dry_mass: Mapping[str, _FloatArray]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L91-L91)

### particula.particles.cloud_moments.CloudMoments.excluded_number

*attribute* · *instance attribute*

```python
excluded_number: _FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L89-L89)

### particula.particles.cloud_moments.CloudMoments.excluded_water

*attribute* · *instance attribute*

```python
excluded_water: _FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L90-L90)

### particula.particles.cloud_moments.CloudMoments.liquid_mass_cutoff

*attribute* · *instance attribute*

```python
liquid_mass_cutoff: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L86-L86)

### particula.particles.cloud_moments.CloudMoments.materials

*attribute* · *instance attribute*

```python
materials: _Materials
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L84-L84)

### particula.particles.cloud_moments.CloudMoments.origin

*attribute* · *class attribute*

```python
origin: str = 'projected_from_particles'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L93-L93)

### particula.particles.cloud_moments.CloudMoments.units

*attribute* · *class attribute*

```python
units: Mapping[_Field, str] = MappingProxyType({('mass', 'cloud'): 'kg/kg', ('mass', 'rain'): 'kg/kg', ('number', 'cloud'): '#/kg', ('number', 'rain'): '#/kg'})
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L95-L102)

### particula.particles.cloud_moments.CloudMoments.values

*attribute* · *instance attribute*

```python
values: Mapping[_Field, _FloatArray]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L80-L80)

### particula.particles.cloud_moments.CloudMoments.volume

*attribute* · *instance attribute*

```python
volume: _FloatArray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L82-L82)

### particula.particles.cloud_moments.CloudMoments.water_index

*attribute* · *instance attribute*

```python
water_index: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L85-L85)

### particula.particles.cloud_moments.CloudMoments.__init__

*method*

```python
def __init__(values: Mapping[_Field, _FloatArray], distribution_type: str, volume: _FloatArray, dry_air_mass: _FloatArray, materials: _Materials, water_index: int, liquid_mass_cutoff: float, eligibility: str, dry_mass: Mapping[str, _FloatArray], excluded_number: _FloatArray, excluded_water: _FloatArray, excluded_dry_mass: Mapping[str, _FloatArray]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L0-L0)

## particula.particles.cloud_moments._rain_inventories

*function*

```python
def _rain_inventories(count: _FloatArray, rain: NDArray[np.bool_], dry_air_mass: _FloatArray, water: _FloatArray, cutoff: float) -> tuple[_FloatArray, _FloatArray]
```

Recover both rain moments if masked sums violate the mass bound.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L219-L236)

## particula.particles.cloud_moments._recompute_inventory

*function*

```python
def _recompute_inventory(result: _FloatArray, retry: NDArray[np.bool_], count: _FloatArray, mask: NDArray[np.bool_], dry_air_mass: _FloatArray, mass: _FloatArray | None = None) -> None
```

Replace flagged box totals with one rounding after normalization.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L198-L216)

## particula.particles.cloud_moments._select_drops

*function*

```python
def _select_drops(particles: ParticleData, water_index: int, eligible: NDArray[np.bool_] | None) -> NDArray[np.bool_]
```

Validate occupancy independently of the caller's activation choice.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L142-L173)

## particula.particles.cloud_moments._specific_inventory

*function*

```python
def _specific_inventory(count: _FloatArray, mask: NDArray[np.bool_], dry_air_mass: _FloatArray, mass: _FloatArray | None = None) -> _FloatArray
```

Recover underflowed products before rounding a per-box inventory.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L176-L195)

## particula.particles.cloud_moments._validate_materials

*function*

```python
def _validate_materials(particles: ParticleData, materials: _Materials, water_index: int) -> None
```

Check the caller's lane assignment against the native density vector.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L105-L139)

## particula.particles.cloud_moments.project_cloud_moments

*function*

```python
def project_cloud_moments(particles: ParticleData, *, water_index: int, materials: _Materials, dry_air_mass: _FloatArray, liquid_mass_cutoff: float, eligible: NDArray[np.bool_] | None = None) -> CloudMoments
```

Reduce a count distribution without modifying inputs or sampling.

Supply complete NumPy arrays. Masked values cannot establish a closed
inventory. The returned arrays are writable copies with fixed field keys.
If the reduced rain moments suggest a mean below the cutoff, recompute
both from the selected inputs, rounding each only after division by dry
mass. The two final roundings can still differ at the category boundary.

**Parameters**

- `particles` (`ParticleData`) — Discrete bins or particle-resolved slots with raw counts of shape (boxes, slots) and masses in kg per particle.
- `water_index` (`int`) — Zero-based index of the lane named "water".
- `materials` (`_Materials`) — Tuple of unique (name, density in kg/m³) pairs in native order. The caller identifies materials of equal density.
- `dry_air_mass` (`_FloatArray`) — Positive finite float64 array of shape (boxes,) in kg for the same samples as the native volumes.
- `liquid_mass_cutoff` (`float`) — Positive finite float64 threshold in kg per drop. Liquid below this value is cloud. Equality goes to rain.
- `eligible` (`NDArray[np.bool_] | None`) (default: `None`) — Boolean array matching population. True selects activated drops with positive liquid. Empty slots and bins are ignored. Required for any occupied dry material, including wet cores. Defaults to all occupied drops for pure water.

**Returns**

- (`CloudMoments`) — Detached per-box moments and inventories per kg dry air.

**Raises**

- `TypeError` — The input is not native CPU ParticleData.
- `ValueError` — Unsupported representation, invalid storage, material
binding, geometry, cutoff, selection or arithmetic range.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/cloud_moments.py#L239-L362)
