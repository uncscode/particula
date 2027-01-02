# particula.particles.bulk_particle_data

*module*

Warm-cloud moments on a dry-air mass basis.

The Kessler (1969) layout carries cloud and rain water. The two-moment
layout of Seifert and Beheng (2001, doi:10.1016/S0169-8095(01)00126-0)
also carries drop numbers. Both store intensive values per kg of dry air.
Multiply a field by the box's dry air mass to recover kg or counts.
The layouts describe storage only. Process parameters such as a drop mass
cutoff belong to the scheme using the data.

**Examples**

```pycon
>>> import numpy as np
>>> from particula.particles.bulk_particle_data import (
...     BulkLayout, BulkParticleData,
... )
>>> cloud = BulkParticleData(
...     layout=BulkLayout.for_profile("kessler1969"),
...     volume=np.array([0.5, 2.0]),
...     dry_air_mass=np.array([0.6, 1.8]),
...     values={("mass", "cloud"): np.array([0.001, 0.002]),
...             ("mass", "rain"): np.zeros(2)},
... )
>>> ("number", "rain") in cloud.values
False
>>> cloud.values["mass", "rain"].tolist()
[0.0, 0.0]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L1-L1)

## particula.particles.bulk_particle_data._CATEGORIES

*attribute* · *module attribute*

```python
_CATEGORIES = ('cloud', 'rain')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L38-L38)

## particula.particles.bulk_particle_data._FieldKey

*attribute* · *module attribute*

```python
_FieldKey = tuple[str, str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L36-L36)

## particula.particles.bulk_particle_data._MASS

*attribute* · *module attribute*

```python
_MASS = tuple((BulkFieldSpec(('mass', c), *_METADATA['mass']) for c in _CATEGORIES))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L79-L81)

## particula.particles.bulk_particle_data._METADATA

*attribute* · *module attribute*

```python
_METADATA = {'mass': ('kg/kg', 'condensate'), 'number': ('#/kg', 'hydrometeor_number')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L40-L43)

## particula.particles.bulk_particle_data._NUMBER

*attribute* · *module attribute*

```python
_NUMBER = tuple((BulkFieldSpec(('number', c), *_METADATA['number']) for c in _CATEGORIES))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L82-L84)

## particula.particles.bulk_particle_data._PROFILES

*attribute* · *module attribute*

```python
_PROFILES = {'kessler1969': _MASS, 'sb2001': _MASS + _NUMBER}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L85-L85)

## particula.particles.bulk_particle_data._Vector

*attribute* · *module attribute*

```python
_Vector = NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L37-L37)

## particula.particles.bulk_particle_data.BulkFieldSpec

*class* · *dataclass*

```python
class BulkFieldSpec
```

Identify one predicted quantity and its contribution to a budget.

**Attributes**

- `key` (`_FieldKey`) — Pair of field type (mass or number) and category (cloud or rain).
- `units` (`str`) — kg/kg of dry air for water, #/kg of dry air for drops.
- `budget` (`str`) — Count water once in condensate, and predicted drops separately in hydrometeor_number.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L46-L76)

### particula.particles.bulk_particle_data.BulkFieldSpec.budget

*attribute* · *instance attribute*

```python
budget: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L59-L59)

### particula.particles.bulk_particle_data.BulkFieldSpec.key

*attribute* · *instance attribute*

```python
key: _FieldKey
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L57-L57)

### particula.particles.bulk_particle_data.BulkFieldSpec.units

*attribute* · *instance attribute*

```python
units: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L58-L58)

### particula.particles.bulk_particle_data.BulkFieldSpec.__init__

*method*

```python
def __init__(key: _FieldKey, units: str, budget: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L0-L0)

### particula.particles.bulk_particle_data.BulkFieldSpec.__post_init__

*method*

```python
def __post_init__() -> None
```

Reject unknown keys and inconsistent physical metadata.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L61-L76)

## particula.particles.bulk_particle_data.BulkLayout

*class* · *dataclass*

```python
class BulkLayout
```

Immutable identity of the predicted fields for a warm-cloud profile.

**Attributes**

- `profile_id` (`str`) — Stable scheme name, either kessler1969 or sb2001.
- `schema_version` (`int`) — Integer version of the storage contract, currently 1.
- `fields` (`tuple[BulkFieldSpec, ...]`) — Ordered descriptors. Mass precedes number and cloud precedes rain within each moment. Kessler omits both number fields.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L94-L123)

### particula.particles.bulk_particle_data.BulkLayout.fields

*attribute* · *instance attribute*

```python
fields: tuple[BulkFieldSpec, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L107-L107)

### particula.particles.bulk_particle_data.BulkLayout.profile_id

*attribute* · *instance attribute*

```python
profile_id: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L105-L105)

### particula.particles.bulk_particle_data.BulkLayout.schema_version

*attribute* · *instance attribute*

```python
schema_version: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L106-L106)

### particula.particles.bulk_particle_data.BulkLayout.__init__

*method*

```python
def __init__(profile_id: str, schema_version: int, fields: tuple[BulkFieldSpec, ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L0-L0)

### particula.particles.bulk_particle_data.BulkLayout.__post_init__

*method*

```python
def __post_init__() -> None
```

Check full profile identity, including order and metadata.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L114-L123)

### particula.particles.bulk_particle_data.BulkLayout.for_profile

*method* · *classmethod*

```python
def for_profile(profile_id: str) -> BulkLayout
```

Return the canonical layout for a supported profile ID.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L109-L112)

## particula.particles.bulk_particle_data.BulkParticleData

*class* · *dataclass*

```python
class BulkParticleData
```

Own writable warm-cloud moments for independent boxes.

Supply plain float64 NumPy vectors of shape (n_boxes,) with at least
one box. Construction copies every input separately in layout order.
Bindings and keys are fixed. Edit array elements in place and call
``validate_representation()`` after coordinated edits.

**Attributes**

- `layout` (`BulkLayout`) — Immutable description of this state's fields.
- `volume` (`_Vector`) — Positive finite represented air volume (m³) per box.
- `dry_air_mass` (`_Vector`) — Positive finite dry air mass (kg) in the same sample.
- `values` (`Mapping[_FieldKey, _Vector]`) — Finite nonnegative moments keyed by field type and category. For SB2001 a category has zero water exactly when it has zero drops in that box. An absent key means the moment is unavailable.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L152-L237)

### particula.particles.bulk_particle_data.BulkParticleData.distribution_type

*attribute* · *class attribute*

```python
distribution_type: Literal['bulk_moment'] = 'bulk_moment'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L170-L170)

### particula.particles.bulk_particle_data.BulkParticleData.dry_air_mass

*attribute* · *instance attribute*

```python
dry_air_mass: _Vector
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L173-L173)

### particula.particles.bulk_particle_data.BulkParticleData.layout

*attribute* · *instance attribute*

```python
layout: BulkLayout
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L171-L171)

### particula.particles.bulk_particle_data.BulkParticleData.values

*attribute* · *instance attribute*

```python
values: Mapping[_FieldKey, _Vector]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L174-L174)

### particula.particles.bulk_particle_data.BulkParticleData.volume

*attribute* · *instance attribute*

```python
volume: _Vector
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L172-L172)

### particula.particles.bulk_particle_data.BulkParticleData.n_boxes

*property*

```python
n_boxes: int
```

Number of independent represented samples.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L195-L197)

### particula.particles.bulk_particle_data.BulkParticleData.__deepcopy__

*method*

```python
def __deepcopy__(memo: dict[int, object]) -> BulkParticleData
```

Rebuild the read-only field mapping with independent vectors.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L233-L237)

### particula.particles.bulk_particle_data.BulkParticleData.__init__

*method*

```python
def __init__(layout: BulkLayout, volume: _Vector, dry_air_mass: _Vector, values: Mapping[_FieldKey, _Vector]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L0-L0)

### particula.particles.bulk_particle_data.BulkParticleData.__post_init__

*method*

```python
def __post_init__() -> None
```

Detach all inputs and check the complete state before use.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L176-L192)

### particula.particles.bulk_particle_data.BulkParticleData._box_view

*method*

```python
def _box_view(row: slice) -> BulkParticleData
```

Share a staged row without copying the public inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L216-L224)

### particula.particles.bulk_particle_data.BulkParticleData.copy

*method*

```python
def copy() -> BulkParticleData
```

Return a validated state sharing only the immutable layout.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L226-L231)

### particula.particles.bulk_particle_data.BulkParticleData.validate_representation

*method*

```python
def validate_representation() -> None
```

Raise ValueError for invalid geometry, moments or zero pairs.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L199-L214)

## particula.particles.bulk_particle_data._detach

*function*

```python
def _detach(name: str, vector: _Vector) -> _Vector
```

Reject implicit casts and masked arrays before copying.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L126-L130)

## particula.particles.bulk_particle_data._profile_fields

*function*

```python
def _profile_fields(profile_id: str) -> tuple[BulkFieldSpec, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L88-L91)

## particula.particles.bulk_particle_data._validate_vector

*function*

```python
def _validate_vector(name: str, vector: _Vector, n_boxes: int, *, geometry: bool = False) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/bulk_particle_data.py#L133-L149)
