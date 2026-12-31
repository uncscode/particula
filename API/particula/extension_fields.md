# particula.extension_fields

*module*

Explicit descriptors and storage for persistent user simulation fields.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L1-L1)

## particula.extension_fields._DTYPES

*attribute* · *module attribute*

```python
_DTYPES = {np.dtype('float64'), np.dtype('int32'), np.dtype('int64')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L18-L18)

## particula.extension_fields._LAYOUTS

*attribute* · *module attribute*

```python
_LAYOUTS = {('box'), ('box', 'particle'), ('box', 'gas_species'), ('box', 'particle_species'), ('box', 'particle', 'particle_species')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L11-L17)

## particula.extension_fields.ExtensionFields

*class*

```python
class ExtensionFields
```

Own named numeric arrays with explicit shape and dtype admission.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L224-L427)

### particula.extension_fields.ExtensionFields._arrays

*attribute* · *instance attribute*

```python
_arrays: dict[str, np.ndarray] = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L234-L234)

### particula.extension_fields.ExtensionFields._defer_dilution_removal

*attribute* · *instance attribute*

```python
_defer_dilution_removal = np.zeros(dimensions['box'], dtype=bool)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L232-L232)

### particula.extension_fields.ExtensionFields._dimensions

*attribute* · *instance attribute*

```python
_dimensions = dict(dimensions)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L229-L229)

### particula.extension_fields.ExtensionFields._ledgers

*attribute* · *instance attribute*

```python
_ledgers: dict[str, np.ndarray] = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L235-L235)

### particula.extension_fields.ExtensionFields._specs

*attribute* · *instance attribute*

```python
_specs: dict[str, FieldSpec] = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L233-L233)

### particula.extension_fields.ExtensionFields.specs

*property*

```python
specs
```

Return a read-only view of registered descriptors.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L238-L240)

### particula.extension_fields.ExtensionFields.__deepcopy__

*method*

```python
def __deepcopy__(memo)
```

Copy persistent state without transferring an active box driver.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L281-L288)

### particula.extension_fields.ExtensionFields.__getitem__

*method*

```python
def __getitem__(name)
```

Return a held numeric field by identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L242-L244)

### particula.extension_fields.ExtensionFields.__init__

*method*

```python
def __init__(dimensions)
```

Bind named axis sizes from an owning aerosol schema.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L227-L235)

### particula.extension_fields.ExtensionFields._activate_particles

*method*

```python
def _activate_particles(before_counts, after_counts)
```

Initialize newly active slots and record their additive inventory.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L390-L402)

### particula.extension_fields.ExtensionFields._resample_particles

*method*

```python
def _resample_particles(plan)
```

Transport tracers using the native remap's exact count overlaps.

Called on private source-transaction state after native plan validation.
Changing representation adds no source or removal inventory.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L357-L388)

### particula.extension_fields.ExtensionFields.add

*method*

```python
def add(spec, values=None)
```

Register owned storage without replacing an existing field.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L246-L271)

### particula.extension_fields.ExtensionFields.box_view

*method*

```python
def box_view(box)
```

Retain writable slices of staged storage for one box.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L294-L308)

### particula.extension_fields.ExtensionFields.copy

*method*

```python
def copy()
```

Detach every field while retaining immutable descriptors.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L273-L279)

### particula.extension_fields.ExtensionFields.inventory_changes

*method*

```python
def inventory_changes(name)
```

Return detached cumulative source and removal inventories per box.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L408-L413)

### particula.extension_fields.ExtensionFields.items

*method*

```python
def items()
```

Iterate registered names and arrays in registration order.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L290-L292)

### particula.extension_fields.ExtensionFields.merge_particles

*method*

```python
def merge_particles(donor, recipient)
```

Apply admitted single-box resolved pairs to additive quantities.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L344-L355)

### particula.extension_fields.ExtensionFields.particle_names

*method*

```python
def particle_names()
```

Return names whose values follow resolved particle slots.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L330-L336)

### particula.extension_fields.ExtensionFields.require_additive

*method*

```python
def require_additive()
```

Reject undefined merger rules before selecting collisions.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L338-L342)

### particula.extension_fields.ExtensionFields.retire_particles

*method*

```python
def retire_particles(before_counts, after_counts)
```

Account count-only sinks, then clear retired slot values.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L415-L427)

### particula.extension_fields.ExtensionFields.transaction_arrays

*method*

```python
def transaction_arrays()
```

Expose internal inventory arrays to transactional publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L404-L406)

### particula.extension_fields.ExtensionFields.validate_layout

*method*

```python
def validate_layout(dimensions, population, active)
```

Validate shape, population semantics and active-field values.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L310-L328)

## particula.extension_fields.FieldSpec

*class* · *dataclass*

```python
class FieldSpec
```

Describe persistent state; units are metadata, not a conversion rule.

Particle policies are passive or additive per physical particle. Births
use initial_value, while retired slots use zero. Bounds apply to active
state; finite values are always required.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L21-L94)

### particula.extension_fields.FieldSpec.axes

*attribute* · *instance attribute*

```python
axes: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L31-L31)

### particula.extension_fields.FieldSpec.dtype

*attribute* · *class attribute* · *instance attribute*

```python
dtype: str = 'float64'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L33-L33)

### particula.extension_fields.FieldSpec.initial_value

*attribute* · *class attribute* · *instance attribute*

```python
initial_value: float = 0.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L34-L34)

### particula.extension_fields.FieldSpec.maximum

*attribute* · *class attribute* · *instance attribute*

```python
maximum: float | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L36-L36)

### particula.extension_fields.FieldSpec.minimum

*attribute* · *class attribute* · *instance attribute*

```python
minimum: float | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L35-L35)

### particula.extension_fields.FieldSpec.name

*attribute* · *instance attribute*

```python
name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L30-L30)

### particula.extension_fields.FieldSpec.particle_policy

*attribute* · *class attribute* · *instance attribute*

```python
particle_policy: str = 'passive'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L37-L37)

### particula.extension_fields.FieldSpec.units

*attribute* · *instance attribute*

```python
units: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L32-L32)

### particula.extension_fields.FieldSpec.version

*attribute* · *class attribute* · *instance attribute*

```python
version: int = 1
```

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L38-L38)

### particula.extension_fields.FieldSpec.__init__

*method*

```python
def __init__(name: str, axes: tuple[str, ...], units: str, dtype: str = 'float64', initial_value: float = 0.0, minimum: float | None = None, maximum: float | None = None, particle_policy: str = 'passive', version: int = 1) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L0-L0)

### particula.extension_fields.FieldSpec.__post_init__

*method*

```python
def __post_init__()
```

Reject ambiguous schemas before allocating storage.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L40-L85)

### particula.extension_fields.FieldSpec.validate

*method*

```python
def validate(values)
```

Check finite values and declared physical bounds.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L87-L94)

## particula.extension_fields._exact_inventory

*function*

```python
def _exact_inventory(counts, tags)
```

Sum exact binary64 products for an ill-conditioned CPU check.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L169-L174)

## particula.extension_fields._merge_additive

*function*

```python
def _merge_additive(values, donor, recipient)
```

Merge disjoint slots in a staged scalar or vector array for one box.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L109-L134)

## particula.extension_fields._merger_sum

*function*

```python
def _merger_sum(terms)
```

Retain cancellation even if a partial sum exceeds float64 range.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L97-L106)

## particula.extension_fields._tracer_inventory_matches

*function*

```python
def _tracer_inventory_matches(before, source, after, means)
```

Check each net, including product roundoff when signs cancel.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L137-L166)

## particula.extension_fields._tracer_means

*function*

```python
def _tracer_means(weights, source, starts, counts)
```

Preserve small contributions within each replacement and channel.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L177-L221)

## particula.extension_fields.field_dimensions

*function*

```python
def field_dimensions(particles, gas)
```

Resolve independent particle-material and gas-species widths.

[View source](https://github.com/uncscode/particula/blob/main/particula/extension_fields.py#L430-L437)
