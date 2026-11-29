# particula.data.product

*module*

Validated materialized measurement products and portable field contracts.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L1-L1)

## particula.data.product.DerivedMeasurement

*class*

```python
class DerivedMeasurement(Measurement)
```

Bases: `particula.data.measurement.Measurement`

A scalar product with per-scan quality, parents and calibration links.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L99-L136)

### particula.data.product.DerivedMeasurement.grids

*attribute* · *instance attribute*

```python
grids = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L136-L136)

### particula.data.product.DerivedMeasurement.lazy_frame

*attribute* · *instance attribute*

```python
lazy_frame = scans.with_columns(pl.lit(manifest['source_sha256']).alias('source_sha256'))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L131-L133)

### particula.data.product.DerivedMeasurement.lazy_issues

*attribute* · *instance attribute*

```python
lazy_issues = issues
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L134-L134)

### particula.data.product.DerivedMeasurement.manifest

*attribute* · *instance attribute*

```python
manifest = manifest
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L135-L135)

### particula.data.product.DerivedMeasurement.frame

*property*

```python
frame: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect the selected scans in memory, including their source IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L163-L165)

### particula.data.product.DerivedMeasurement.issues

*property*

```python
issues: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect source-located diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L168-L170)

### particula.data.product.DerivedMeasurement.product_id

*property*

```python
product_id: str
```

Inherited from: `particula.data.measurement.Measurement`

Identify the source interpretation, deployment and selected scans.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L146-L160)

### particula.data.product.DerivedMeasurement.__init__

*method*

```python
def __init__(scans: pl.LazyFrame, issues: pl.LazyFrame, manifest: dict) -> None
```

Verify the declared operation, result field and row-level lineage.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L102-L136)

### particula.data.product.DerivedMeasurement._delimited_schema

*method*

```python
def _delimited_schema(manifest)
```

Inherited from: `particula.data.measurement.Measurement`

Derive the combined scan schema from the recorded file segments.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L131-L143)

### particula.data.product.DerivedMeasurement._flag_column

*method*

```python
def _flag_column() -> str | None
```

Inherited from: `particula.data.measurement.Measurement`

Return the name of the scan-level flag column, if present.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L264-L272)

### particula.data.product.DerivedMeasurement.available_operations

*method*

```python
def available_operations() -> dict[str, tuple[str, ...]]
```

Inherited from: `particula.data.measurement.Measurement`

Map compatible operation names to their required input names.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L302-L310)

### particula.data.product.DerivedMeasurement.filter

*method*

```python
def filter(predicate: pl.Expr | pl.Series | str | Iterable[pl.Expr | pl.Series | str] | bool | list[bool] | np.ndarray) -> Self
```

Inherited from: `particula.data.measurement.Measurement`

Select scans while retaining the original source diagnostics.

**Parameters**

- `predicate` (`pl.Expr | pl.Series | str | Iterable[pl.Expr | pl.Series | str] | bool | list[bool] | np.ndarray`) — Boolean expression, column, mask, or predicates accepted by Polars LazyFrame.filter.

**Returns**

- (`Self`) — Measurement of the same type with a lazily filtered scan table.
- (`Self`) — The manifest and diagnostics still describe the full source.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L172-L209)

### particula.data.product.DerivedMeasurement.flag_summary

*method*

```python
def flag_summary() -> pl.LazyFrame
```

Inherited from: `particula.data.measurement.Measurement`

Count each quality condition once per scan.

**Returns**

- (`pl.LazyFrame`) — Lazy table of flag labels, affected and total scan counts, and
- (`pl.LazyFrame`) — the first and last UTC time at which each flag appeared.

**Raises**

- `ValueError` — The measurement has no declared quality flags.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L274-L300)

### particula.data.product.DerivedMeasurement.quality_summary

*method*

```python
def quality_summary(field: str, *, exclude_flags: str | Iterable[str] = (), exclude_repaired: bool = False) -> pl.LazyFrame
```

Inherited from: `particula.data.measurement.Measurement`

Summarize a scalar field after explicit source-quality exclusions.

**Parameters**

- `field` (`str`) — Name of a scalar field declared in the profile.
- `exclude_flags` (`str | Iterable[str]`) (default: `()`) — Exclude scans carrying these vendor or derived flags.
- `exclude_repaired` (`bool`) (default: `False`) — Omit scans reconstructed from logger fragments.

**Returns**

- (`pl.LazyFrame`) — One lazy row with the source, exclusion policy, scan and sample
- (`pl.LazyFrame`) — counts, and UTC bounds of excluded scans. The mean weights each
- (`pl.LazyFrame`) — retained, non-null sample equally and uses the field's output unit.

**Raises**

- `ValueError` — The field is undeclared or the requested flag
exclusions require a missing vendor status field.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L211-L262)

## particula.data.product.FieldContract

*class* · *dataclass*

```python
class FieldContract
```

Select a field by quantity, unit and optional coordinate requirements.

**Parameters**

- `quantity` (`str`) — Measured quantity, e.g. voltage or number_per_log10_diameter.
- `unit` (`str`) — Unit expected by the implementation.
- `field` (`str | None`) (default: `None`) — Optional explicit column if several channels match.
- `axes` (`tuple[str, ...]`) (default: `()`) — Ordered axis names for an array or spectrum. Empty for a scalar.
- `basis` (`str | None`) (default: `None`) — Required diameter convention, e.g. electrical_mobility.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L40-L96)

### particula.data.product.FieldContract.axes

*attribute* · *class attribute* · *instance attribute*

```python
axes: tuple[str, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L55-L55)

### particula.data.product.FieldContract.basis

*attribute* · *class attribute* · *instance attribute*

```python
basis: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L56-L56)

### particula.data.product.FieldContract.field

*attribute* · *class attribute* · *instance attribute*

```python
field: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L54-L54)

### particula.data.product.FieldContract.quantity

*attribute* · *instance attribute*

```python
quantity: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L52-L52)

### particula.data.product.FieldContract.unit

*attribute* · *instance attribute*

```python
unit: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L53-L53)

### particula.data.product.FieldContract.__init__

*method*

```python
def __init__(quantity: str, unit: str, field: str | None = None, axes: tuple[str, ...] = (), basis: str | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L0-L0)

### particula.data.product.FieldContract.__post_init__

*method*

```python
def __post_init__() -> None
```

Require enough information to interpret the measured values.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L58-L69)

### particula.data.product.FieldContract.resolve

*method*

```python
def resolve(fields: list[dict]) -> dict
```

Select exactly one compatible field by quantity and optional name.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L71-L96)

## particula.data.product._reference_units

*function* · *cached*

```python
def _reference_units() -> dict[str, str]
```

Read physical dimensions from the installed measurement schema.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L25-L37)

## particula.data.product.product_fields

*function*

```python
def product_fields(product: Measurement) -> list[dict]
```

Describe scalar and array inputs with their coordinate grids.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L13-L22)
