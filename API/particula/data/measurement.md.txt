# particula.data.measurement

*module*

Measurement products with unit definitions, grids and source-scoped IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L1-L1)

## particula.data.measurement.AerodynamicNumberSpectrum

*class*

```python
class AerodynamicNumberSpectrum(NumberSizeSpectrum)
```

Bases: `particula.data.measurement.NumberSizeSpectrum`

Number per log10 aerodynamic diameter.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L452-L455)

### particula.data.measurement.AerodynamicNumberSpectrum.diameter_basis

*attribute* · *class attribute* · *instance attribute*

```python
diameter_basis = 'aerodynamic'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L455-L455)

### particula.data.measurement.AerodynamicNumberSpectrum.grids

*attribute* · *instance attribute*

```python
grids = manifest['grids']
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L151-L151)

### particula.data.measurement.AerodynamicNumberSpectrum.lazy_frame

*attribute* · *instance attribute*

```python
lazy_frame = scans.with_columns(pl.lit(manifest['source_sha256']).alias('source_sha256'))
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L146-L148)

### particula.data.measurement.AerodynamicNumberSpectrum.lazy_issues

*attribute* · *instance attribute*

```python
lazy_issues = issues
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L149-L149)

### particula.data.measurement.AerodynamicNumberSpectrum.manifest

*attribute* · *instance attribute*

```python
manifest = manifest
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L150-L150)

### particula.data.measurement.AerodynamicNumberSpectrum.frame

*property*

```python
frame: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect the selected scans in memory, including their source IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L195-L197)

### particula.data.measurement.AerodynamicNumberSpectrum.issues

*property*

```python
issues: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect source-located diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L200-L202)

### particula.data.measurement.AerodynamicNumberSpectrum.product_id

*property*

```python
product_id: str
```

Inherited from: `particula.data.measurement.Measurement`

Identify the source interpretation, deployment and selected scans.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L178-L192)

### particula.data.measurement.AerodynamicNumberSpectrum.__init__

*method*

```python
def __init__(scans: pl.LazyFrame, issues: pl.LazyFrame, manifest: dict) -> None
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Require a number-per-decade spectrum on a compatible grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L374-L390)

### particula.data.measurement.AerodynamicNumberSpectrum._per_bin

*method*

```python
def _per_bin() -> pl.Expr
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Integrate dN/dlog10(D) over each bin using its grid width.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L411-L426)

### particula.data.measurement.AerodynamicNumberSpectrum.available_operations

*method*

```python
def available_operations() -> dict[str, tuple[str, ...]]
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Report the spectrum integral.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L437-L443)

### particula.data.measurement.AerodynamicNumberSpectrum.bin_number_concentration

*method*

```python
def bin_number_concentration() -> pl.LazyFrame
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Return number concentration per measured bin, retaining nulls.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L428-L435)

### particula.data.measurement.AerodynamicNumberSpectrum.integrated_number

*method*

```python
def integrated_number() -> pl.LazyFrame
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Integrate number concentration over the reported diameter bins.

Instrument bounds supply each bin’s log10 width. Uniform AIM grids
use the reciprocal of the reported channels per decade.

**Returns**

- (`pl.LazyFrame`) — Lazy table of scan IDs, UTC times and integrated number in the
- (`pl.LazyFrame`) — profile's concentration unit. A missing channel yields a null
- (`pl.LazyFrame`) — total for that scan.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L392-L409)

### particula.data.measurement.AerodynamicNumberSpectrum._delimited_schema

*method*

```python
def _delimited_schema(manifest)
```

Inherited from: `particula.data.measurement.Measurement`

Derive the combined scan schema from the recorded file segments.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L163-L175)

### particula.data.measurement.AerodynamicNumberSpectrum._flag_column

*method*

```python
def _flag_column() -> str | None
```

Inherited from: `particula.data.measurement.Measurement`

Return the name of the scan-level flag column, if present.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L296-L304)

### particula.data.measurement.AerodynamicNumberSpectrum.filter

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

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L204-L241)

### particula.data.measurement.AerodynamicNumberSpectrum.flag_summary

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

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L306-L332)

### particula.data.measurement.AerodynamicNumberSpectrum.quality_summary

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

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L243-L294)

## particula.data.measurement.Measurement

*class*

```python
class Measurement
```

Measurements from one source, with a row per accepted scan.

**Attributes**

- `lazy_frame` — Scan columns in profile output units, with UTC timestamps. The source digest and first physical line identify each scan.
- `lazy_issues` — Parse diagnostics with inclusive physical line spans.
- `manifest` — Import provenance, including the profile and source layouts.
- `grids` — Coordinate definitions keyed by the grid ID stored on each scan that contains spectral or array data.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L120-L342)

### particula.data.measurement.Measurement.grids

*attribute* · *instance attribute*

```python
grids = manifest['grids']
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L151-L151)

### particula.data.measurement.Measurement.lazy_frame

*attribute* · *instance attribute*

```python
lazy_frame = scans.with_columns(pl.lit(manifest['source_sha256']).alias('source_sha256'))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L146-L148)

### particula.data.measurement.Measurement.lazy_issues

*attribute* · *instance attribute*

```python
lazy_issues = issues
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L149-L149)

### particula.data.measurement.Measurement.manifest

*attribute* · *instance attribute*

```python
manifest = manifest
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L150-L150)

### particula.data.measurement.Measurement.frame

*property*

```python
frame: pl.DataFrame
```

Collect the selected scans in memory, including their source IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L195-L197)

### particula.data.measurement.Measurement.issues

*property*

```python
issues: pl.DataFrame
```

Collect source-located diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L200-L202)

### particula.data.measurement.Measurement.product_id

*property*

```python
product_id: str
```

Identify the source interpretation, deployment and selected scans.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L178-L192)

### particula.data.measurement.Measurement.__init__

*method*

```python
def __init__(scans: pl.LazyFrame, issues: pl.LazyFrame, manifest: dict) -> None
```

Validate scan columns and coordinates against the source layouts.

**Parameters**

- `scans` (`pl.LazyFrame`) — Lazy scan table with columns defined by the profile.
- `issues` (`pl.LazyFrame`) — Lazy diagnostic table for the original source.
- `manifest` (`dict`) — Import manifest containing the profile, segment headers, grids and source digest.

**Raises**

- `ValueError` — Scan column types or grids disagree with the layouts.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L132-L161)

### particula.data.measurement.Measurement._delimited_schema

*method*

```python
def _delimited_schema(manifest)
```

Derive the combined scan schema from the recorded file segments.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L163-L175)

### particula.data.measurement.Measurement._flag_column

*method*

```python
def _flag_column() -> str | None
```

Return the name of the scan-level flag column, if present.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L296-L304)

### particula.data.measurement.Measurement.available_operations

*method*

```python
def available_operations() -> dict[str, tuple[str, ...]]
```

Map compatible operation names to their required input names.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L334-L342)

### particula.data.measurement.Measurement.filter

*method*

```python
def filter(predicate: pl.Expr | pl.Series | str | Iterable[pl.Expr | pl.Series | str] | bool | list[bool] | np.ndarray) -> Self
```

Select scans while retaining the original source diagnostics.

**Parameters**

- `predicate` (`pl.Expr | pl.Series | str | Iterable[pl.Expr | pl.Series | str] | bool | list[bool] | np.ndarray`) — Boolean expression, column, mask, or predicates accepted by Polars LazyFrame.filter.

**Returns**

- (`Self`) — Measurement of the same type with a lazily filtered scan table.
- (`Self`) — The manifest and diagnostics still describe the full source.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L204-L241)

### particula.data.measurement.Measurement.flag_summary

*method*

```python
def flag_summary() -> pl.LazyFrame
```

Count each quality condition once per scan.

**Returns**

- (`pl.LazyFrame`) — Lazy table of flag labels, affected and total scan counts, and
- (`pl.LazyFrame`) — the first and last UTC time at which each flag appeared.

**Raises**

- `ValueError` — The measurement has no declared quality flags.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L306-L332)

### particula.data.measurement.Measurement.quality_summary

*method*

```python
def quality_summary(field: str, *, exclude_flags: str | Iterable[str] = (), exclude_repaired: bool = False) -> pl.LazyFrame
```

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

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L243-L294)

## particula.data.measurement.MobilityNumberSpectrum

*class*

```python
class MobilityNumberSpectrum(NumberSizeSpectrum)
```

Bases: `particula.data.measurement.NumberSizeSpectrum`

Number per log10 electrical-mobility diameter.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L446-L449)

### particula.data.measurement.MobilityNumberSpectrum.diameter_basis

*attribute* · *class attribute* · *instance attribute*

```python
diameter_basis = 'electrical_mobility'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L449-L449)

### particula.data.measurement.MobilityNumberSpectrum.grids

*attribute* · *instance attribute*

```python
grids = manifest['grids']
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L151-L151)

### particula.data.measurement.MobilityNumberSpectrum.lazy_frame

*attribute* · *instance attribute*

```python
lazy_frame = scans.with_columns(pl.lit(manifest['source_sha256']).alias('source_sha256'))
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L146-L148)

### particula.data.measurement.MobilityNumberSpectrum.lazy_issues

*attribute* · *instance attribute*

```python
lazy_issues = issues
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L149-L149)

### particula.data.measurement.MobilityNumberSpectrum.manifest

*attribute* · *instance attribute*

```python
manifest = manifest
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L150-L150)

### particula.data.measurement.MobilityNumberSpectrum.frame

*property*

```python
frame: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect the selected scans in memory, including their source IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L195-L197)

### particula.data.measurement.MobilityNumberSpectrum.issues

*property*

```python
issues: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect source-located diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L200-L202)

### particula.data.measurement.MobilityNumberSpectrum.product_id

*property*

```python
product_id: str
```

Inherited from: `particula.data.measurement.Measurement`

Identify the source interpretation, deployment and selected scans.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L178-L192)

### particula.data.measurement.MobilityNumberSpectrum.__init__

*method*

```python
def __init__(scans: pl.LazyFrame, issues: pl.LazyFrame, manifest: dict) -> None
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Require a number-per-decade spectrum on a compatible grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L374-L390)

### particula.data.measurement.MobilityNumberSpectrum._per_bin

*method*

```python
def _per_bin() -> pl.Expr
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Integrate dN/dlog10(D) over each bin using its grid width.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L411-L426)

### particula.data.measurement.MobilityNumberSpectrum.available_operations

*method*

```python
def available_operations() -> dict[str, tuple[str, ...]]
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Report the spectrum integral.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L437-L443)

### particula.data.measurement.MobilityNumberSpectrum.bin_number_concentration

*method*

```python
def bin_number_concentration() -> pl.LazyFrame
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Return number concentration per measured bin, retaining nulls.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L428-L435)

### particula.data.measurement.MobilityNumberSpectrum.integrated_number

*method*

```python
def integrated_number() -> pl.LazyFrame
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Integrate number concentration over the reported diameter bins.

Instrument bounds supply each bin’s log10 width. Uniform AIM grids
use the reciprocal of the reported channels per decade.

**Returns**

- (`pl.LazyFrame`) — Lazy table of scan IDs, UTC times and integrated number in the
- (`pl.LazyFrame`) — profile's concentration unit. A missing channel yields a null
- (`pl.LazyFrame`) — total for that scan.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L392-L409)

### particula.data.measurement.MobilityNumberSpectrum._delimited_schema

*method*

```python
def _delimited_schema(manifest)
```

Inherited from: `particula.data.measurement.Measurement`

Derive the combined scan schema from the recorded file segments.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L163-L175)

### particula.data.measurement.MobilityNumberSpectrum._flag_column

*method*

```python
def _flag_column() -> str | None
```

Inherited from: `particula.data.measurement.Measurement`

Return the name of the scan-level flag column, if present.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L296-L304)

### particula.data.measurement.MobilityNumberSpectrum.filter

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

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L204-L241)

### particula.data.measurement.MobilityNumberSpectrum.flag_summary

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

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L306-L332)

### particula.data.measurement.MobilityNumberSpectrum.quality_summary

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

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L243-L294)

## particula.data.measurement.NumberSizeSpectrum

*class*

```python
class NumberSizeSpectrum(Measurement)
```

Bases: `particula.data.measurement.Measurement`

Number per log10 diameter on an explicit physical diameter basis.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L369-L443)

### particula.data.measurement.NumberSizeSpectrum.diameter_basis

*attribute* · *class attribute* · *instance attribute*

```python
diameter_basis: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L372-L372)

### particula.data.measurement.NumberSizeSpectrum.grids

*attribute* · *instance attribute*

```python
grids = manifest['grids']
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L151-L151)

### particula.data.measurement.NumberSizeSpectrum.lazy_frame

*attribute* · *instance attribute*

```python
lazy_frame = scans.with_columns(pl.lit(manifest['source_sha256']).alias('source_sha256'))
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L146-L148)

### particula.data.measurement.NumberSizeSpectrum.lazy_issues

*attribute* · *instance attribute*

```python
lazy_issues = issues
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L149-L149)

### particula.data.measurement.NumberSizeSpectrum.manifest

*attribute* · *instance attribute*

```python
manifest = manifest
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L150-L150)

### particula.data.measurement.NumberSizeSpectrum.frame

*property*

```python
frame: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect the selected scans in memory, including their source IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L195-L197)

### particula.data.measurement.NumberSizeSpectrum.issues

*property*

```python
issues: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect source-located diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L200-L202)

### particula.data.measurement.NumberSizeSpectrum.product_id

*property*

```python
product_id: str
```

Inherited from: `particula.data.measurement.Measurement`

Identify the source interpretation, deployment and selected scans.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L178-L192)

### particula.data.measurement.NumberSizeSpectrum.__init__

*method*

```python
def __init__(scans: pl.LazyFrame, issues: pl.LazyFrame, manifest: dict) -> None
```

Require a number-per-decade spectrum on a compatible grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L374-L390)

### particula.data.measurement.NumberSizeSpectrum._per_bin

*method*

```python
def _per_bin() -> pl.Expr
```

Integrate dN/dlog10(D) over each bin using its grid width.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L411-L426)

### particula.data.measurement.NumberSizeSpectrum.available_operations

*method*

```python
def available_operations() -> dict[str, tuple[str, ...]]
```

Report the spectrum integral.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L437-L443)

### particula.data.measurement.NumberSizeSpectrum.bin_number_concentration

*method*

```python
def bin_number_concentration() -> pl.LazyFrame
```

Return number concentration per measured bin, retaining nulls.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L428-L435)

### particula.data.measurement.NumberSizeSpectrum.integrated_number

*method*

```python
def integrated_number() -> pl.LazyFrame
```

Integrate number concentration over the reported diameter bins.

Instrument bounds supply each bin’s log10 width. Uniform AIM grids
use the reciprocal of the reported channels per decade.

**Returns**

- (`pl.LazyFrame`) — Lazy table of scan IDs, UTC times and integrated number in the
- (`pl.LazyFrame`) — profile's concentration unit. A missing channel yields a null
- (`pl.LazyFrame`) — total for that scan.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L392-L409)

### particula.data.measurement.NumberSizeSpectrum._delimited_schema

*method*

```python
def _delimited_schema(manifest)
```

Inherited from: `particula.data.measurement.Measurement`

Derive the combined scan schema from the recorded file segments.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L163-L175)

### particula.data.measurement.NumberSizeSpectrum._flag_column

*method*

```python
def _flag_column() -> str | None
```

Inherited from: `particula.data.measurement.Measurement`

Return the name of the scan-level flag column, if present.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L296-L304)

### particula.data.measurement.NumberSizeSpectrum.filter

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

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L204-L241)

### particula.data.measurement.NumberSizeSpectrum.flag_summary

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

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L306-L332)

### particula.data.measurement.NumberSizeSpectrum.quality_summary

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

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L243-L294)

## particula.data.measurement.OpticalNumberSpectrum

*class*

```python
class OpticalNumberSpectrum(NumberSizeSpectrum)
```

Bases: `particula.data.measurement.NumberSizeSpectrum`

Number per log10 optical-equivalent diameter.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L458-L461)

### particula.data.measurement.OpticalNumberSpectrum.diameter_basis

*attribute* · *class attribute* · *instance attribute*

```python
diameter_basis = 'optical'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L461-L461)

### particula.data.measurement.OpticalNumberSpectrum.grids

*attribute* · *instance attribute*

```python
grids = manifest['grids']
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L151-L151)

### particula.data.measurement.OpticalNumberSpectrum.lazy_frame

*attribute* · *instance attribute*

```python
lazy_frame = scans.with_columns(pl.lit(manifest['source_sha256']).alias('source_sha256'))
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L146-L148)

### particula.data.measurement.OpticalNumberSpectrum.lazy_issues

*attribute* · *instance attribute*

```python
lazy_issues = issues
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L149-L149)

### particula.data.measurement.OpticalNumberSpectrum.manifest

*attribute* · *instance attribute*

```python
manifest = manifest
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L150-L150)

### particula.data.measurement.OpticalNumberSpectrum.frame

*property*

```python
frame: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect the selected scans in memory, including their source IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L195-L197)

### particula.data.measurement.OpticalNumberSpectrum.issues

*property*

```python
issues: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect source-located diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L200-L202)

### particula.data.measurement.OpticalNumberSpectrum.product_id

*property*

```python
product_id: str
```

Inherited from: `particula.data.measurement.Measurement`

Identify the source interpretation, deployment and selected scans.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L178-L192)

### particula.data.measurement.OpticalNumberSpectrum.__init__

*method*

```python
def __init__(scans: pl.LazyFrame, issues: pl.LazyFrame, manifest: dict) -> None
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Require a number-per-decade spectrum on a compatible grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L374-L390)

### particula.data.measurement.OpticalNumberSpectrum._per_bin

*method*

```python
def _per_bin() -> pl.Expr
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Integrate dN/dlog10(D) over each bin using its grid width.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L411-L426)

### particula.data.measurement.OpticalNumberSpectrum.available_operations

*method*

```python
def available_operations() -> dict[str, tuple[str, ...]]
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Report the spectrum integral.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L437-L443)

### particula.data.measurement.OpticalNumberSpectrum.bin_number_concentration

*method*

```python
def bin_number_concentration() -> pl.LazyFrame
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Return number concentration per measured bin, retaining nulls.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L428-L435)

### particula.data.measurement.OpticalNumberSpectrum.integrated_number

*method*

```python
def integrated_number() -> pl.LazyFrame
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Integrate number concentration over the reported diameter bins.

Instrument bounds supply each bin’s log10 width. Uniform AIM grids
use the reciprocal of the reported channels per decade.

**Returns**

- (`pl.LazyFrame`) — Lazy table of scan IDs, UTC times and integrated number in the
- (`pl.LazyFrame`) — profile's concentration unit. A missing channel yields a null
- (`pl.LazyFrame`) — total for that scan.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L392-L409)

### particula.data.measurement.OpticalNumberSpectrum._delimited_schema

*method*

```python
def _delimited_schema(manifest)
```

Inherited from: `particula.data.measurement.Measurement`

Derive the combined scan schema from the recorded file segments.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L163-L175)

### particula.data.measurement.OpticalNumberSpectrum._flag_column

*method*

```python
def _flag_column() -> str | None
```

Inherited from: `particula.data.measurement.Measurement`

Return the name of the scan-level flag column, if present.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L296-L304)

### particula.data.measurement.OpticalNumberSpectrum.filter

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

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L204-L241)

### particula.data.measurement.OpticalNumberSpectrum.flag_summary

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

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L306-L332)

### particula.data.measurement.OpticalNumberSpectrum.quality_summary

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

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L243-L294)

## particula.data.measurement.ParticleCountRate

*class*

```python
class ParticleCountRate(Measurement)
```

Bases: `particula.data.measurement.Measurement`

A measurement containing detector count rate in declared units.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L345-L366)

### particula.data.measurement.ParticleCountRate.grids

*attribute* · *instance attribute*

```python
grids = manifest['grids']
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L151-L151)

### particula.data.measurement.ParticleCountRate.lazy_frame

*attribute* · *instance attribute*

```python
lazy_frame = scans.with_columns(pl.lit(manifest['source_sha256']).alias('source_sha256'))
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L146-L148)

### particula.data.measurement.ParticleCountRate.lazy_issues

*attribute* · *instance attribute*

```python
lazy_issues = issues
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L149-L149)

### particula.data.measurement.ParticleCountRate.manifest

*attribute* · *instance attribute*

```python
manifest = manifest
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L150-L150)

### particula.data.measurement.ParticleCountRate.frame

*property*

```python
frame: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect the selected scans in memory, including their source IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L195-L197)

### particula.data.measurement.ParticleCountRate.issues

*property*

```python
issues: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect source-located diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L200-L202)

### particula.data.measurement.ParticleCountRate.product_id

*property*

```python
product_id: str
```

Inherited from: `particula.data.measurement.Measurement`

Identify the source interpretation, deployment and selected scans.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L178-L192)

### particula.data.measurement.ParticleCountRate.__init__

*method*

```python
def __init__(scans: pl.LazyFrame, issues: pl.LazyFrame, manifest: dict) -> None
```

Require a profile that declares a detector count-rate field.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L348-L359)

### particula.data.measurement.ParticleCountRate.available_operations

*method*

```python
def available_operations() -> dict[str, tuple[str, ...]]
```

Include sample flow as a prerequisite for number concentration.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L361-L366)

### particula.data.measurement.ParticleCountRate._delimited_schema

*method*

```python
def _delimited_schema(manifest)
```

Inherited from: `particula.data.measurement.Measurement`

Derive the combined scan schema from the recorded file segments.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L163-L175)

### particula.data.measurement.ParticleCountRate._flag_column

*method*

```python
def _flag_column() -> str | None
```

Inherited from: `particula.data.measurement.Measurement`

Return the name of the scan-level flag column, if present.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L296-L304)

### particula.data.measurement.ParticleCountRate.filter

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

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L204-L241)

### particula.data.measurement.ParticleCountRate.flag_summary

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

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L306-L332)

### particula.data.measurement.ParticleCountRate.quality_summary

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

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L243-L294)

## particula.data.measurement._diameter_count

*function*

```python
def _diameter_count(grid: dict, source_format: str) -> int
```

Validate a measured diameter grid and its bounds or log widths.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L87-L117)

## particula.data.measurement._instrument_grid_schema

*function*

```python
def _instrument_grid_schema(manifest: dict, spec: dict) -> dict
```

Validate the instrument size grid and its fixed-width columns.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L41-L61)

## particula.data.measurement._instrument_schema

*function*

```python
def _instrument_schema(manifest: dict) -> dict
```

Validate stored instrument grids and derive the scan schema.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L14-L38)

## particula.data.measurement._size_bin_count

*function*

```python
def _size_bin_count(grid: dict) -> int
```

Validate reported size limits with or without source bin medians.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L64-L84)

## particula.data.measurement.measurement

*function*

```python
def measurement(scans: pl.LazyFrame, issues: pl.LazyFrame, manifest: dict) -> Measurement
```

Select the product by measured quantities and coordinate basis.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L464-L481)
