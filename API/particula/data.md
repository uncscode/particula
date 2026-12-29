# particula.data

*module*

Import unit-described measurements with the optional data extra.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/__init__.py#L1-L1)

## particula.data.AerodynamicNumberSpectrum

*class*

```python
class AerodynamicNumberSpectrum(NumberSizeSpectrum)
```

Bases: `particula.data.measurement.NumberSizeSpectrum`

Re-exported from: `particula.data.measurement`

Number per log10 aerodynamic diameter.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L452-L455)

### particula.data.AerodynamicNumberSpectrum.diameter_basis

*attribute* · *class attribute* · *instance attribute*

```python
diameter_basis = 'aerodynamic'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L455-L455)

### particula.data.AerodynamicNumberSpectrum.grids

*attribute* · *instance attribute*

```python
grids = manifest['grids']
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L151-L151)

### particula.data.AerodynamicNumberSpectrum.lazy_frame

*attribute* · *instance attribute*

```python
lazy_frame = scans.with_columns(pl.lit(manifest['source_sha256']).alias('source_sha256'))
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L146-L148)

### particula.data.AerodynamicNumberSpectrum.lazy_issues

*attribute* · *instance attribute*

```python
lazy_issues = issues
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L149-L149)

### particula.data.AerodynamicNumberSpectrum.manifest

*attribute* · *instance attribute*

```python
manifest = manifest
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L150-L150)

### particula.data.AerodynamicNumberSpectrum.frame

*property*

```python
frame: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect the selected scans in memory, including their source IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L195-L197)

### particula.data.AerodynamicNumberSpectrum.issues

*property*

```python
issues: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect source-located diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L200-L202)

### particula.data.AerodynamicNumberSpectrum.product_id

*property*

```python
product_id: str
```

Inherited from: `particula.data.measurement.Measurement`

Identify the source interpretation, deployment and selected scans.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L178-L192)

### particula.data.AerodynamicNumberSpectrum.__init__

*method*

```python
def __init__(scans: pl.LazyFrame, issues: pl.LazyFrame, manifest: dict) -> None
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Require a number-per-decade spectrum on a compatible grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L374-L390)

### particula.data.AerodynamicNumberSpectrum._per_bin

*method*

```python
def _per_bin() -> pl.Expr
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Integrate dN/dlog10(D) over each bin using its grid width.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L411-L426)

### particula.data.AerodynamicNumberSpectrum.available_operations

*method*

```python
def available_operations() -> dict[str, tuple[str, ...]]
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Report the spectrum integral.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L437-L443)

### particula.data.AerodynamicNumberSpectrum.bin_number_concentration

*method*

```python
def bin_number_concentration() -> pl.LazyFrame
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Return number concentration per measured bin, retaining nulls.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L428-L435)

### particula.data.AerodynamicNumberSpectrum.integrated_number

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

### particula.data.AerodynamicNumberSpectrum._delimited_schema

*method*

```python
def _delimited_schema(manifest)
```

Inherited from: `particula.data.measurement.Measurement`

Derive the combined scan schema from the recorded file segments.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L163-L175)

### particula.data.AerodynamicNumberSpectrum._flag_column

*method*

```python
def _flag_column() -> str | None
```

Inherited from: `particula.data.measurement.Measurement`

Return the name of the scan-level flag column, if present.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L296-L304)

### particula.data.AerodynamicNumberSpectrum.filter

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

### particula.data.AerodynamicNumberSpectrum.flag_summary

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

### particula.data.AerodynamicNumberSpectrum.quality_summary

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

## particula.data.BatchReader

*class*

```python
class BatchReader(Protocol)
```

Bases: `Protocol`

Re-exported from: `particula.data.reader`

Normalized batches, active source layout and final import manifest.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/reader.py#L336-L344)

### particula.data.BatchReader.manifest

*attribute* · *instance attribute*

```python
manifest: dict | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/reader.py#L340-L340)

### particula.data.BatchReader.segment

*attribute* · *instance attribute*

```python
segment: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/reader.py#L339-L339)

### particula.data.BatchReader.batches

*method*

```python
def batches() -> Iterator[tuple[pl.DataFrame, pl.DataFrame]]
```

Yield scan and diagnostic frames and finalize metadata at EOF.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/reader.py#L342-L344)

## particula.data.Calibration

*class* · *dataclass*

```python
class Calibration
```

Re-exported from: `particula.data.deployment`

Traceable coefficients valid over a half-open UTC interval.

**Parameters**

- `reference` (`str`) — Unique certificate or revision identifier.
- `operation` (`str`) — Qualified operation consuming these coefficients.
- `start` (`datetime | str`) — Inclusive effective time with explicit timezone.
- `stop` (`datetime | str`) — Exclusive effective time.
- `coefficients` (`dict[str, float]`) — Finite numbers keyed by the operation's coefficient names.
- `units` (`dict[str, str]`) — Unit of each coefficient.
- `source` (`str`) — Traceable source of the calibration.
- `group` (`str | None`) (default: `None`) — Optional shared name for consecutive revisions.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L24-L68)

### particula.data.Calibration.coefficients

*attribute* · *instance attribute*

```python
coefficients: dict[str, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L43-L43)

### particula.data.Calibration.group

*attribute* · *class attribute* · *instance attribute*

```python
group: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L46-L46)

### particula.data.Calibration.operation

*attribute* · *instance attribute*

```python
operation: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L40-L40)

### particula.data.Calibration.reference

*attribute* · *instance attribute*

```python
reference: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L39-L39)

### particula.data.Calibration.source

*attribute* · *instance attribute*

```python
source: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L45-L45)

### particula.data.Calibration.start

*attribute* · *instance attribute*

```python
start: datetime | str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L41-L41)

### particula.data.Calibration.stop

*attribute* · *instance attribute*

```python
stop: datetime | str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L42-L42)

### particula.data.Calibration.units

*attribute* · *instance attribute*

```python
units: dict[str, str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L44-L44)

### particula.data.Calibration.__init__

*method*

```python
def __init__(reference: str, operation: str, start: datetime | str, stop: datetime | str, coefficients: dict[str, float], units: dict[str, str], source: str, group: str | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L0-L0)

### particula.data.Calibration.record

*method*

```python
def record() -> dict
```

Validate the certificate and return JSON-compatible UTC metadata.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L48-L68)

## particula.data.CampaignEvent

*class* · *dataclass*

```python
class CampaignEvent
```

Re-exported from: `particula.data.windows`

A half-open annotation on one deployment and optionally one channel.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L51-L74)

### particula.data.CampaignEvent.field

*attribute* · *class attribute* · *instance attribute*

```python
field: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L59-L59)

### particula.data.CampaignEvent.kind

*attribute* · *instance attribute*

```python
kind: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L55-L55)

### particula.data.CampaignEvent.member

*attribute* · *instance attribute*

```python
member: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L58-L58)

### particula.data.CampaignEvent.start

*attribute* · *instance attribute*

```python
start: datetime | str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L56-L56)

### particula.data.CampaignEvent.stop

*attribute* · *instance attribute*

```python
stop: datetime | str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L57-L57)

### particula.data.CampaignEvent.__init__

*method*

```python
def __init__(kind: str, start: datetime | str, stop: datetime | str, member: str, field: str | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L0-L0)

### particula.data.CampaignEvent.record

*method*

```python
def record() -> dict
```

Return portable bounds in UTC and the scope of this annotation.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L61-L74)

## particula.data.Deployment

*class* · *dataclass*

```python
class Deployment
```

Re-exported from: `particula.data.deployment`

Identify an instrument instance, its inlet and sample-volume basis.

**Parameters**

- `name` (`str`) — Run-specific deployment name.
- `inlet` (`str | None`) (default: `None`) — Sampling location or flow path.
- `volume_basis` (`str | None`) (default: `None`) — Reference conditions for sample volume, such as ambient.
- `serial` (`str | None`) (default: `None`) — Instrument serial number, when known.
- `calibrations` (`tuple[Calibration, ...]`) (default: `()`) — Effective-dated records available to this deployment.
- `start` (`datetime | str | None`) (default: `None`) — Optional inclusive start of deployment.
- `stop` (`datetime | str | None`) (default: `None`) — Optional exclusive end of deployment.
- `site` (`str | None`) (default: `None`) — Optional site identifier.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L71-L113)

### particula.data.Deployment.calibrations

*attribute* · *class attribute* · *instance attribute*

```python
calibrations: tuple[Calibration, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L90-L90)

### particula.data.Deployment.inlet

*attribute* · *class attribute* · *instance attribute*

```python
inlet: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L87-L87)

### particula.data.Deployment.name

*attribute* · *instance attribute*

```python
name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L86-L86)

### particula.data.Deployment.serial

*attribute* · *class attribute* · *instance attribute*

```python
serial: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L89-L89)

### particula.data.Deployment.site

*attribute* · *class attribute* · *instance attribute*

```python
site: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L93-L93)

### particula.data.Deployment.start

*attribute* · *class attribute* · *instance attribute*

```python
start: datetime | str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L91-L91)

### particula.data.Deployment.stop

*attribute* · *class attribute* · *instance attribute*

```python
stop: datetime | str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L92-L92)

### particula.data.Deployment.volume_basis

*attribute* · *class attribute* · *instance attribute*

```python
volume_basis: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L88-L88)

### particula.data.Deployment.__init__

*method*

```python
def __init__(name: str, inlet: str | None = None, volume_basis: str | None = None, serial: str | None = None, calibrations: tuple[Calibration, ...] = (), start: datetime | str | None = None, stop: datetime | str | None = None, site: str | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L0-L0)

### particula.data.Deployment.record

*method*

```python
def record() -> dict
```

Normalize times and verify unique calibration references.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L95-L113)

## particula.data.DerivedMeasurement

*class*

```python
class DerivedMeasurement(Measurement)
```

Bases: `particula.data.measurement.Measurement`

Re-exported from: `particula.data.product`

A scalar product with per-scan quality, parents and calibration links.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L99-L136)

### particula.data.DerivedMeasurement.grids

*attribute* · *instance attribute*

```python
grids = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L136-L136)

### particula.data.DerivedMeasurement.lazy_frame

*attribute* · *instance attribute*

```python
lazy_frame = scans.with_columns(pl.lit(manifest['source_sha256']).alias('source_sha256'))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L131-L133)

### particula.data.DerivedMeasurement.lazy_issues

*attribute* · *instance attribute*

```python
lazy_issues = issues
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L134-L134)

### particula.data.DerivedMeasurement.manifest

*attribute* · *instance attribute*

```python
manifest = manifest
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L135-L135)

### particula.data.DerivedMeasurement.frame

*property*

```python
frame: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect the selected scans in memory, including their source IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L195-L197)

### particula.data.DerivedMeasurement.issues

*property*

```python
issues: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect source-located diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L200-L202)

### particula.data.DerivedMeasurement.product_id

*property*

```python
product_id: str
```

Inherited from: `particula.data.measurement.Measurement`

Identify the source interpretation, deployment and selected scans.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L178-L192)

### particula.data.DerivedMeasurement.__init__

*method*

```python
def __init__(scans: pl.LazyFrame, issues: pl.LazyFrame, manifest: dict) -> None
```

Verify the declared operation, result field and row-level lineage.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L102-L136)

### particula.data.DerivedMeasurement._delimited_schema

*method*

```python
def _delimited_schema(manifest)
```

Inherited from: `particula.data.measurement.Measurement`

Derive the combined scan schema from the recorded file segments.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L163-L175)

### particula.data.DerivedMeasurement._flag_column

*method*

```python
def _flag_column() -> str | None
```

Inherited from: `particula.data.measurement.Measurement`

Return the name of the scan-level flag column, if present.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L296-L304)

### particula.data.DerivedMeasurement.available_operations

*method*

```python
def available_operations() -> dict[str, tuple[str, ...]]
```

Inherited from: `particula.data.measurement.Measurement`

Map compatible operation names to their required input names.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L334-L342)

### particula.data.DerivedMeasurement.filter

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

### particula.data.DerivedMeasurement.flag_summary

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

### particula.data.DerivedMeasurement.quality_summary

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

## particula.data.FieldContract

*class* · *dataclass*

```python
class FieldContract
```

Re-exported from: `particula.data.product`

Select a field by quantity, unit and optional coordinate requirements.

**Parameters**

- `quantity` (`str`) — Measured quantity, e.g. voltage or number_per_log10_diameter.
- `unit` (`str`) — Unit expected by the implementation.
- `field` (`str | None`) (default: `None`) — Optional explicit column if several channels match.
- `axes` (`tuple[str, ...]`) (default: `()`) — Ordered axis names for an array or spectrum. Empty for a scalar.
- `basis` (`str | None`) (default: `None`) — Required diameter convention, e.g. electrical_mobility.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L40-L96)

### particula.data.FieldContract.axes

*attribute* · *class attribute* · *instance attribute*

```python
axes: tuple[str, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L55-L55)

### particula.data.FieldContract.basis

*attribute* · *class attribute* · *instance attribute*

```python
basis: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L56-L56)

### particula.data.FieldContract.field

*attribute* · *class attribute* · *instance attribute*

```python
field: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L54-L54)

### particula.data.FieldContract.quantity

*attribute* · *instance attribute*

```python
quantity: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L52-L52)

### particula.data.FieldContract.unit

*attribute* · *instance attribute*

```python
unit: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L53-L53)

### particula.data.FieldContract.__init__

*method*

```python
def __init__(quantity: str, unit: str, field: str | None = None, axes: tuple[str, ...] = (), basis: str | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L0-L0)

### particula.data.FieldContract.__post_init__

*method*

```python
def __post_init__() -> None
```

Require enough information to interpret the measured values.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L58-L69)

### particula.data.FieldContract.resolve

*method*

```python
def resolve(fields: list[dict]) -> dict
```

Select exactly one compatible field by quantity and optional name.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/product.py#L71-L96)

## particula.data.Measurement

*class*

```python
class Measurement
```

Re-exported from: `particula.data.measurement`

Measurements from one source, with a row per accepted scan.

**Attributes**

- `lazy_frame` — Scan columns in profile output units, with UTC timestamps. The source digest and first physical line identify each scan.
- `lazy_issues` — Parse diagnostics with inclusive physical line spans.
- `manifest` — Import provenance, including the profile and source layouts.
- `grids` — Coordinate definitions keyed by the grid ID stored on each scan that contains spectral or array data.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L120-L342)

### particula.data.Measurement.grids

*attribute* · *instance attribute*

```python
grids = manifest['grids']
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L151-L151)

### particula.data.Measurement.lazy_frame

*attribute* · *instance attribute*

```python
lazy_frame = scans.with_columns(pl.lit(manifest['source_sha256']).alias('source_sha256'))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L146-L148)

### particula.data.Measurement.lazy_issues

*attribute* · *instance attribute*

```python
lazy_issues = issues
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L149-L149)

### particula.data.Measurement.manifest

*attribute* · *instance attribute*

```python
manifest = manifest
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L150-L150)

### particula.data.Measurement.frame

*property*

```python
frame: pl.DataFrame
```

Collect the selected scans in memory, including their source IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L195-L197)

### particula.data.Measurement.issues

*property*

```python
issues: pl.DataFrame
```

Collect source-located diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L200-L202)

### particula.data.Measurement.product_id

*property*

```python
product_id: str
```

Identify the source interpretation, deployment and selected scans.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L178-L192)

### particula.data.Measurement.__init__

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

### particula.data.Measurement._delimited_schema

*method*

```python
def _delimited_schema(manifest)
```

Derive the combined scan schema from the recorded file segments.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L163-L175)

### particula.data.Measurement._flag_column

*method*

```python
def _flag_column() -> str | None
```

Return the name of the scan-level flag column, if present.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L296-L304)

### particula.data.Measurement.available_operations

*method*

```python
def available_operations() -> dict[str, tuple[str, ...]]
```

Map compatible operation names to their required input names.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L334-L342)

### particula.data.Measurement.filter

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

### particula.data.Measurement.flag_summary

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

### particula.data.Measurement.quality_summary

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

## particula.data.MeasurementCollection

*class*

```python
class MeasurementCollection(Mapping[str, Measurement])
```

Bases: ``

Re-exported from: `particula.data.collection`

Named products from a campaign with independent clocks, grids and QC.

**Parameters**

- `members` (`Mapping[str, Measurement]`) — Unique logical instrument names mapped to measurements.
- `events` (`Sequence[CampaignEvent]`) (default: `()`) — Time-bounded annotations scoped to a member or one field.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L27-L254)

### particula.data.MeasurementCollection._bounds

*attribute* · *instance attribute*

```python
_bounds: tuple[datetime, datetime] | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L64-L64)

### particula.data.MeasurementCollection._members

*attribute* · *instance attribute*

```python
_members = dict(members)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L42-L42)

### particula.data.MeasurementCollection.events

*attribute* · *instance attribute*

```python
events = tuple(events)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L53-L53)

### particula.data.MeasurementCollection.__getitem__

*method*

```python
def __getitem__(key: str) -> Measurement
```

Return one typed member within the collection selection.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L74-L82)

### particula.data.MeasurementCollection.__init__

*method*

```python
def __init__(members: Mapping[str, Measurement], *, events: Sequence[CampaignEvent] = ()) -> None
```

Validate member names and event scopes without joining records.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L35-L64)

### particula.data.MeasurementCollection.__iter__

*method*

```python
def __iter__() -> Iterator[str]
```

Iterate over member names in insertion order.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L70-L72)

### particula.data.MeasurementCollection.__len__

*method*

```python
def __len__() -> int
```

Return the number of named products.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L66-L68)

### particula.data.MeasurementCollection.average

*method*

```python
def average(every: str | timedelta, origin: datetime, weighting: str, fields: dict[str, list[str]], exposure: dict[str, str] | None = None, exclude_events: Sequence[str] = (), exclude_flags: dict[str, list[str]] | None = None, exclude_repaired: bool = False) -> WindowComparison
```

Aggregate each selected field on one origin-anchored UTC grid.

With verified exposure, each field's ``.coverage`` is its
``.exposure_s`` divided by the window duration inside the selection,
in seconds. A partial edge window can therefore have coverage 1.0.
For a fully sampled 24-hour window, require 86,400 seconds of
exposure.

**Parameters**

- `every` (`str | timedelta`) — Fixed window width, e.g. '1m'.
- `origin` (`datetime`) — Offset-aware instant anchoring window boundaries.
- `weighting` (`str`) — 'sample' for equal-weight means or 'exposure' for verified interval overlap. Actual counts sum under 'sample'.
- `fields` (`dict[str, list[str]]`) — Per-member scalar or common-grid spectrum field names.
- `exposure` (`dict[str, str] | None`) (default: `None`) — Verified duration in seconds per member, starting at the scan timestamp. Nominal scan or retrace times are insufficient.
- `exclude_events` (`Sequence[str]`) (default: `()`) — One event kind or a sequence of kinds to omit within their field or member scope.
- `exclude_flags` (`dict[str, list[str]] | None`) (default: `None`) — Vendor or derived flags to omit by member.
- `exclude_repaired` (`bool`) (default: `False`) — Omit reconstructed records if true.

**Returns**

- (`WindowComparison`) — A comparison with aggregation provenance and a lazy aligned table.
- (`WindowComparison`) — Empty scalar windows have zero contributors and a null value.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L95-L150)

### particula.data.MeasurementCollection.match_nearest

*method*

```python
def match_nearest(left: str, right: str, *, tolerance: str | timedelta) -> pl.LazyFrame
```

Match to the nearest right timestamp within an explicit tolerance.

**Returns**

- (`pl.LazyFrame`) — All left observations with qualified columns, nullable right
- (`pl.LazyFrame`) — observations and signed right-minus-left offset in nanoseconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L152-L196)

### particula.data.MeasurementCollection.open

*method* · *classmethod*

```python
def open(destination: str | PathLike[str]) -> Self
```

Reopen a relocated campaign and verify each referenced member ID.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L225-L254)

### particula.data.MeasurementCollection.save

*method*

```python
def save(destination: str | PathLike[str]) -> None
```

Save the campaign and its members atomically under one root.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L198-L223)

### particula.data.MeasurementCollection.select_time

*method*

```python
def select_time(start: datetime | str, stop: datetime | str) -> Self
```

Select a half-open interval using timezone-aware bounds.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L84-L93)

## particula.data.MeasurementProcess

*class* · *dataclass*

```python
class MeasurementProcess
```

Re-exported from: `particula.data.process`

A versioned Polars operation over physically declared inputs.

**Parameters**

- `operation` (`str`) — Package-qualified operation ID.
- `version` (`str`) — Implementation version used to replay recipes.
- `inputs` (`dict[str, FieldContract]`) — Ordered roles with scalar quantity and required unit. Double underscores in scan IDs separate nested roles and are reserved. The first role supplies the output clock for exact-time alignment.
- `output` (`FieldContract`) — Result quantity and unit.
- `output_field` (`str`) — Column name for the computed values.
- `implementation` (`Callable[..., pl.Expr]`) — Trusted callable receiving named input expressions, calibrated coefficient expressions and validated parameters.
- `coefficient_units` (`dict[str, str]`) (default: `dict()`) — Required units of effective-dated calibration coefficients on the first role's deployment.
- `parameter_schema` (`dict`) (default: `lambda : {'type': 'object', 'additionalProperties': False}()`) — JSON Schema for ordinary operation parameters.
- `mode` (`str`) (default: `'elementwise'`) — Elementwise, ordered (e.g. rolling), or whole-record evaluation.
- `positive_inputs` (`tuple[str, ...]`) (default: `()`) — Roles requiring values strictly greater than zero. For array roles, a missing or nonpositive channel masks the entire input array for that scan before calling the implementation.
- `same_volume_basis` (`bool`) (default: `False`) — Require a common inlet and declared volume basis. Input deployments with known sites must also agree on the site.
- `history_parameters` (`tuple[str, str] | None`) (default: `None`) — Names of the trailing sample count and maximum clock gap (seconds) for an ordered process.
- `correction` (`str | None`) (default: `None`) — Optional correction identifier, also checked against vendor preamble records before applying it.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L185-L605)

### particula.data.MeasurementProcess.coefficient_units

*attribute* · *class attribute* · *instance attribute*

```python
coefficient_units: dict[str, str] = field(default_factory=dict)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L220-L220)

### particula.data.MeasurementProcess.correction

*attribute* · *class attribute* · *instance attribute*

```python
correction: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L231-L231)

### particula.data.MeasurementProcess.history_parameters

*attribute* · *class attribute* · *instance attribute*

```python
history_parameters: tuple[str, str] | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L230-L230)

### particula.data.MeasurementProcess.implementation

*attribute* · *instance attribute*

```python
implementation: Callable[..., pl.Expr]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L219-L219)

### particula.data.MeasurementProcess.inputs

*attribute* · *instance attribute*

```python
inputs: dict[str, FieldContract]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L216-L216)

### particula.data.MeasurementProcess.mode

*attribute* · *class attribute* · *instance attribute*

```python
mode: str = 'elementwise'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L227-L227)

### particula.data.MeasurementProcess.operation

*attribute* · *instance attribute*

```python
operation: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L214-L214)

### particula.data.MeasurementProcess.output

*attribute* · *instance attribute*

```python
output: FieldContract
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L217-L217)

### particula.data.MeasurementProcess.output_field

*attribute* · *instance attribute*

```python
output_field: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L218-L218)

### particula.data.MeasurementProcess.parameter_schema

*attribute* · *class attribute* · *instance attribute*

```python
parameter_schema: dict = field(default_factory=lambda : {'type': 'object', 'additionalProperties': False})
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L221-L226)

### particula.data.MeasurementProcess.parameters

*attribute* · *class attribute* · *instance attribute*

```python
parameters: dict = field(default_factory=dict)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L232-L232)

### particula.data.MeasurementProcess.positive_inputs

*attribute* · *class attribute* · *instance attribute*

```python
positive_inputs: tuple[str, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L228-L228)

### particula.data.MeasurementProcess.same_volume_basis

*attribute* · *class attribute* · *instance attribute*

```python
same_volume_basis: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L229-L229)

### particula.data.MeasurementProcess.version

*attribute* · *instance attribute*

```python
version: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L215-L215)

### particula.data.MeasurementProcess.__init__

*method*

```python
def __init__(operation: str, version: str, inputs: dict[str, FieldContract], output: FieldContract, output_field: str, implementation: Callable[..., pl.Expr], coefficient_units: dict[str, str] = dict(), parameter_schema: dict = lambda : {'type': 'object', 'additionalProperties': False}(), mode: str = 'elementwise', positive_inputs: tuple[str, ...] = (), same_volume_basis: bool = False, history_parameters: tuple[str, str] | None = None, correction: str | None = None, parameters: dict = dict()) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L0-L0)

### particula.data.MeasurementProcess.__post_init__

*method*

```python
def __post_init__() -> None
```

Reject incomplete contracts before they can enter a registry.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L234-L272)

### particula.data.MeasurementProcess._arguments

*method*

```python
def _arguments() -> tuple[dict, str | None]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L301-L334)

### particula.data.MeasurementProcess._calibrations

*method*

```python
def _calibrations(selector: str, deployment: dict) -> tuple[dict, pl.Expr, list]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L564-L605)

### particula.data.MeasurementProcess._check_compatibility

*method*

```python
def _check_compatibility(products: dict[str, Measurement], parents: dict) -> None
```

Check selected coordinates, conditions and previous corrections.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L535-L562)

### particula.data.MeasurementProcess.bind

*method*

```python
def bind(output: str, **inputs: str) -> Recipe
```

Bind role and result aliases for ordered Python composition.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L336-L340)

### particula.data.MeasurementProcess.configure

*method*

```python
def configure(**parameters: object) -> MeasurementProcess
```

Validate parameters and select a calibration reference or group.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L295-L299)

### particula.data.MeasurementProcess.describe

*method*

```python
def describe() -> dict
```

Return an independently editable description for recipe authors.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L274-L293)

### particula.data.MeasurementProcess.execute

*method*

```python
def execute(**inputs: Measurement | InstrumentProducts) -> DerivedMeasurement
```

Compute a value-added product on the first input's UTC clock.

**Parameters**

- `**inputs` (`Measurement | InstrumentProducts`) (default: `{}`) — Measurements keyed by the operation's named roles.

**Returns**

- (`DerivedMeasurement`) — Lazy product retaining unmatched rows, QC, calibration references
- (`DerivedMeasurement`) — and scan identifiers of the contributing measurements.

**Raises**

- `ValueError` — Roles, units, deployment, clock or calibration fail
the operation contract.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L342-L533)

## particula.data.MeasurementReader

*class*

```python
class MeasurementReader
```

Re-exported from: `particula.data.reader`

Read one source in batches while tracking layouts and diagnostics.

**Attributes**

- `manifest` (`dict | None`) — Import provenance, including the source digest, grids and scan count. Available only after batches() reaches end of file.
- `segment` — Zero-based source layout index for the current batch.
- `issue_counts` (`Counter[str]`) — Number of diagnostics emitted per code during decoding.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/reader.py#L347-L540)

### particula.data.MeasurementReader.count

*attribute* · *instance attribute*

```python
count = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/reader.py#L390-L390)

### particula.data.MeasurementReader.issue_counts

*attribute* · *instance attribute*

```python
issue_counts: Counter[str] = Counter()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/reader.py#L389-L389)

### particula.data.MeasurementReader.manifest

*attribute* · *instance attribute*

```python
manifest: dict | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/reader.py#L391-L391)

### particula.data.MeasurementReader.profile

*attribute* · *instance attribute*

```python
profile = load_profile(profile)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/reader.py#L384-L384)

### particula.data.MeasurementReader.segment

*attribute* · *instance attribute*

```python
segment = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/reader.py#L392-L392)

### particula.data.MeasurementReader.source

*attribute* · *instance attribute*

```python
source = Path(source)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/reader.py#L383-L383)

### particula.data.MeasurementReader.__init__

*method*

```python
def __init__(source: str | os.PathLike[str], profile: ProfileSource, *, input_chunk_bytes: int = 2 ** 20, batch_scans: int = 32768, batch_bytes: int = 2 ** 23, max_record_bytes: int = 2 ** 22) -> None
```

Configure the source and batching limits.

**Parameters**

- `source` (`str | os.PathLike[str]`) — Path to the delimited instrument export.
- `profile` (`ProfileSource`) — Built-in ID, mapping, or path to a JSON or YAML profile.
- `input_chunk_bytes` (`int`) (default: `2 ** 20`) — Maximum bytes requested per raw input read.
- `batch_scans` (`int`) (default: `32768`) — Target maximum scan rows per emitted batch.
- `batch_bytes` (`int`) (default: `2 ** 23`) — Target working size of a batch in bytes. A single record and its diagnostics can exceed this target.
- `max_record_bytes` (`int`) (default: `2 ** 22`) — Maximum raw bytes in one logical record, including embedded newlines and any repaired fragments.

**Raises**

- `ValueError` — A limit is not a positive integer.
- `ProfileError` — The profile cannot be loaded or validated.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/reader.py#L357-L392)

### particula.data.MeasurementReader._decoded

*method*

```python
def _decoded(records, binding)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/reader.py#L471-L520)

### particula.data.MeasurementReader._issue

*method*

```python
def _issue(code, start, end, message)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/reader.py#L533-L540)

### particula.data.MeasurementReader._missing

*method*

```python
def _missing(row, binding, start, end)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/reader.py#L522-L531)

### particula.data.MeasurementReader.batches

*method*

```python
def batches() -> Iterator[tuple[pl.DataFrame, pl.DataFrame]]
```

Read scans in source order and finalize the manifest at end of file.

**Yields**

- (`pl.DataFrame`) — Pairs of scan and diagnostic frames for one source layout.
- (`pl.DataFrame`) — Either frame may be empty. Scan times are UTC nanoseconds, and
- (`tuple[pl.DataFrame, pl.DataFrame]`) — source spans use inclusive, one-based physical line numbers.

**Raises**

- `ProfileError` — A layout or record fails the profile's input rules.
- `ValueError` — The source size or modification time changes during
import.
- `OSError` — The source cannot be opened or read.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/reader.py#L394-L469)

## particula.data.MobilityNumberSpectrum

*class*

```python
class MobilityNumberSpectrum(NumberSizeSpectrum)
```

Bases: `particula.data.measurement.NumberSizeSpectrum`

Re-exported from: `particula.data.measurement`

Number per log10 electrical-mobility diameter.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L446-L449)

### particula.data.MobilityNumberSpectrum.diameter_basis

*attribute* · *class attribute* · *instance attribute*

```python
diameter_basis = 'electrical_mobility'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L449-L449)

### particula.data.MobilityNumberSpectrum.grids

*attribute* · *instance attribute*

```python
grids = manifest['grids']
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L151-L151)

### particula.data.MobilityNumberSpectrum.lazy_frame

*attribute* · *instance attribute*

```python
lazy_frame = scans.with_columns(pl.lit(manifest['source_sha256']).alias('source_sha256'))
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L146-L148)

### particula.data.MobilityNumberSpectrum.lazy_issues

*attribute* · *instance attribute*

```python
lazy_issues = issues
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L149-L149)

### particula.data.MobilityNumberSpectrum.manifest

*attribute* · *instance attribute*

```python
manifest = manifest
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L150-L150)

### particula.data.MobilityNumberSpectrum.frame

*property*

```python
frame: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect the selected scans in memory, including their source IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L195-L197)

### particula.data.MobilityNumberSpectrum.issues

*property*

```python
issues: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect source-located diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L200-L202)

### particula.data.MobilityNumberSpectrum.product_id

*property*

```python
product_id: str
```

Inherited from: `particula.data.measurement.Measurement`

Identify the source interpretation, deployment and selected scans.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L178-L192)

### particula.data.MobilityNumberSpectrum.__init__

*method*

```python
def __init__(scans: pl.LazyFrame, issues: pl.LazyFrame, manifest: dict) -> None
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Require a number-per-decade spectrum on a compatible grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L374-L390)

### particula.data.MobilityNumberSpectrum._per_bin

*method*

```python
def _per_bin() -> pl.Expr
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Integrate dN/dlog10(D) over each bin using its grid width.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L411-L426)

### particula.data.MobilityNumberSpectrum.available_operations

*method*

```python
def available_operations() -> dict[str, tuple[str, ...]]
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Report the spectrum integral.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L437-L443)

### particula.data.MobilityNumberSpectrum.bin_number_concentration

*method*

```python
def bin_number_concentration() -> pl.LazyFrame
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Return number concentration per measured bin, retaining nulls.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L428-L435)

### particula.data.MobilityNumberSpectrum.integrated_number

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

### particula.data.MobilityNumberSpectrum._delimited_schema

*method*

```python
def _delimited_schema(manifest)
```

Inherited from: `particula.data.measurement.Measurement`

Derive the combined scan schema from the recorded file segments.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L163-L175)

### particula.data.MobilityNumberSpectrum._flag_column

*method*

```python
def _flag_column() -> str | None
```

Inherited from: `particula.data.measurement.Measurement`

Return the name of the scan-level flag column, if present.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L296-L304)

### particula.data.MobilityNumberSpectrum.filter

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

### particula.data.MobilityNumberSpectrum.flag_summary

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

### particula.data.MobilityNumberSpectrum.quality_summary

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

## particula.data.NumberSizeSpectrum

*class*

```python
class NumberSizeSpectrum(Measurement)
```

Bases: `particula.data.measurement.Measurement`

Re-exported from: `particula.data.measurement`

Number per log10 diameter on an explicit physical diameter basis.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L369-L443)

### particula.data.NumberSizeSpectrum.diameter_basis

*attribute* · *class attribute* · *instance attribute*

```python
diameter_basis: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L372-L372)

### particula.data.NumberSizeSpectrum.grids

*attribute* · *instance attribute*

```python
grids = manifest['grids']
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L151-L151)

### particula.data.NumberSizeSpectrum.lazy_frame

*attribute* · *instance attribute*

```python
lazy_frame = scans.with_columns(pl.lit(manifest['source_sha256']).alias('source_sha256'))
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L146-L148)

### particula.data.NumberSizeSpectrum.lazy_issues

*attribute* · *instance attribute*

```python
lazy_issues = issues
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L149-L149)

### particula.data.NumberSizeSpectrum.manifest

*attribute* · *instance attribute*

```python
manifest = manifest
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L150-L150)

### particula.data.NumberSizeSpectrum.frame

*property*

```python
frame: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect the selected scans in memory, including their source IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L195-L197)

### particula.data.NumberSizeSpectrum.issues

*property*

```python
issues: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect source-located diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L200-L202)

### particula.data.NumberSizeSpectrum.product_id

*property*

```python
product_id: str
```

Inherited from: `particula.data.measurement.Measurement`

Identify the source interpretation, deployment and selected scans.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L178-L192)

### particula.data.NumberSizeSpectrum.__init__

*method*

```python
def __init__(scans: pl.LazyFrame, issues: pl.LazyFrame, manifest: dict) -> None
```

Require a number-per-decade spectrum on a compatible grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L374-L390)

### particula.data.NumberSizeSpectrum._per_bin

*method*

```python
def _per_bin() -> pl.Expr
```

Integrate dN/dlog10(D) over each bin using its grid width.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L411-L426)

### particula.data.NumberSizeSpectrum.available_operations

*method*

```python
def available_operations() -> dict[str, tuple[str, ...]]
```

Report the spectrum integral.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L437-L443)

### particula.data.NumberSizeSpectrum.bin_number_concentration

*method*

```python
def bin_number_concentration() -> pl.LazyFrame
```

Return number concentration per measured bin, retaining nulls.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L428-L435)

### particula.data.NumberSizeSpectrum.integrated_number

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

### particula.data.NumberSizeSpectrum._delimited_schema

*method*

```python
def _delimited_schema(manifest)
```

Inherited from: `particula.data.measurement.Measurement`

Derive the combined scan schema from the recorded file segments.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L163-L175)

### particula.data.NumberSizeSpectrum._flag_column

*method*

```python
def _flag_column() -> str | None
```

Inherited from: `particula.data.measurement.Measurement`

Return the name of the scan-level flag column, if present.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L296-L304)

### particula.data.NumberSizeSpectrum.filter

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

### particula.data.NumberSizeSpectrum.flag_summary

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

### particula.data.NumberSizeSpectrum.quality_summary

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

## particula.data.OperationRegistry

*class*

```python
class OperationRegistry
```

Re-exported from: `particula.data.registry`

Select versioned process strategies and trusted user readers by name.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/registry.py#L32-L158)

### particula.data.OperationRegistry._batch_readers

*attribute* · *instance attribute*

```python
_batch_readers: dict[str, Callable[..., BatchReader]] = {'delimited': MeasurementReader}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/registry.py#L39-L41)

### particula.data.OperationRegistry._processes

*attribute* · *instance attribute*

```python
_processes: dict[tuple[str, str], MeasurementProcess] = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/registry.py#L37-L37)

### particula.data.OperationRegistry._readers

*attribute* · *instance attribute*

```python
_readers: dict[str, Callable] = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/registry.py#L38-L38)

### particula.data.OperationRegistry.__init__

*method*

```python
def __init__() -> None
```

Register the particle concentration and causal voltage mean.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/registry.py#L35-L80)

### particula.data.OperationRegistry.available_operations

*method*

```python
def available_operations(product: Measurement) -> dict[str, dict]
```

List compatible and required roles for each operation.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/registry.py#L103-L120)

### particula.data.OperationRegistry.batch_reader

*method*

```python
def batch_reader(name: str) -> Callable[..., BatchReader]
```

Return the batch strategy for use with import_to_parquet.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/registry.py#L141-L145)

### particula.data.OperationRegistry.describe

*method*

```python
def describe() -> list[dict]
```

Describe registered operations, units and parameter schemas.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/registry.py#L99-L101)

### particula.data.OperationRegistry.reader

*method*

```python
def reader(name: str) -> Callable
```

Resolve a built-in or caller-installed reader strategy.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/registry.py#L147-L158)

### particula.data.OperationRegistry.register

*method*

```python
def register(process: MeasurementProcess) -> None
```

Register one implementation for a qualified ID and version.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/registry.py#L82-L87)

### particula.data.OperationRegistry.register_batch_reader

*method*

```python
def register_batch_reader(name: str, factory: Callable[..., BatchReader]) -> None
```

Register a batch strategy for both memory and disk imports.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/registry.py#L130-L139)

### particula.data.OperationRegistry.register_reader

*method*

```python
def register_reader(name: str, reader: Callable) -> None
```

Register a callable accepting source, profile and reader limits.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/registry.py#L122-L128)

### particula.data.OperationRegistry.resolve

*method*

```python
def resolve(operation: str, version: str) -> MeasurementProcess
```

Resolve a versioned operation or report the registered choices.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/registry.py#L89-L97)

## particula.data.OpticalNumberSpectrum

*class*

```python
class OpticalNumberSpectrum(NumberSizeSpectrum)
```

Bases: `particula.data.measurement.NumberSizeSpectrum`

Re-exported from: `particula.data.measurement`

Number per log10 optical-equivalent diameter.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L458-L461)

### particula.data.OpticalNumberSpectrum.diameter_basis

*attribute* · *class attribute* · *instance attribute*

```python
diameter_basis = 'optical'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L461-L461)

### particula.data.OpticalNumberSpectrum.grids

*attribute* · *instance attribute*

```python
grids = manifest['grids']
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L151-L151)

### particula.data.OpticalNumberSpectrum.lazy_frame

*attribute* · *instance attribute*

```python
lazy_frame = scans.with_columns(pl.lit(manifest['source_sha256']).alias('source_sha256'))
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L146-L148)

### particula.data.OpticalNumberSpectrum.lazy_issues

*attribute* · *instance attribute*

```python
lazy_issues = issues
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L149-L149)

### particula.data.OpticalNumberSpectrum.manifest

*attribute* · *instance attribute*

```python
manifest = manifest
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L150-L150)

### particula.data.OpticalNumberSpectrum.frame

*property*

```python
frame: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect the selected scans in memory, including their source IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L195-L197)

### particula.data.OpticalNumberSpectrum.issues

*property*

```python
issues: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect source-located diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L200-L202)

### particula.data.OpticalNumberSpectrum.product_id

*property*

```python
product_id: str
```

Inherited from: `particula.data.measurement.Measurement`

Identify the source interpretation, deployment and selected scans.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L178-L192)

### particula.data.OpticalNumberSpectrum.__init__

*method*

```python
def __init__(scans: pl.LazyFrame, issues: pl.LazyFrame, manifest: dict) -> None
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Require a number-per-decade spectrum on a compatible grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L374-L390)

### particula.data.OpticalNumberSpectrum._per_bin

*method*

```python
def _per_bin() -> pl.Expr
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Integrate dN/dlog10(D) over each bin using its grid width.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L411-L426)

### particula.data.OpticalNumberSpectrum.available_operations

*method*

```python
def available_operations() -> dict[str, tuple[str, ...]]
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Report the spectrum integral.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L437-L443)

### particula.data.OpticalNumberSpectrum.bin_number_concentration

*method*

```python
def bin_number_concentration() -> pl.LazyFrame
```

Inherited from: `particula.data.measurement.NumberSizeSpectrum`

Return number concentration per measured bin, retaining nulls.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L428-L435)

### particula.data.OpticalNumberSpectrum.integrated_number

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

### particula.data.OpticalNumberSpectrum._delimited_schema

*method*

```python
def _delimited_schema(manifest)
```

Inherited from: `particula.data.measurement.Measurement`

Derive the combined scan schema from the recorded file segments.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L163-L175)

### particula.data.OpticalNumberSpectrum._flag_column

*method*

```python
def _flag_column() -> str | None
```

Inherited from: `particula.data.measurement.Measurement`

Return the name of the scan-level flag column, if present.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L296-L304)

### particula.data.OpticalNumberSpectrum.filter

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

### particula.data.OpticalNumberSpectrum.flag_summary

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

### particula.data.OpticalNumberSpectrum.quality_summary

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

## particula.data.ParticleCountRate

*class*

```python
class ParticleCountRate(Measurement)
```

Bases: `particula.data.measurement.Measurement`

Re-exported from: `particula.data.measurement`

A measurement containing detector count rate in declared units.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L345-L366)

### particula.data.ParticleCountRate.grids

*attribute* · *instance attribute*

```python
grids = manifest['grids']
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L151-L151)

### particula.data.ParticleCountRate.lazy_frame

*attribute* · *instance attribute*

```python
lazy_frame = scans.with_columns(pl.lit(manifest['source_sha256']).alias('source_sha256'))
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L146-L148)

### particula.data.ParticleCountRate.lazy_issues

*attribute* · *instance attribute*

```python
lazy_issues = issues
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L149-L149)

### particula.data.ParticleCountRate.manifest

*attribute* · *instance attribute*

```python
manifest = manifest
```

Inherited from: `particula.data.measurement.Measurement`

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L150-L150)

### particula.data.ParticleCountRate.frame

*property*

```python
frame: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect the selected scans in memory, including their source IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L195-L197)

### particula.data.ParticleCountRate.issues

*property*

```python
issues: pl.DataFrame
```

Inherited from: `particula.data.measurement.Measurement`

Collect source-located diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L200-L202)

### particula.data.ParticleCountRate.product_id

*property*

```python
product_id: str
```

Inherited from: `particula.data.measurement.Measurement`

Identify the source interpretation, deployment and selected scans.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L178-L192)

### particula.data.ParticleCountRate.__init__

*method*

```python
def __init__(scans: pl.LazyFrame, issues: pl.LazyFrame, manifest: dict) -> None
```

Require a profile that declares a detector count-rate field.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L348-L359)

### particula.data.ParticleCountRate.available_operations

*method*

```python
def available_operations() -> dict[str, tuple[str, ...]]
```

Include sample flow as a prerequisite for number concentration.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L361-L366)

### particula.data.ParticleCountRate._delimited_schema

*method*

```python
def _delimited_schema(manifest)
```

Inherited from: `particula.data.measurement.Measurement`

Derive the combined scan schema from the recorded file segments.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L163-L175)

### particula.data.ParticleCountRate._flag_column

*method*

```python
def _flag_column() -> str | None
```

Inherited from: `particula.data.measurement.Measurement`

Return the name of the scan-level flag column, if present.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/measurement.py#L296-L304)

### particula.data.ParticleCountRate.filter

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

### particula.data.ParticleCountRate.flag_summary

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

### particula.data.ParticleCountRate.quality_summary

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

## particula.data.ProfileError

*class*

```python
class ProfileError(ValueError)
```

Bases: `ValueError`

Re-exported from: `particula.data.profile`

A machine-readable diagnostic for a profile or its source binding.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/profile.py#L34-L67)

### particula.data.ProfileError.code

*attribute* · *instance attribute*

```python
code = code
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/profile.py#L64-L64)

### particula.data.ProfileError.expected

*attribute* · *instance attribute*

```python
expected = expected
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/profile.py#L61-L61)

### particula.data.ProfileError.message

*attribute* · *instance attribute*

```python
message = message
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/profile.py#L66-L66)

### particula.data.ProfileError.observed

*attribute* · *instance attribute*

```python
observed = observed
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/profile.py#L60-L60)

### particula.data.ProfileError.path

*attribute* · *instance attribute*

```python
path = path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/profile.py#L65-L65)

### particula.data.ProfileError.severity

*attribute* · *instance attribute*

```python
severity = 'error'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/profile.py#L59-L59)

### particula.data.ProfileError.source_line_end

*attribute* · *instance attribute*

```python
source_line_end = source_line_end
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/profile.py#L63-L63)

### particula.data.ProfileError.source_line_start

*attribute* · *instance attribute*

```python
source_line_start = source_line_start
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/profile.py#L62-L62)

### particula.data.ProfileError.__init__

*method*

```python
def __init__(code: str, path: str, message: str, *, observed: object = None, expected: object = None, source_line_start: int | None = None, source_line_end: int | None = None) -> None
```

Describe a profile error and its location.

**Parameters**

- `code` (`str`) — Machine-readable diagnostic identifier.
- `path` (`str`) — JSON Pointer within the profile, or empty for its root.
- `message` (`str`) — Human-readable explanation.
- `observed` (`object`) (default: `None`) — Value that failed validation, when available.
- `expected` (`object`) (default: `None`) — Constraint or expected value, when available.
- `source_line_start` (`int | None`) (default: `None`) — First physical source line, counted from one.
- `source_line_end` (`int | None`) (default: `None`) — Last physical source line, inclusive.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/profile.py#L37-L67)

## particula.data.Recipe

*class* · *dataclass*

```python
class Recipe
```

Re-exported from: `particula.data.recipe`

Ordered, explicitly bound operations for Python composition.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L24-L73)

### particula.data.Recipe.processes

*attribute* · *instance attribute*

```python
processes: tuple[MeasurementProcess, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L29-L29)

### particula.data.Recipe.steps

*attribute* · *instance attribute*

```python
steps: tuple[dict, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L28-L28)

### particula.data.Recipe.__init__

*method*

```python
def __init__(steps: tuple[dict, ...], processes: tuple[MeasurementProcess, ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L0-L0)

### particula.data.Recipe.__or__

*method*

```python
def __or__(other: Recipe) -> Recipe
```

Compose ordered steps with explicit input roles.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L49-L53)

### particula.data.Recipe.describe

*method*

```python
def describe() -> dict
```

Return an independently editable prescription for JSON or YAML.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L55-L61)

### particula.data.Recipe.execute

*method*

```python
def execute(inputs: Mapping[str, Measurement], destination: str | PathLike[str] | None = None, batch_scans: int = 65536) -> DerivedMeasurement
```

Validate and execute the sequence and optionally publish it.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L63-L73)

### particula.data.Recipe.from_process

*method* · *classmethod*

```python
def from_process(process: MeasurementProcess, inputs: dict[str, str], output: str) -> Recipe
```

Create a single step with named input and output aliases.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L31-L47)

## particula.data.WindowComparison

*class*

```python
class WindowComparison
```

Re-exported from: `particula.data.windows`

Member summaries on one common UTC grid, with aggregation provenance.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L108-L170)

### particula.data.WindowComparison._frame

*attribute* · *instance attribute*

```python
_frame = frame
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L113-L113)

### particula.data.WindowComparison.manifest

*attribute* · *instance attribute*

```python
manifest = deepcopy(metadata)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L114-L114)

### particula.data.WindowComparison.__getitem__

*method*

```python
def __getitem__(member: str) -> pl.LazyFrame
```

Select the window key and all summaries for one campaign member.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L122-L128)

### particula.data.WindowComparison.__init__

*method*

```python
def __init__(frame: pl.LazyFrame, metadata: dict) -> None
```

Bind the aligned query to its units and analysis policy.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L111-L114)

### particula.data.WindowComparison.align_windows

*method*

```python
def align_windows(how: str = 'grid') -> pl.LazyFrame
```

Return the full grid, including empty windows, for lazy analysis.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L116-L120)

### particula.data.WindowComparison.open

*method* · *classmethod*

```python
def open(destination: str | PathLike[str]) -> WindowComparison
```

Restore a window comparison and verify its aggregation provenance.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L144-L170)

### particula.data.WindowComparison.save

*method*

```python
def save(destination: str | PathLike[str]) -> None
```

Write the comparison with its units, parents and window policy.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L130-L142)

## particula.data.correct_clock

*function*

```python
def correct_clock(product: Measurement, *, offset_seconds: float, start: datetime | str, stop: datetime | str, source: str) -> Measurement
```

Re-exported from: `particula.data.clock`

Add a signed clock offset to reported timestamps in a half-open interval.

**Parameters**

- `product` (`Measurement`) — Source measurements whose clock was compared to a reference.
- `offset_seconds` (`float`) — Seconds to add to the reported time to obtain UTC.
- `start` (`datetime | str`) — Inclusive lower bound on the originally reported clock.
- `stop` (`datetime | str`) — Exclusive upper bound on the originally reported clock.
- `source` (`str`) — Reference observation or clock-comparison record. An inlet residence time is a separate physical quantity.

**Returns**

- (`Measurement`) — A typed product with corrected time_utc and original reported_time_utc.
- (`Measurement`) — Scan identity and acquisition durations remain tied to the source.

**Raises**

- `ValueError` — The interval overlaps an existing clock correction, the
anchor's correction history is incomplete, or the offset cannot
be expressed as whole nanoseconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/clock.py#L28-L98)

## particula.data.describe_profile

*function*

```python
def describe_profile(profile: ProfileSource | None = None) -> dict
```

Re-exported from: `particula.data.profile`

Describe the profile format or resolve a particular profile.

**Parameters**

- `profile` (`ProfileSource | None`) (default: `None`) — Built-in ID, mapping, or path to a JSON or YAML file. Omit to retrieve the installed JSON Schema.

**Returns**

- (`dict`) — A fresh dictionary containing the schema or the validated profile,
- (`dict`) — including its declared quantities, units and clock interpretation.

**Raises**

- `ProfileError` — The supplied profile cannot be loaded or validated.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/profile.py#L127-L143)

## particula.data.describe_recipe

*function*

```python
def describe_recipe() -> dict
```

Re-exported from: `particula.data.recipe`

Return the installed processing recipe schema for offline validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L19-L21)

## particula.data.import_to_parquet

*function*

```python
def import_to_parquet(source: str | os.PathLike[str], destination: str | os.PathLike[str], *, profile: ProfileSource, reader_factory: Callable[..., BatchReader] = MeasurementReader, **limits: int) -> Measurement
```

Re-exported from: `particula.data.storage`

Write bounded Parquet parts and atomically publish a completed import.

**Parameters**

- `source` (`str | os.PathLike[str]`) — Path to a delimited instrument export.
- `destination` (`str | os.PathLike[str]`) — Directory to publish after all parts have been written.
- `profile` (`ProfileSource`) — Built-in ID, mapping, or path to a JSON or YAML profile.
- `reader_factory` (`Callable[..., BatchReader]`) (default: `MeasurementReader`) — Trusted strategy constructing a new batch reader.
- `**limits` (`int`) (default: `{}`) — Optional MeasurementReader chunk, record and batch limits.

**Returns**

- (`Measurement`) — Disk-backed measurement with lazy scans and source diagnostics.
- (`Measurement`) — An existing raw import is reused when the source digest, profile
- (`Measurement`) — digest and parser version match.

**Raises**

- `FileExistsError` — The destination holds a saved snapshot, an incomplete
import or a different dataset.
- `ProfileError` — The profile or source violates the input rules.
- `ValueError` — A reader limit is invalid or the source changes during
import.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/storage.py#L124-L204)

## particula.data.inspect_source

*function*

```python
def inspect_source(source: str | os.PathLike[str], profile: ProfileSource) -> dict
```

Re-exported from: `particula.data.reader`

Inspect the preamble, header and first observation in a delimited export.

**Parameters**

- `source` (`str | os.PathLike[str]`) — Path to the instrument export.
- `profile` (`ProfileSource`) — Built-in ID, mapping, or path to a JSON or YAML profile.

**Returns**

- (`dict`) — Encoding, header, preamble and coordinate grids for the first layout.
- (`dict`) — The clock example contains raw tokens and its starting physical line.
- (`dict`) — Both are null when the layout has no following record.

**Raises**

- `ProfileError` — The profile or source layout fails validation.
- `OSError` — The source cannot be opened or read.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/reader.py#L208-L247)

## particula.data.migrate_settings

*function*

```python
def migrate_settings(settings: dict, *, fields: dict | None = None, on_bad_record: str | None = None) -> Migration
```

Re-exported from: `particula.data.migration`

Translate a beta 1D or AIM 2D settings mapping.

**Parameters**

- `settings` (`dict`) — Beta scalar or sizer stream settings, including its clock, column selectors and source discovery rules.
- `fields` (`dict | None`) (default: `None`) — Scalar field definitions keyed by legacy output label. Supply the quantity, source unit and output unit for unfamiliar channels.
- `on_bad_record` (`str | None`) (default: `None`) — Profile policy for malformed rows. An explicit choice is required to replace legacy character and length filters.

**Returns**

- (`Migration`) — Candidate profile, original settings and diagnostics for unresolved
- (`Migration`) — choices. Call resolved_profile() before using the result for import.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/migration.py#L185-L247)

## particula.data.open_measurement

*function*

```python
def open_measurement(destination: str | os.PathLike[str]) -> Measurement
```

Re-exported from: `particula.data.storage`

Open a completed Parquet measurement for lazy analysis.

**Parameters**

- `destination` (`str | os.PathLike[str]`) — Dataset directory created by import_to_parquet or save_measurement.

**Returns**

- (`Measurement`) — Measurement with lazy scans and diagnostics, validated profile units
- (`Measurement`) — and coordinates from the stored manifest.

**Raises**

- `OSError` — The manifest cannot be opened or read.
- `ValueError` — The format, profile or grid digests, part inventory, or
scan layout fails validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/storage.py#L55-L77)

## particula.data.read_measurement

*function*

```python
def read_measurement(source: str | os.PathLike[str], *, profile: ProfileSource, reader_factory: Callable[..., BatchReader] = MeasurementReader, **limits: int) -> Measurement
```

Re-exported from: `particula.data.storage`

Read a single instrument export into memory.

**Parameters**

- `source` (`str | os.PathLike[str]`) — Path to the delimited export.
- `profile` (`ProfileSource`) — Built-in ID, mapping, or path to a JSON or YAML profile.
- `reader_factory` (`Callable[..., BatchReader]`) (default: `MeasurementReader`) — Trusted strategy constructing a new batch reader.
- `**limits` (`int`) (default: `{}`) — Optional MeasurementReader chunk, record and batch limits.

**Returns**

- (`Measurement`) — Measurement selected from the profile's quantities and coordinate
- (`Measurement`) — basis. Scans use the declared output units and include UTC timestamps.

**Raises**

- `ProfileError` — The profile or source violates the input rules.
- `ValueError` — A reader limit is invalid or the source changes during
import.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/storage.py#L22-L52)

## particula.data.run_recipe

*function*

```python
def run_recipe(recipe: ProfileSource, *, inputs: Mapping[str, Measurement], registry: OperationRegistry, destination: str | PathLike[str] | None = None, batch_scans: int = 65536) -> DerivedMeasurement
```

Re-exported from: `particula.data.recipe`

Replay a recipe with explicitly supplied code and inputs.

**Parameters**

- `recipe` (`ProfileSource`) — Recipe mapping or path to JSON or YAML.
- `inputs` (`Mapping[str, Measurement]`) — Named input measurements, including collection members.
- `registry` (`OperationRegistry`) — Trusted Python implementations for the referenced versions.
- `destination` (`str | PathLike[str] | None`) (default: `None`) — Optional path to atomically publish the completed result.
- `batch_scans` (`int`) (default: `65536`) — Maximum rows per Parquet row group when publishing.

**Returns**

- (`DerivedMeasurement`) — Derived measurement with parent lineage and the replayable recipe.

**Raises**

- `ValueError` — Recipe structure, input bindings or physical contracts fail.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L190-L214)

## particula.data.save_measurement

*function*

```python
def save_measurement(product: Measurement, destination: str | PathLike[str], *, batch_scans: int = 65536) -> Measurement
```

Re-exported from: `particula.data.snapshot`

Save scans, diagnostics and provenance together and reopen them lazily.

**Parameters**

- `product` (`Measurement`) — Imported or derived product, including any scan selection.
- `destination` (`str | PathLike[str]`) — Portable directory to publish once both tables succeed.
- `batch_scans` (`int`) (default: `65536`) — Maximum Parquet row group size, in observations.

**Returns**

- (`Measurement`) — Reopened measurement retaining the selected product's type and ID.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/snapshot.py#L65-L107)

## particula.data.validate_profile

*function*

```python
def validate_profile(profile: ProfileSource, *, source: str | PathLike[str] | None = None) -> ValidationResult
```

Re-exported from: `particula.data.profile`

Check a profile and optionally bind it to the first source layout.

**Parameters**

- `profile` (`ProfileSource`) — Built-in ID, mapping, or path to a JSON or YAML file.
- `source` (`str | PathLike[str] | None`) (default: `None`) — Optional delimited export for checking column selectors, coordinate definitions and preamble requirements.

**Returns**

- (`ValidationResult`) — Validation result with the first profile diagnostic, or an empty
- (`ValidationResult`) — error tuple on success.

**Raises**

- `OSError` — The supplied source cannot be opened or read.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/profile.py#L255-L280)

## particula.data.validate_recipe

*function*

```python
def validate_recipe(recipe: ProfileSource, *, inputs: Mapping[str, Measurement], registry: OperationRegistry) -> dict
```

Re-exported from: `particula.data.recipe`

Validate a prescription and its named inputs before executing any step.

**Parameters**

- `recipe` (`ProfileSource`) — Recipe mapping or path to YAML or JSON.
- `inputs` (`Mapping[str, Measurement]`) — Named measurements available to the first or later steps.
- `registry` (`OperationRegistry`) — Trusted operations used for signature and parameter checks.

**Returns**

- (`dict`) — Decoded prescription with validated operation versions, parameters,
- (`dict`) — field units and upstream aliases. Row-level checks occur at execution.

**Raises**

- `ValueError` — An operation, physical role, unit or output is unresolved.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L165-L187)

**Modules**

- `particula.data._binding`
- `particula.data._exports`
- `particula.data.clock`
- `particula.data.collection`
- `particula.data.deployment`
- `particula.data.history`
- `particula.data.mcd43`
- `particula.data.measurement`
- `particula.data.migration`
- `particula.data.power`
- `particula.data.process`
- `particula.data.product`
- `particula.data.profile`
- `particula.data.reader`
- `particula.data.recipe`
- `particula.data.registry`
- `particula.data.snapshot`
- `particula.data.sources`
- `particula.data.storage`
- `particula.data.windows`
