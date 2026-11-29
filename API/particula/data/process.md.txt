# particula.data.process

*module*

Execute versioned scalar measurement operations on aligned Polars queries.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L1-L1)

## particula.data.process._NAME

*attribute* · *module attribute*

```python
_NAME = re.compile('^[a-z][a-z0-9_]*$')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L29-L29)

## particula.data.process.InstrumentProducts

*class*

```python
class InstrumentProducts(Protocol)
```

Bases: `Protocol`

A deployment capable of resolving an operation role to one product.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L118-L123)

### particula.data.process.InstrumentProducts.compatible_product

*method*

```python
def compatible_product(contract: FieldContract) -> Measurement
```

Return the sole product compatible with the physical contract.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L121-L123)

## particula.data.process.MeasurementProcess

*class* · *dataclass*

```python
class MeasurementProcess
```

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

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L183-L603)

### particula.data.process.MeasurementProcess.coefficient_units

*attribute* · *class attribute* · *instance attribute*

```python
coefficient_units: dict[str, str] = field(default_factory=dict)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L218-L218)

### particula.data.process.MeasurementProcess.correction

*attribute* · *class attribute* · *instance attribute*

```python
correction: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L229-L229)

### particula.data.process.MeasurementProcess.history_parameters

*attribute* · *class attribute* · *instance attribute*

```python
history_parameters: tuple[str, str] | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L228-L228)

### particula.data.process.MeasurementProcess.implementation

*attribute* · *instance attribute*

```python
implementation: Callable[..., pl.Expr]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L217-L217)

### particula.data.process.MeasurementProcess.inputs

*attribute* · *instance attribute*

```python
inputs: dict[str, FieldContract]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L214-L214)

### particula.data.process.MeasurementProcess.mode

*attribute* · *class attribute* · *instance attribute*

```python
mode: str = 'elementwise'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L225-L225)

### particula.data.process.MeasurementProcess.operation

*attribute* · *instance attribute*

```python
operation: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L212-L212)

### particula.data.process.MeasurementProcess.output

*attribute* · *instance attribute*

```python
output: FieldContract
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L215-L215)

### particula.data.process.MeasurementProcess.output_field

*attribute* · *instance attribute*

```python
output_field: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L216-L216)

### particula.data.process.MeasurementProcess.parameter_schema

*attribute* · *class attribute* · *instance attribute*

```python
parameter_schema: dict = field(default_factory=lambda : {'type': 'object', 'additionalProperties': False})
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L219-L224)

### particula.data.process.MeasurementProcess.parameters

*attribute* · *class attribute* · *instance attribute*

```python
parameters: dict = field(default_factory=dict)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L230-L230)

### particula.data.process.MeasurementProcess.positive_inputs

*attribute* · *class attribute* · *instance attribute*

```python
positive_inputs: tuple[str, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L226-L226)

### particula.data.process.MeasurementProcess.same_volume_basis

*attribute* · *class attribute* · *instance attribute*

```python
same_volume_basis: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L227-L227)

### particula.data.process.MeasurementProcess.version

*attribute* · *instance attribute*

```python
version: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L213-L213)

### particula.data.process.MeasurementProcess.__init__

*method*

```python
def __init__(operation: str, version: str, inputs: dict[str, FieldContract], output: FieldContract, output_field: str, implementation: Callable[..., pl.Expr], coefficient_units: dict[str, str] = dict(), parameter_schema: dict = lambda : {'type': 'object', 'additionalProperties': False}(), mode: str = 'elementwise', positive_inputs: tuple[str, ...] = (), same_volume_basis: bool = False, history_parameters: tuple[str, str] | None = None, correction: str | None = None, parameters: dict = dict()) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L0-L0)

### particula.data.process.MeasurementProcess.__post_init__

*method*

```python
def __post_init__() -> None
```

Reject incomplete contracts before they can enter a registry.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L232-L270)

### particula.data.process.MeasurementProcess._arguments

*method*

```python
def _arguments() -> tuple[dict, str | None]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L299-L332)

### particula.data.process.MeasurementProcess._calibrations

*method*

```python
def _calibrations(selector: str, deployment: dict) -> tuple[dict, pl.Expr, list]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L562-L603)

### particula.data.process.MeasurementProcess._check_compatibility

*method*

```python
def _check_compatibility(products: dict[str, Measurement], parents: dict) -> None
```

Check selected coordinates, conditions and previous corrections.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L533-L560)

### particula.data.process.MeasurementProcess.bind

*method*

```python
def bind(output: str, **inputs: str) -> Recipe
```

Bind role and result aliases for ordered Python composition.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L334-L338)

### particula.data.process.MeasurementProcess.configure

*method*

```python
def configure(**parameters: object) -> MeasurementProcess
```

Validate parameters and select a calibration reference or group.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L293-L297)

### particula.data.process.MeasurementProcess.describe

*method*

```python
def describe() -> dict
```

Return an independently editable description for recipe authors.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L272-L291)

### particula.data.process.MeasurementProcess.execute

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

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L340-L531)

## particula.data.process._anchor_clock

*function*

```python
def _anchor_clock(product: Measurement) -> tuple[tuple[str, ...], dict]
```

Select timestamp columns and matching records for the output clock.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L126-L133)

## particula.data.process._any_channel

*function*

```python
def _any_channel(value: pl.Expr, dimensions: int, predicate: Callable[[pl.Expr], pl.Expr], *, match_null_array: bool = False) -> pl.Expr
```

Reduce a scalar channel check to one Boolean per scan.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L40-L58)

## particula.data.process._applied_corrections

*function*

```python
def _applied_corrections(product: Measurement) -> set[str]
```

Carry forward declared process and vendor-enabled correction records.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L104-L115)

## particula.data.process._empty_labels

*function*

```python
def _empty_labels() -> pl.Expr
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L32-L33)

## particula.data.process._field_axes

*function*

```python
def _field_axes(definition: dict) -> list[dict]
```

Return the selected field's ordered coordinates in their stored units.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L61-L83)

## particula.data.process._mask_input

*function*

```python
def _mask_input(value: pl.Expr, keep: pl.Expr, dimensions: int) -> pl.Expr
```

Mask rejected scans while preserving the input's channel shape.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L86-L92)

## particula.data.process._project_role

*function*

```python
def _project_role(product: Measurement, role: str, contract: FieldContract, clock_columns: tuple[str, ...]) -> tuple[pl.LazyFrame, dict]
```

Normalize one input and qualify its columns and upstream scan IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L136-L180)

## particula.data.process._tag

*function*

```python
def _tag(condition: pl.Expr, reason: str) -> pl.Expr
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L36-L37)

## particula.data.process._unit_transform

*function*

```python
def _unit_transform(source: str, target: str) -> tuple[float, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/process.py#L95-L101)
