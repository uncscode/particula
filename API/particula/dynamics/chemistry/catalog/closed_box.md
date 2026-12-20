# particula.dynamics.chemistry.catalog.closed_box

*module*

Bind one closed, prescribed-temperature gas box from a selection lock.

The catalog supplies molecular identities and reaction laws. The study owns
the initial state. Only mixing ratios use the ideal gas law, c = x P/(RT).

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L1-L1)

## particula.dynamics.chemistry.catalog.closed_box.BOX_FORMAT

*attribute* · *module attribute*

```python
BOX_FORMAT = 'particula.closed-gas-box/1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L31-L31)

## particula.dynamics.chemistry.catalog.closed_box.INPUT_FORMAT

*attribute* · *module attribute*

```python
INPUT_FORMAT = 'particula.closed-gas-inputs/1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L30-L30)

## particula.dynamics.chemistry.catalog.closed_box._MIXING

*attribute* · *module attribute*

```python
_MIXING = {'mol/mol': 1.0, 'ppm': 1e-06, 'ppb': 1e-09}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L32-L32)

## particula.dynamics.chemistry.catalog.closed_box._WEIGHTS

*attribute* · *module attribute*

```python
_WEIGHTS = {'H': 1.008, 'C': 12.011, 'N': 14.007, 'O': 15.999, 'S': 32.06, 'Cl': 35.45, 'Br': 79.904}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L35-L43)

## particula.dynamics.chemistry.catalog.closed_box.BoxInputError

*class*

```python
class BoxInputError(ValueError)
```

Bases: `ValueError`

A preflight failure with the offending field or selection stage.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L46-L52)

### particula.dynamics.chemistry.catalog.closed_box.BoxInputError.field

*attribute* · *instance attribute*

```python
field = field
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L51-L51)

### particula.dynamics.chemistry.catalog.closed_box.BoxInputError.__init__

*method*

```python
def __init__(field: str, reason: str)
```

Identify the field and explain the corrective action.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L49-L52)

## particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox

*class* · *dataclass*

```python
class ClosedGasBox
```

New native state, immutable binding and a record of the initial inputs.

Gas and environment arrays belong to the caller and may evolve. The
saved record always describes preflight, even after a process runs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L63-L89)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox._record

*attribute* · *instance attribute*

```python
_record: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L75-L75)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.bound

*attribute* · *instance attribute*

```python
bound: BoundMechanism
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L73-L73)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.duration_s

*attribute* · *instance attribute*

```python
duration_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L74-L74)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.environment

*attribute* · *instance attribute*

```python
environment: EnvironmentData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L72-L72)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.gas

*attribute* · *instance attribute*

```python
gas: GasData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L71-L71)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.__init__

*method*

```python
def __init__(gas: GasData, environment: EnvironmentData, bound: BoundMechanism, duration_s: float, _record: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L0-L0)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.save

*method*

```python
def save(path: str | Path) -> None
```

Publish a complete new record on a filesystem with hard links.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L81-L89)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.to_dict

*method*

```python
def to_dict() -> dict
```

Return a detached JSON record for replay with the same lock.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L77-L79)

## particula.dynamics.chemistry.catalog.closed_box.IncompatibleBoxInputError

*class*

```python
class IncompatibleBoxInputError(BoxInputError)
```

Bases: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

The supplied selection or scenario cannot describe this closed box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L59-L60)

### particula.dynamics.chemistry.catalog.closed_box.IncompatibleBoxInputError.field

*attribute* · *instance attribute*

```python
field = field
```

Inherited from: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L51-L51)

### particula.dynamics.chemistry.catalog.closed_box.IncompatibleBoxInputError.__init__

*method*

```python
def __init__(field: str, reason: str)
```

Inherited from: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

Identify the field and explain the corrective action.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L49-L52)

## particula.dynamics.chemistry.catalog.closed_box.MissingBoxInputError

*class*

```python
class MissingBoxInputError(BoxInputError)
```

Bases: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

The study must supply a value, even when the intended value is zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L55-L56)

### particula.dynamics.chemistry.catalog.closed_box.MissingBoxInputError.field

*attribute* · *instance attribute*

```python
field = field
```

Inherited from: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L51-L51)

### particula.dynamics.chemistry.catalog.closed_box.MissingBoxInputError.__init__

*method*

```python
def __init__(field: str, reason: str)
```

Inherited from: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

Identify the field and explain the corrective action.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L49-L52)

## particula.dynamics.chemistry.catalog.closed_box._bind_with_report

*function*

```python
def _bind_with_report(lock_path, inputs)
```

Keep the checked oxygen policy and binding from the same lock read.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L373-L414)

## particula.dynamics.chemistry.catalog.closed_box._check_fractions

*function*

```python
def _check_fractions(data)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L216-L238)

## particula.dynamics.chemistry.catalog.closed_box._columns

*function*

```python
def _columns(data, scale)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L171-L213)

## particula.dynamics.chemistry.catalog.closed_box._conditions

*function*

```python
def _conditions(data)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L113-L150)

## particula.dynamics.chemistry.catalog.closed_box._fields

*function*

```python
def _fields(data, location, required)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L92-L102)

## particula.dynamics.chemistry.catalog.closed_box._molar_scale

*function*

```python
def _molar_scale(data, temperature, pressure)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L153-L168)

## particula.dynamics.chemistry.catalog.closed_box._network

*function*

```python
def _network(lock, report)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L241-L274)

## particula.dynamics.chemistry.catalog.closed_box._number

*function*

```python
def _number(value, field, *, positive=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L105-L110)

## particula.dynamics.chemistry.catalog.closed_box._parse_float

*function*

```python
def _parse_float(token)
```

Prevent a nonzero JSON amount from silently becoming an explicit zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L322-L327)

## particula.dynamics.chemistry.catalog.closed_box._read_inputs

*function*

```python
def _read_inputs(inputs, selection_sha256)
```

Keep the original study data separate from any saved derivations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L330-L346)

## particula.dynamics.chemistry.catalog.closed_box._species_map

*function*

```python
def _species_map(mechanism, report, gas)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L277-L319)

## particula.dynamics.chemistry.catalog.closed_box.bind_closed_box

*function*

```python
def bind_closed_box(lock_path: str | Path, inputs: dict | str | Path) -> ClosedGasBox
```

Check a saved catalog selection and bind a single native gas box.

**Parameters**

- `lock_path` (`str | Path`) — Selection lock saved by ChemistryCatalog.export.
- `inputs` (`dict | str | Path`) — JSON path or mapping of explicit initial inputs or a saved box record. Columns follow storage order. Use kg/mol for masses, K for temperature, Pa for pressure and seconds for duration.

**Returns**

- (`ClosedGasBox`) — Detached GasData (kg/m³ air), EnvironmentData, binding and duration.
- (`ClosedGasBox`) — No integration or scientific validation is performed.

**Raises**

- `MissingBoxInputError` — A required field or gas column is absent.
- `IncompatibleBoxInputError` — Invalid lock, unsupported chemistry,
inconsistent replay, units, shape, identity or numerical domain.
- `OSError` — An input file cannot be read.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L349-L370)
