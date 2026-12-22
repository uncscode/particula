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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L35-L35)

## particula.dynamics.chemistry.catalog.closed_box.INPUT_FORMAT

*attribute* · *module attribute*

```python
INPUT_FORMAT = 'particula.closed-gas-inputs/1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L34-L34)

## particula.dynamics.chemistry.catalog.closed_box._MIXING

*attribute* · *module attribute*

```python
_MIXING = {'mol/mol': 1.0, 'ppm': 1e-06, 'ppb': 1e-09}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L36-L36)

## particula.dynamics.chemistry.catalog.closed_box._WEIGHTS

*attribute* · *module attribute*

```python
_WEIGHTS = {'H': 1.008, 'C': 12.011, 'N': 14.007, 'O': 15.999, 'S': 32.06, 'Cl': 35.45, 'Br': 79.904}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L39-L47)

## particula.dynamics.chemistry.catalog.closed_box.BoxInputError

*class*

```python
class BoxInputError(ValueError)
```

Bases: `ValueError`

A preflight failure with the offending field or selection stage.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L50-L56)

### particula.dynamics.chemistry.catalog.closed_box.BoxInputError.field

*attribute* · *instance attribute*

```python
field = field
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L55-L55)

### particula.dynamics.chemistry.catalog.closed_box.BoxInputError.__init__

*method*

```python
def __init__(field: str, reason: str)
```

Identify the field and explain the corrective action.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L53-L56)

## particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox

*class* · *dataclass*

```python
class ClosedGasBox
```

New native state, immutable binding and a record of the initial inputs.

Gas and environment arrays belong to the caller and may evolve. The
saved record always describes preflight, even after a process runs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L67-L116)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox._record

*attribute* · *instance attribute*

```python
_record: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L79-L79)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.bound

*attribute* · *instance attribute*

```python
bound: BoundMechanism
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L77-L77)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.duration_s

*attribute* · *instance attribute*

```python
duration_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L78-L78)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.environment

*attribute* · *instance attribute*

```python
environment: EnvironmentData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L76-L76)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.gas

*attribute* · *instance attribute*

```python
gas: GasData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L75-L75)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.__init__

*method*

```python
def __init__(gas: GasData, environment: EnvironmentData, bound: BoundMechanism, duration_s: float, _record: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L0-L0)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.aerosol

*method*

```python
def aerosol(volume_m3: float)
```

Build a detached native gas-only state at the given air volume.

An empty resolved slot represents zero particles. For a populated
aerosol, supply your own ParticleData alongside gas and environment.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L85-L106)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.save

*method*

```python
def save(path: str | Path) -> None
```

Publish a complete new record on a filesystem with hard links.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L108-L116)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.to_dict

*method*

```python
def to_dict() -> dict
```

Return a detached JSON record for replay with the same lock.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L81-L83)

## particula.dynamics.chemistry.catalog.closed_box.IncompatibleBoxInputError

*class*

```python
class IncompatibleBoxInputError(BoxInputError)
```

Bases: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

The supplied selection or scenario cannot describe this closed box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L63-L64)

### particula.dynamics.chemistry.catalog.closed_box.IncompatibleBoxInputError.field

*attribute* · *instance attribute*

```python
field = field
```

Inherited from: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L55-L55)

### particula.dynamics.chemistry.catalog.closed_box.IncompatibleBoxInputError.__init__

*method*

```python
def __init__(field: str, reason: str)
```

Inherited from: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

Identify the field and explain the corrective action.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L53-L56)

## particula.dynamics.chemistry.catalog.closed_box.MissingBoxInputError

*class*

```python
class MissingBoxInputError(BoxInputError)
```

Bases: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

The study must supply a value, even when the intended value is zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L59-L60)

### particula.dynamics.chemistry.catalog.closed_box.MissingBoxInputError.field

*attribute* · *instance attribute*

```python
field = field
```

Inherited from: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L55-L55)

### particula.dynamics.chemistry.catalog.closed_box.MissingBoxInputError.__init__

*method*

```python
def __init__(field: str, reason: str)
```

Inherited from: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

Identify the field and explain the corrective action.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L53-L56)

## particula.dynamics.chemistry.catalog.closed_box._binding_inputs

*function*

```python
def _binding_inputs(record)
```

Require the saved box and its inputs to be JSON objects.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L423-L432)

## particula.dynamics.chemistry.catalog.closed_box._box_gas

*function*

```python
def _box_gas(data, temperature, pressure)
```

Replay gas columns in their saved storage order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L362-L368)

## particula.dynamics.chemistry.catalog.closed_box._box_record

*function*

```python
def _box_record(selection, oxygen, mechanism, data, mapping, gas, reservoir=None)
```

Seal study inputs together with the derived inventories and mapping.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L371-L387)

## particula.dynamics.chemistry.catalog.closed_box._check_falloff_binding

*function*

```python
def _check_falloff_binding(bound)
```

Reject detached or modified source bindings before evaluation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L435-L448)

## particula.dynamics.chemistry.catalog.closed_box._check_fractions

*function*

```python
def _check_fractions(data)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L245-L267)

## particula.dynamics.chemistry.catalog.closed_box._columns

*function*

```python
def _columns(data, scale)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L200-L242)

## particula.dynamics.chemistry.catalog.closed_box._conditions

*function*

```python
def _conditions(data, *, falloff=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L140-L179)

## particula.dynamics.chemistry.catalog.closed_box._falloff_box

*function*

```python
def _falloff_box(data, replay=None)
```

Rebuild this isolated box from the reviewed source interpretation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L390-L420)

## particula.dynamics.chemistry.catalog.closed_box._fields

*function*

```python
def _fields(data, location, required, *, optional=())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L119-L129)

## particula.dynamics.chemistry.catalog.closed_box._molar_scale

*function*

```python
def _molar_scale(data, temperature, pressure)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L182-L197)

## particula.dynamics.chemistry.catalog.closed_box._network

*function*

```python
def _network(lock, report)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L270-L278)

## particula.dynamics.chemistry.catalog.closed_box._number

*function*

```python
def _number(value, field, *, positive=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L132-L137)

## particula.dynamics.chemistry.catalog.closed_box._parse_float

*function*

```python
def _parse_float(token)
```

Prevent a nonzero JSON amount from silently becoming an explicit zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L326-L331)

## particula.dynamics.chemistry.catalog.closed_box._read_inputs

*function*

```python
def _read_inputs(inputs, selection_sha256)
```

Keep the original study data separate from any saved derivations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L334-L359)

## particula.dynamics.chemistry.catalog.closed_box._resolve_selection

*function*

```python
def _resolve_selection(lock, report, inputs)
```

Check joint requirements before dispatching isolated input routes.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L451-L473)

## particula.dynamics.chemistry.catalog.closed_box._species_map

*function*

```python
def _species_map(mechanism, report, gas)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L281-L323)

## particula.dynamics.chemistry.catalog.closed_box.bind_closed_box

*function*

```python
def bind_closed_box(lock_path: str | Path, inputs: dict | str | Path) -> ClosedGasBox
```

Check a saved catalog selection and bind a single native gas box.

**Parameters**

- `lock_path` (`str | Path`) — Selection lock saved by ChemistryCatalog.export.
- `inputs` (`dict | str | Path`) — JSON path or mapping of explicit initial inputs or a saved box record. Columns follow storage order. Use kg/mol for masses, K for temperature, Pa for pressure and seconds for duration. For the isolated catalog 1.0.0 CAMx CB6r5 /1 lock include a particula.photolysis/1 series in photolysis (branch J in 1/s). For the isolated E3SM v3.0.0 HO2NO2f selection in that release, set falloff to e3sm_ho2no2 and supply total pressure in Pa.

**Returns**

- (`ClosedGasBox`) — Detached GasData (kg/m³ air), EnvironmentData, binding and duration.
- (`ClosedGasBox`) — No integration or scientific validation is performed.

**Raises**

- `MissingBoxInputError` — A required field or gas column is absent.
- `IncompatibleBoxInputError` — Invalid lock, unsupported chemistry,
inconsistent replay, units, shape, identity or numerical domain.
- `OSError` — An input file cannot be read.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L476-L558)
