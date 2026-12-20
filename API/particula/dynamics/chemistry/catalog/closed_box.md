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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L33-L33)

## particula.dynamics.chemistry.catalog.closed_box.INPUT_FORMAT

*attribute* · *module attribute*

```python
INPUT_FORMAT = 'particula.closed-gas-inputs/1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L32-L32)

## particula.dynamics.chemistry.catalog.closed_box._MIXING

*attribute* · *module attribute*

```python
_MIXING = {'mol/mol': 1.0, 'ppm': 1e-06, 'ppb': 1e-09}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L34-L34)

## particula.dynamics.chemistry.catalog.closed_box._WEIGHTS

*attribute* · *module attribute*

```python
_WEIGHTS = {'H': 1.008, 'C': 12.011, 'N': 14.007, 'O': 15.999, 'S': 32.06, 'Cl': 35.45, 'Br': 79.904}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L37-L45)

## particula.dynamics.chemistry.catalog.closed_box.BoxInputError

*class*

```python
class BoxInputError(ValueError)
```

Bases: `ValueError`

A preflight failure with the offending field or selection stage.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L48-L54)

### particula.dynamics.chemistry.catalog.closed_box.BoxInputError.field

*attribute* · *instance attribute*

```python
field = field
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L53-L53)

### particula.dynamics.chemistry.catalog.closed_box.BoxInputError.__init__

*method*

```python
def __init__(field: str, reason: str)
```

Identify the field and explain the corrective action.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L51-L54)

## particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox

*class* · *dataclass*

```python
class ClosedGasBox
```

New native state, immutable binding and a record of the initial inputs.

Gas and environment arrays belong to the caller and may evolve. The
saved record always describes preflight, even after a process runs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L65-L114)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox._record

*attribute* · *instance attribute*

```python
_record: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L77-L77)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.bound

*attribute* · *instance attribute*

```python
bound: BoundMechanism
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L75-L75)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.duration_s

*attribute* · *instance attribute*

```python
duration_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L76-L76)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.environment

*attribute* · *instance attribute*

```python
environment: EnvironmentData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L74-L74)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.gas

*attribute* · *instance attribute*

```python
gas: GasData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L73-L73)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L83-L104)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.save

*method*

```python
def save(path: str | Path) -> None
```

Publish a complete new record on a filesystem with hard links.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L106-L114)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.to_dict

*method*

```python
def to_dict() -> dict
```

Return a detached JSON record for replay with the same lock.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L79-L81)

## particula.dynamics.chemistry.catalog.closed_box.IncompatibleBoxInputError

*class*

```python
class IncompatibleBoxInputError(BoxInputError)
```

Bases: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

The supplied selection or scenario cannot describe this closed box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L61-L62)

### particula.dynamics.chemistry.catalog.closed_box.IncompatibleBoxInputError.field

*attribute* · *instance attribute*

```python
field = field
```

Inherited from: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L53-L53)

### particula.dynamics.chemistry.catalog.closed_box.IncompatibleBoxInputError.__init__

*method*

```python
def __init__(field: str, reason: str)
```

Inherited from: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

Identify the field and explain the corrective action.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L51-L54)

## particula.dynamics.chemistry.catalog.closed_box.MissingBoxInputError

*class*

```python
class MissingBoxInputError(BoxInputError)
```

Bases: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

The study must supply a value, even when the intended value is zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L57-L58)

### particula.dynamics.chemistry.catalog.closed_box.MissingBoxInputError.field

*attribute* · *instance attribute*

```python
field = field
```

Inherited from: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L53-L53)

### particula.dynamics.chemistry.catalog.closed_box.MissingBoxInputError.__init__

*method*

```python
def __init__(field: str, reason: str)
```

Inherited from: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

Identify the field and explain the corrective action.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L51-L54)

## particula.dynamics.chemistry.catalog.closed_box._box_gas

*function*

```python
def _box_gas(data, temperature, pressure)
```

Replay gas columns in their saved storage order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L374-L380)

## particula.dynamics.chemistry.catalog.closed_box._box_record

*function*

```python
def _box_record(selection, oxygen, mechanism, data, mapping, gas)
```

Seal study inputs together with the derived inventories and mapping.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L383-L395)

## particula.dynamics.chemistry.catalog.closed_box._check_fractions

*function*

```python
def _check_fractions(data)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L241-L263)

## particula.dynamics.chemistry.catalog.closed_box._columns

*function*

```python
def _columns(data, scale)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L196-L238)

## particula.dynamics.chemistry.catalog.closed_box._conditions

*function*

```python
def _conditions(data)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L138-L175)

## particula.dynamics.chemistry.catalog.closed_box._fields

*function*

```python
def _fields(data, location, required, *, optional=())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L117-L127)

## particula.dynamics.chemistry.catalog.closed_box._molar_scale

*function*

```python
def _molar_scale(data, temperature, pressure)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L178-L193)

## particula.dynamics.chemistry.catalog.closed_box._network

*function*

```python
def _network(lock, report)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L266-L299)

## particula.dynamics.chemistry.catalog.closed_box._number

*function*

```python
def _number(value, field, *, positive=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L130-L135)

## particula.dynamics.chemistry.catalog.closed_box._parse_float

*function*

```python
def _parse_float(token)
```

Prevent a nonzero JSON amount from silently becoming an explicit zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L347-L352)

## particula.dynamics.chemistry.catalog.closed_box._read_inputs

*function*

```python
def _read_inputs(inputs, selection_sha256)
```

Keep the original study data separate from any saved derivations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L355-L371)

## particula.dynamics.chemistry.catalog.closed_box._species_map

*function*

```python
def _species_map(mechanism, report, gas)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L302-L344)

## particula.dynamics.chemistry.catalog.closed_box.bind_closed_box

*function*

```python
def bind_closed_box(lock_path: str | Path, inputs: dict | str | Path) -> ClosedGasBox
```

Check a saved catalog selection and bind a single native gas box.

**Parameters**

- `lock_path` (`str | Path`) — Selection lock saved by ChemistryCatalog.export.
- `inputs` (`dict | str | Path`) — JSON path or mapping of explicit initial inputs or a saved box record. Columns follow storage order. Use kg/mol for masses, K for temperature, Pa for pressure and seconds for duration. For the isolated catalog 1.0.0 CAMx CB6r5 /1 lock include a particula.photolysis/1 series in photolysis (branch J in 1/s).

**Returns**

- (`ClosedGasBox`) — Detached GasData (kg/m³ air), EnvironmentData, binding and duration.
- (`ClosedGasBox`) — No integration or scientific validation is performed.

**Raises**

- `MissingBoxInputError` — A required field or gas column is absent.
- `IncompatibleBoxInputError` — Invalid lock, unsupported chemistry,
inconsistent replay, units, shape, identity or numerical domain.
- `OSError` — An input file cannot be read.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L398-L484)
