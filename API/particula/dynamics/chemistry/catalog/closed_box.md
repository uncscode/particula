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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L38-L38)

## particula.dynamics.chemistry.catalog.closed_box.INPUT_FORMAT

*attribute* · *module attribute*

```python
INPUT_FORMAT = 'particula.closed-gas-inputs/1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L37-L37)

## particula.dynamics.chemistry.catalog.closed_box._MIXING

*attribute* · *module attribute*

```python
_MIXING = {'mol/mol': 1.0, 'ppm': 1e-06, 'ppb': 1e-09}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L39-L39)

## particula.dynamics.chemistry.catalog.closed_box._WEIGHTS

*attribute* · *module attribute*

```python
_WEIGHTS = {'H': 1.008, 'C': 12.011, 'N': 14.007, 'O': 15.999, 'S': 32.06, 'Cl': 35.45, 'Br': 79.904}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L42-L50)

## particula.dynamics.chemistry.catalog.closed_box.BoxInputError

*class*

```python
class BoxInputError(ValueError)
```

Bases: `ValueError`

A preflight failure with the offending field or selection stage.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L53-L59)

### particula.dynamics.chemistry.catalog.closed_box.BoxInputError.field

*attribute* · *instance attribute*

```python
field = field
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L58-L58)

### particula.dynamics.chemistry.catalog.closed_box.BoxInputError.__init__

*method*

```python
def __init__(field: str, reason: str)
```

Identify the field and explain the corrective action.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L56-L59)

## particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox

*class* · *dataclass*

```python
class ClosedGasBox
```

New native state, immutable binding and a record of the initial inputs.

Gas and environment arrays belong to the caller and may evolve. The
saved record always describes preflight, even after a process runs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L70-L119)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox._record

*attribute* · *instance attribute*

```python
_record: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L82-L82)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.bound

*attribute* · *instance attribute*

```python
bound: BoundMechanism
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L80-L80)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.duration_s

*attribute* · *instance attribute*

```python
duration_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L81-L81)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.environment

*attribute* · *instance attribute*

```python
environment: EnvironmentData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L79-L79)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.gas

*attribute* · *instance attribute*

```python
gas: GasData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L78-L78)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L88-L109)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.save

*method*

```python
def save(path: str | Path) -> None
```

Publish a complete new record on a filesystem with hard links.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L111-L119)

### particula.dynamics.chemistry.catalog.closed_box.ClosedGasBox.to_dict

*method*

```python
def to_dict() -> dict
```

Return a detached JSON record for replay with the same lock.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L84-L86)

## particula.dynamics.chemistry.catalog.closed_box.IncompatibleBoxInputError

*class*

```python
class IncompatibleBoxInputError(BoxInputError)
```

Bases: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

The supplied selection or scenario cannot describe this closed box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L66-L67)

### particula.dynamics.chemistry.catalog.closed_box.IncompatibleBoxInputError.field

*attribute* · *instance attribute*

```python
field = field
```

Inherited from: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L58-L58)

### particula.dynamics.chemistry.catalog.closed_box.IncompatibleBoxInputError.__init__

*method*

```python
def __init__(field: str, reason: str)
```

Inherited from: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

Identify the field and explain the corrective action.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L56-L59)

## particula.dynamics.chemistry.catalog.closed_box.MissingBoxInputError

*class*

```python
class MissingBoxInputError(BoxInputError)
```

Bases: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

The study must supply a value, even when the intended value is zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L62-L63)

### particula.dynamics.chemistry.catalog.closed_box.MissingBoxInputError.field

*attribute* · *instance attribute*

```python
field = field
```

Inherited from: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L58-L58)

### particula.dynamics.chemistry.catalog.closed_box.MissingBoxInputError.__init__

*method*

```python
def __init__(field: str, reason: str)
```

Inherited from: `particula.dynamics.chemistry.catalog.closed_box.BoxInputError`

Identify the field and explain the corrective action.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L56-L59)

## particula.dynamics.chemistry.catalog.closed_box._attach_catalog_record

*function*

```python
def _attach_catalog_record(bound, saved, report)
```

Keep compiled fields and channel ownership tied to this preflight.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L669-L690)

## particula.dynamics.chemistry.catalog.closed_box._bind_selection

*function*

```python
def _bind_selection(lock, report, inputs)
```

Apply the same checks to a file selection and an embedded CPU lock.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L693-L752)

## particula.dynamics.chemistry.catalog.closed_box._binding_record

*function*

```python
def _binding_record(record)
```

Require the saved box and its inputs to be JSON objects.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L452-L461)

## particula.dynamics.chemistry.catalog.closed_box._box_gas

*function*

```python
def _box_gas(data, temperature, pressure)
```

Replay gas columns in their saved storage order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L378-L384)

## particula.dynamics.chemistry.catalog.closed_box._box_record

*function*

```python
def _box_record(selection, oxygen, mechanism, data, mapping, gas, reservoir=None, oxygen_selection=None, correction=None, species_selection=None)
```

Seal study inputs together with the derived inventories and mapping.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L387-L418)

## particula.dynamics.chemistry.catalog.closed_box._check_falloff_binding

*function*

```python
def _check_falloff_binding(bound)
```

Reject detached or modified source bindings before evaluation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L502-L515)

## particula.dynamics.chemistry.catalog.closed_box._check_fractions

*function*

```python
def _check_fractions(data)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L261-L283)

## particula.dynamics.chemistry.catalog.closed_box._check_initial_oxygen

*function*

```python
def _check_initial_oxygen(data, bound, gas)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L656-L666)

## particula.dynamics.chemistry.catalog.closed_box._check_locked_binding

*function*

```python
def _check_locked_binding(bound)
```

Rebuild the exact reviewed selection before accepting a CPU owner.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L547-L575)

## particula.dynamics.chemistry.catalog.closed_box._check_oxygen_supply

*function*

```python
def _check_oxygen_supply(bound, molar, *, prescribed=False)
```

Check concentrations in mechanism order, on a common molar basis.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L518-L544)

## particula.dynamics.chemistry.catalog.closed_box._check_species_identity

*function*

```python
def _check_species_identity(change, gas)
```

Keep each hypothetical species separate from its York identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L643-L653)

## particula.dynamics.chemistry.catalog.closed_box._check_standard_binding

*function*

```python
def _check_standard_binding(bound)
```

Reject a relabeled restricted channel or a stale closed-box record.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L474-L499)

## particula.dynamics.chemistry.catalog.closed_box._columns

*function*

```python
def _columns(data, scale)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L214-L258)

## particula.dynamics.chemistry.catalog.closed_box._compiled_fingerprint

*function*

```python
def _compiled_fingerprint(bound)
```

Check the immutable layout before JSON erases list/tuple differences.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L464-L471)

## particula.dynamics.chemistry.catalog.closed_box._conditions

*function*

```python
def _conditions(data, *, falloff=False, excess_oxygen=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L143-L193)

## particula.dynamics.chemistry.catalog.closed_box._falloff_box

*function*

```python
def _falloff_box(data, replay=None)
```

Rebuild this isolated box from the reviewed source interpretation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L421-L449)

## particula.dynamics.chemistry.catalog.closed_box._fields

*function*

```python
def _fields(data, location, required, *, optional=())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L122-L132)

## particula.dynamics.chemistry.catalog.closed_box._molar_scale

*function*

```python
def _molar_scale(data, temperature, pressure)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L196-L211)

## particula.dynamics.chemistry.catalog.closed_box._network

*function*

```python
def _network(lock, report)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L286-L294)

## particula.dynamics.chemistry.catalog.closed_box._number

*function*

```python
def _number(value, field, *, positive=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L135-L140)

## particula.dynamics.chemistry.catalog.closed_box._parse_float

*function*

```python
def _parse_float(token)
```

Prevent a nonzero JSON amount from silently becoming an explicit zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L342-L347)

## particula.dynamics.chemistry.catalog.closed_box._read_inputs

*function*

```python
def _read_inputs(inputs, selection_sha256)
```

Keep the original study data separate from any saved derivations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L350-L375)

## particula.dynamics.chemistry.catalog.closed_box._resolve_selection

*function*

```python
def _resolve_selection(lock, report, inputs)
```

Check joint requirements before dispatching isolated input routes.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L578-L600)

## particula.dynamics.chemistry.catalog.closed_box._species_map

*function*

```python
def _species_map(mechanism, report, gas)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L297-L339)

## particula.dynamics.chemistry.catalog.closed_box.bind_closed_box

*function*

```python
def bind_closed_box(lock_path: str | Path, inputs: dict | str | Path) -> ClosedGasBox
```

Check a saved catalog selection and bind a single native gas box.

**Parameters**

- `lock_path` (`str | Path`) — Selection lock saved by ChemistryCatalog.export.
- `inputs` (`dict | str | Path`) — JSON path or mapping of explicit initial inputs or a saved box record. Columns follow storage order. Use kg/mol for masses, K for temperature, Pa for pressure and seconds for duration. For species corrections supply the proposed column and mass in correction.species_change.proposed. Omit the source name. For the isolated catalog 1.0.0 CAMx CB6r5 /1 lock include a particula.photolysis/1 series in photolysis (branch J in 1/s). For the isolated E3SM v3.0.0 HO2NO2f selection in that release, set falloff to e3sm_ho2no2 and supply total pressure in Pa. For isolated excess O2 channels set accept_excess_oxygen to True and supply more O2 than the maximum net demand in mol/m³. All other species must evolve freely.

**Returns**

- (`ClosedGasBox`) — Detached GasData (kg/m³ air), EnvironmentData, binding and duration.
- (`ClosedGasBox`) — No integration or scientific validation is performed.

**Raises**

- `MissingBoxInputError` — A required field or gas column is absent.
- `IncompatibleBoxInputError` — Invalid lock, unsupported chemistry,
inconsistent replay, units, shape, identity or numerical domain.
- `OSError` — An input file cannot be read.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/closed_box.py#L603-L640)
