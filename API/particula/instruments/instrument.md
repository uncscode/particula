# particula.instruments.instrument

*module*

Read measurements from an instrument with a declared import profile.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L1-L1)

## particula.instruments.instrument.Instrument

*class* · *dataclass*

```python
class Instrument
```

Read delimited exports that share one profile.

**Parameters**

- `profile` (`ProfileSource`) — Built-in profile ID, JSON or YAML file path, or profile mapping. Construction validates and stores a copy of the profile.
- `deployment` (`Deployment | None`) (default: `None`) — Instance, inlet, volume basis and calibration records.
- `registry` (`OperationRegistry`) (default: `OperationRegistry()`) — Trusted operations and reader implementations.
- `reader` (`str`) (default: `'delimited'`) — Registered reader name, defaulting to delimited text.

**Raises**

- `ProfileError` — The profile cannot be loaded or fails validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L29-L148)

### particula.instruments.instrument.Instrument._products

*attribute* · *class attribute* · *instance attribute*

```python
_products: dict[str, Measurement] = field(default_factory=dict, init=False, repr=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L51-L53)

### particula.instruments.instrument.Instrument.deployment

*attribute* · *class attribute* · *instance attribute*

```python
deployment: Deployment | None = field(default=None, kw_only=True)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L46-L46)

### particula.instruments.instrument.Instrument.profile

*attribute* · *instance attribute*

```python
profile: ProfileSource
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L44-L44)

### particula.instruments.instrument.Instrument.reader

*attribute* · *class attribute* · *instance attribute*

```python
reader: str = field(default='delimited', kw_only=True)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L50-L50)

### particula.instruments.instrument.Instrument.registry

*attribute* · *class attribute* · *instance attribute*

```python
registry: OperationRegistry = field(default_factory=OperationRegistry, kw_only=True)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L47-L49)

### particula.instruments.instrument.Instrument.__init__

*method*

```python
def __init__(profile: ProfileSource, *, deployment: Deployment | None = None, registry: OperationRegistry = OperationRegistry(), reader: str = 'delimited') -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L0-L0)

### particula.instruments.instrument.Instrument.__post_init__

*method*

```python
def __post_init__() -> None
```

Resolve the supplied profile before reading any sources.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L55-L60)

### particula.instruments.instrument.Instrument.available_operations

*method*

```python
def available_operations(as_product: str) -> dict[str, dict]
```

Describe registered operations compatible with a bound product.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L138-L140)

### particula.instruments.instrument.Instrument.compatible_product

*method*

```python
def compatible_product(contract: FieldContract) -> Measurement
```

Choose a unique product that can fill a physical input role.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L121-L136)

### particula.instruments.instrument.Instrument.process

*method*

```python
def process(operation: str, version: str) -> MeasurementProcess
```

Look up a named measurement operation for explicit execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L146-L148)

### particula.instruments.instrument.Instrument.product

*method*

```python
def product(name: str) -> Measurement
```

Return the named product previously read for this instrument.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L117-L119)

### particula.instruments.instrument.Instrument.read

*method*

```python
def read(source: str | PathLike[str], *, as_product: str | None = None, **limits: int) -> Measurement
```

Read one export into memory using this instrument's profile.

**Parameters**

- `source` (`str | PathLike[str]`) — Path to the delimited instrument export.
- `as_product` (`str | None`) (default: `None`) — Optional unique name for later role binding.
- `**limits` (`int`) (default: `{}`) — Optional chunk, record and batch limits accepted by MeasurementReader.

**Returns**

- (`Measurement`) — Measurement with scans in the profile's output units, source
- (`Measurement`) — diagnostics and the import manifest.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L62-L115)

### particula.instruments.instrument.Instrument.register_process

*method*

```python
def register_process(process: MeasurementProcess) -> None
```

Expose a trusted versioned process on this instrument's registry.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L142-L144)

## particula.instruments.instrument._mark_profile

*function*

```python
def _mark_profile(product: Measurement) -> None
```

Match complete built-in profiles, including units and axis metadata.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L19-L26)
