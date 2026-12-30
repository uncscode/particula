# particula.instruments.mobility_sizer

*module*

Import particle number spectra resolved by electrical-mobility diameter.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/mobility_sizer.py#L1-L1)

## particula.instruments.mobility_sizer.MobilitySizer

*class* · *dataclass*

```python
class MobilitySizer(Instrument)
```

Bases: `particula.instruments.instrument.Instrument`

Read an electrical-mobility sizer export with a configurable profile.

**Parameters**

- `profile` (`ProfileSource`) (default: `'smps-aim'`) — Import profile accepted by Instrument. The default AIM number export uses mobility diameter in metres and number concentration per decade of diameter in particles per cubic metre.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/mobility_sizer.py#L12-L22)

### particula.instruments.mobility_sizer.MobilitySizer.profile

*attribute* · *class attribute* · *instance attribute*

```python
profile: ProfileSource = 'smps-aim'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/mobility_sizer.py#L22-L22)

### particula.instruments.mobility_sizer.MobilitySizer._products

*attribute* · *class attribute* · *instance attribute*

```python
_products: dict[str, Measurement] = field(default_factory=dict, init=False, repr=False)
```

Inherited from: `particula.instruments.instrument.Instrument`

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L51-L53)

### particula.instruments.mobility_sizer.MobilitySizer.deployment

*attribute* · *class attribute* · *instance attribute*

```python
deployment: Deployment | None = field(default=None, kw_only=True)
```

Inherited from: `particula.instruments.instrument.Instrument`

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L46-L46)

### particula.instruments.mobility_sizer.MobilitySizer.reader

*attribute* · *class attribute* · *instance attribute*

```python
reader: str = field(default='delimited', kw_only=True)
```

Inherited from: `particula.instruments.instrument.Instrument`

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L50-L50)

### particula.instruments.mobility_sizer.MobilitySizer.registry

*attribute* · *class attribute* · *instance attribute*

```python
registry: OperationRegistry = field(default_factory=OperationRegistry, kw_only=True)
```

Inherited from: `particula.instruments.instrument.Instrument`

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L47-L49)

### particula.instruments.mobility_sizer.MobilitySizer.__init__

*method*

```python
def __init__(profile: ProfileSource = 'smps-aim', *, deployment: Deployment | None = None, registry: OperationRegistry = OperationRegistry(), reader: str = 'delimited') -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/mobility_sizer.py#L0-L0)

### particula.instruments.mobility_sizer.MobilitySizer.__post_init__

*method*

```python
def __post_init__() -> None
```

Inherited from: `particula.instruments.instrument.Instrument`

Resolve the supplied profile before reading any sources.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L55-L60)

### particula.instruments.mobility_sizer.MobilitySizer.available_operations

*method*

```python
def available_operations(as_product: str) -> dict[str, dict]
```

Inherited from: `particula.instruments.instrument.Instrument`

Describe registered operations compatible with a bound product.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L138-L140)

### particula.instruments.mobility_sizer.MobilitySizer.compatible_product

*method*

```python
def compatible_product(contract: FieldContract) -> Measurement
```

Inherited from: `particula.instruments.instrument.Instrument`

Choose a unique product that can fill a physical input role.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L121-L136)

### particula.instruments.mobility_sizer.MobilitySizer.process

*method*

```python
def process(operation: str, version: str) -> MeasurementProcess
```

Inherited from: `particula.instruments.instrument.Instrument`

Look up a named measurement operation for explicit execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L146-L148)

### particula.instruments.mobility_sizer.MobilitySizer.product

*method*

```python
def product(name: str) -> Measurement
```

Inherited from: `particula.instruments.instrument.Instrument`

Return the named product previously read for this instrument.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L117-L119)

### particula.instruments.mobility_sizer.MobilitySizer.read

*method*

```python
def read(source: str | PathLike[str], *, as_product: str | None = None, **limits: int) -> Measurement
```

Inherited from: `particula.instruments.instrument.Instrument`

Read one export into memory using this instrument's profile.

**Parameters**

- `source` (`str | PathLike[str]`) — Path to the delimited instrument export.
- `as_product` (`str | None`) (default: `None`) — Optional unique name for later role binding.
- `**limits` (`int`) (default: `{}`) — Optional chunk, record and batch limits accepted by MeasurementReader.

**Returns**

- (`Measurement`) — Measurement with scans in the profile's output units, source
- (`Measurement`) — diagnostics and the import manifest.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L62-L115)

### particula.instruments.mobility_sizer.MobilitySizer.register_process

*method*

```python
def register_process(process: MeasurementProcess) -> None
```

Inherited from: `particula.instruments.instrument.Instrument`

Expose a trusted versioned process on this instrument's registry.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L142-L144)

## particula.instruments.mobility_sizer.read_mobility_sizer

*function*

```python
def read_mobility_sizer(source: str | PathLike[str], *, profile: ProfileSource = 'smps-aim', **limits: int) -> MobilityNumberSpectrum
```

Read number spectra and verify the electrical-mobility diameter axis.

**Parameters**

- `source` (`str | PathLike[str]`) — Path to the delimited sizer export.
- `profile` (`ProfileSource`) (default: `'smps-aim'`) — Built-in profile ID, JSON or YAML file path, or profile mapping describing the spectrum and diameter axis.
- `**limits` (`int`) (default: `{}`) — Optional MeasurementReader chunk, record and batch limits.

**Returns**

- (`MobilityNumberSpectrum`) — Number concentration per decade of mobility diameter, with each
- (`MobilityNumberSpectrum`) — scan linked to its diameter grid and declared output units.

**Raises**

- `ValueError` — The profile produces a different measurement type.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/mobility_sizer.py#L25-L51)
