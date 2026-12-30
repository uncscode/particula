# particula.instruments.particle_counter

*module*

Import particle detector count rates and associated logger channels.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/particle_counter.py#L1-L1)

## particula.instruments.particle_counter.ParticleCounter

*class* · *dataclass*

```python
class ParticleCounter(Instrument)
```

Bases: `particula.instruments.instrument.Instrument`

Read a particle counter export with a configurable profile.

**Parameters**

- `profile` (`ProfileSource`) (default: `'cpc-3010'`) — Import profile accepted by Instrument. The default 3010 logger profile reports detector count rate in counts per second and logger temperature in kelvin.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/particle_counter.py#L12-L22)

### particula.instruments.particle_counter.ParticleCounter.profile

*attribute* · *class attribute* · *instance attribute*

```python
profile: ProfileSource = 'cpc-3010'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/particle_counter.py#L22-L22)

### particula.instruments.particle_counter.ParticleCounter._products

*attribute* · *class attribute* · *instance attribute*

```python
_products: dict[str, Measurement] = field(default_factory=dict, init=False, repr=False)
```

Inherited from: `particula.instruments.instrument.Instrument`

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L51-L53)

### particula.instruments.particle_counter.ParticleCounter.deployment

*attribute* · *class attribute* · *instance attribute*

```python
deployment: Deployment | None = field(default=None, kw_only=True)
```

Inherited from: `particula.instruments.instrument.Instrument`

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L46-L46)

### particula.instruments.particle_counter.ParticleCounter.reader

*attribute* · *class attribute* · *instance attribute*

```python
reader: str = field(default='delimited', kw_only=True)
```

Inherited from: `particula.instruments.instrument.Instrument`

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L50-L50)

### particula.instruments.particle_counter.ParticleCounter.registry

*attribute* · *class attribute* · *instance attribute*

```python
registry: OperationRegistry = field(default_factory=OperationRegistry, kw_only=True)
```

Inherited from: `particula.instruments.instrument.Instrument`

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L47-L49)

### particula.instruments.particle_counter.ParticleCounter.__init__

*method*

```python
def __init__(profile: ProfileSource = 'cpc-3010', *, deployment: Deployment | None = None, registry: OperationRegistry = OperationRegistry(), reader: str = 'delimited') -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/particle_counter.py#L0-L0)

### particula.instruments.particle_counter.ParticleCounter.__post_init__

*method*

```python
def __post_init__() -> None
```

Inherited from: `particula.instruments.instrument.Instrument`

Resolve the supplied profile before reading any sources.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L55-L60)

### particula.instruments.particle_counter.ParticleCounter.available_operations

*method*

```python
def available_operations(as_product: str) -> dict[str, dict]
```

Inherited from: `particula.instruments.instrument.Instrument`

Describe registered operations compatible with a bound product.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L138-L140)

### particula.instruments.particle_counter.ParticleCounter.compatible_product

*method*

```python
def compatible_product(contract: FieldContract) -> Measurement
```

Inherited from: `particula.instruments.instrument.Instrument`

Choose a unique product that can fill a physical input role.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L121-L136)

### particula.instruments.particle_counter.ParticleCounter.process

*method*

```python
def process(operation: str, version: str) -> MeasurementProcess
```

Inherited from: `particula.instruments.instrument.Instrument`

Look up a named measurement operation for explicit execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L146-L148)

### particula.instruments.particle_counter.ParticleCounter.product

*method*

```python
def product(name: str) -> Measurement
```

Inherited from: `particula.instruments.instrument.Instrument`

Return the named product previously read for this instrument.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L117-L119)

### particula.instruments.particle_counter.ParticleCounter.read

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

### particula.instruments.particle_counter.ParticleCounter.register_process

*method*

```python
def register_process(process: MeasurementProcess) -> None
```

Inherited from: `particula.instruments.instrument.Instrument`

Expose a trusted versioned process on this instrument's registry.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/instrument.py#L142-L144)

## particula.instruments.particle_counter.read_particle_counter

*function*

```python
def read_particle_counter(source: str | PathLike[str], *, profile: ProfileSource = 'cpc-3010', **limits: int) -> ParticleCountRate
```

Read a particle counter export and verify its count-rate field.

**Parameters**

- `source` (`str | PathLike[str]`) — Path to the delimited counter export.
- `profile` (`ProfileSource`) (default: `'cpc-3010'`) — Built-in profile ID, JSON or YAML file path, or profile mapping describing the detector channels and their units.
- `**limits` (`int`) (default: `{}`) — Optional MeasurementReader chunk, record and batch limits.

**Returns**

- (`ParticleCountRate`) — Count-rate scans in the profile's output units with source diagnostics.

**Raises**

- `ValueError` — The profile produces a different measurement type.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/particle_counter.py#L25-L54)
