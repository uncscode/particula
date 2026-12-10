# particula.particles.statistical_particle_data_builder

*module*

Build a native statistical population from independently fitted boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data_builder.py#L1-L1)

## particula.particles.statistical_particle_data_builder.StatisticalParticleDataBuilder

*class*

```python
class StatisticalParticleDataBuilder
```

Assemble fitted boxes with a common dry-material registry.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data_builder.py#L15-L110)

### particula.particles.statistical_particle_data_builder.StatisticalParticleDataBuilder._boxes

*attribute* · *instance attribute*

```python
_boxes: tuple[StatisticalParticleBox, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data_builder.py#L20-L20)

### particula.particles.statistical_particle_data_builder.StatisticalParticleDataBuilder._buffer_capacity

*attribute* · *instance attribute*

```python
_buffer_capacity = 384
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data_builder.py#L24-L24)

### particula.particles.statistical_particle_data_builder.StatisticalParticleDataBuilder._capacity

*attribute* · *instance attribute*

```python
_capacity = 512
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data_builder.py#L23-L23)

### particula.particles.statistical_particle_data_builder.StatisticalParticleDataBuilder._species

*attribute* · *instance attribute*

```python
_species: tuple[str, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data_builder.py#L21-L21)

### particula.particles.statistical_particle_data_builder.StatisticalParticleDataBuilder._volume

*attribute* · *instance attribute*

```python
_volume: np.ndarray | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data_builder.py#L22-L22)

### particula.particles.statistical_particle_data_builder.StatisticalParticleDataBuilder.__init__

*method*

```python
def __init__() -> None
```

Start with 512 core and 384 buffer rows per box.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data_builder.py#L18-L24)

### particula.particles.statistical_particle_data_builder.StatisticalParticleDataBuilder.build

*method*

```python
def build() -> StatisticalParticleData
```

Assemble and validate the CPU statistical population.

**Returns**

- (`StatisticalParticleData`) — Population retaining the supplied boxes by identity and owning its
- (`StatisticalParticleData`) — volume array.

**Raises**

- `ValueError` — Volume is missing or the constructed representation
fails validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data_builder.py#L88-L110)

### particula.particles.statistical_particle_data_builder.StatisticalParticleDataBuilder.set_boxes

*method*

```python
def set_boxes(boxes: Sequence[StatisticalParticleBox]) -> Self
```

Retain fitted box objects in physical box order.

**Parameters**

- `boxes` (`Sequence[StatisticalParticleBox]`) — Sequence of fitted boxes sharing ordered materials and densities.

**Returns**

- (`Self`) — This builder for chaining.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data_builder.py#L26-L37)

### particula.particles.statistical_particle_data_builder.StatisticalParticleDataBuilder.set_capacity

*method*

```python
def set_capacity(core: int, buffer: int = 384) -> Self
```

Set separate row budgets for the core population and the buffer.

**Parameters**

- `core` (`int`) — Maximum number of core statistical rows per box.
- `buffer` (`int`) (default: `384`) — Maximum number of buffered rows per box.

**Returns**

- (`Self`) — This builder for chaining.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data_builder.py#L74-L86)

### particula.particles.statistical_particle_data_builder.StatisticalParticleDataBuilder.set_species

*method*

```python
def set_species(species: Sequence[str]) -> Self
```

Bind names to the dry material columns of every box.

**Parameters**

- `species` (`Sequence[str]`) — Dry material names in fitted column order; water is stored separately.

**Returns**

- (`Self`) — This builder for chaining.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data_builder.py#L39-L50)

### particula.particles.statistical_particle_data_builder.StatisticalParticleDataBuilder.set_volume

*method*

```python
def set_volume(volume, units: str = 'm^3') -> Self
```

Convert the represented air volume to cubic metres.

**Parameters**

- `volume` — Scalar or per-box represented air volume in the supplied units.
- `units` (`str`) (default: `'m^3'`) — Volume unit recognized by the unit converter; defaults to m³.

**Returns**

- (`Self`) — This builder for chaining. Scalar volume is broadcast when
- (`Self`) — building.

**Raises**

- `ImportError` — A unit other than ``m^3`` requires optional Pint.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_particle_data_builder.py#L52-L72)
