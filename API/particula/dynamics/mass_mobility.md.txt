# particula.dynamics.mass_mobility

*module*

Mass–mobility relations for neutral wall loss and Brownian encounters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L1-L1)

## particula.dynamics.mass_mobility.MassMobility

*class* · *dataclass*

```python
class MassMobility
```

Specify a power law for one population of aggregates.

The relation m/m₀ = (Dₘ/D₀)ˣ uses total mass per particle, including
coatings. Supply a calibration valid over the simulated mass range.
A single measurement fixes the scale but cannot determine x.

**Attributes**

- `reference_mass` (`float`) — Positive mass m₀ of one particle [kg].
- `reference_diameter` (`float`) — Positive mobility diameter D₀ at m₀ [m].
- `exponent` (`float`) — Positive mass–mobility exponent x [dimensionless].

> **References**
>
> Song et al. (2022), Table 2, doi:10.5194/amt-15-3513-2022.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L13-L69)

### particula.dynamics.mass_mobility.MassMobility.exponent

*attribute* · *instance attribute*

```python
exponent: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L32-L32)

### particula.dynamics.mass_mobility.MassMobility.reference_diameter

*attribute* · *instance attribute*

```python
reference_diameter: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L31-L31)

### particula.dynamics.mass_mobility.MassMobility.reference_mass

*attribute* · *instance attribute*

```python
reference_mass: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L30-L30)

### particula.dynamics.mass_mobility.MassMobility.__init__

*method*

```python
def __init__(reference_mass: float, reference_diameter: float, exponent: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L0-L0)

### particula.dynamics.mass_mobility.MassMobility.__post_init__

*method*

```python
def __post_init__() -> None
```

Store finite positive real scalars for reproducible CPU restart.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L34-L44)

### particula.dynamics.mass_mobility.MassMobility.radius

*method*

```python
def radius(mass: NDArray[np.float64]) -> NDArray[np.float64]
```

Return mobility radii [m] for positive particle masses [kg].

**Parameters**

- `mass` (`NDArray[np.float64]`) — Total mass per material row, without count weighting.

**Raises**

- `ValueError` — If the mass or computed radius is invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L46-L69)

## particula.dynamics.mass_mobility.MobilityBuilder

*class*

```python
class MobilityBuilder(BuilderABC)
```

Bases: `particula.abc_builder.BuilderABC`

Accept an optional mass–mobility relation alongside required keys.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L94-L118)

### particula.dynamics.mass_mobility.MobilityBuilder.mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
mobility_diameter: MassMobility | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L97-L97)

### particula.dynamics.mass_mobility.MobilityBuilder.required_parameters

*attribute* · *instance attribute*

```python
required_parameters = required_parameters or []
```

Inherited from: `particula.abc_builder.BuilderABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L51-L51)

### particula.dynamics.mass_mobility.MobilityBuilder.check_keys

*method*

```python
def check_keys(parameters: dict) -> None
```

Allow the optional relation alongside required parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L107-L111)

### particula.dynamics.mass_mobility.MobilityBuilder.set_mobility_diameter

*method*

```python
def set_mobility_diameter(mobility_diameter: MassMobility | None) -> Self
```

Set the calibration or restore volume-equivalent transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L99-L105)

### particula.dynamics.mass_mobility.MobilityBuilder.set_parameters

*method*

```python
def set_parameters(parameters: dict) -> Self
```

Read the relation and required process parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L113-L118)

### particula.dynamics.mass_mobility.MobilityBuilder.__init__

*method*

```python
def __init__(required_parameters: Optional[list[str]] = None) -> None
```

Inherited from: `particula.abc_builder.BuilderABC`

Initialize builder with required parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L49-L51)

### particula.dynamics.mass_mobility.MobilityBuilder.build

*method* · *abstract*

```python
def build() -> Any
```

Inherited from: `particula.abc_builder.BuilderABC`

Build and return the strategy object with the set parameters.

**Returns**

- `Any` (`Any`) — The built strategy object.

**Examples**

```py
builder = Builder()
strategy = builder.build()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L153-L165)

### particula.dynamics.mass_mobility.MobilityBuilder.pre_build_check

*method*

```python
def pre_build_check() -> None
```

Inherited from: `particula.abc_builder.BuilderABC`

Check if all required attribute parameters are set before building.

**Raises**

- `ValueError` — If any required parameter is missing.

**Examples**

```py
builder = Builder()
builder.pre_build_check()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L132-L151)

## particula.dynamics.mass_mobility.MobilityStrategy

*class*

```python
class MobilityStrategy
```

Keep the optional relation out of legacy CPU checkpoint identities.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L78-L91)

### particula.dynamics.mass_mobility.MobilityStrategy._mobility_diameter

*attribute* · *class attribute* · *instance attribute*

```python
_mobility_diameter: MassMobility | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L81-L81)

### particula.dynamics.mass_mobility.MobilityStrategy.mobility_diameter

*property*

```python
mobility_diameter: MassMobility | None
```

Return the calibration, or None for volume-equivalent spheres.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L89-L91)

### particula.dynamics.mass_mobility.MobilityStrategy._set_mobility

*method*

```python
def _set_mobility(relation: MassMobility | None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L83-L86)

## particula.dynamics.mass_mobility._validate_relation

*function*

```python
def _validate_relation(value: MassMobility | None) -> None
```

Require an immutable, checkpointable calibration.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/mass_mobility.py#L72-L75)
