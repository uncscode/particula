# particula.aerosol_builder

*module*

Fluent assembly of an identity-preserving native Aerosol.

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol_builder.py#L1-L1)

## particula.aerosol_builder.logger

*attribute* · *module attribute*

```python
logger = logging.getLogger('particula')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol_builder.py#L15-L15)

## particula.aerosol_builder.AerosolBuilder

*class*

```python
class AerosolBuilder(BuilderABC)
```

Bases: `particula.abc_builder.BuilderABC`

Retain three supplied CPU containers and validate them at build time.

No default containers, copies, species filtering, or physics configuration
are created. Repeated builds share the supplied data by identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol_builder.py#L18-L94)

### particula.aerosol_builder.AerosolBuilder.environment

*attribute* · *instance attribute*

```python
environment: EnvironmentData | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol_builder.py#L32-L32)

### particula.aerosol_builder.AerosolBuilder.gas

*attribute* · *instance attribute*

```python
gas: GasData | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol_builder.py#L31-L31)

### particula.aerosol_builder.AerosolBuilder.particles

*attribute* · *instance attribute*

```python
particles: ParticleData | StatisticalParticleData | BulkParticleData | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol_builder.py#L28-L30)

### particula.aerosol_builder.AerosolBuilder.required_parameters

*attribute* · *instance attribute*

```python
required_parameters = required_parameters or []
```

Inherited from: `particula.abc_builder.BuilderABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L51-L51)

### particula.aerosol_builder.AerosolBuilder.__init__

*method*

```python
def __init__() -> None
```

Require particles, gas, and environment for every build.

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol_builder.py#L25-L32)

### particula.aerosol_builder.AerosolBuilder.build

*method*

```python
def build() -> Aerosol[ParticleData | StatisticalParticleData | BulkParticleData]
```

Construct a fresh aggregate holding the exact supplied containers.

**Returns**

- (`Aerosol[ParticleData | StatisticalParticleData | BulkParticleData]`) — Native Aerosol after structural and representation admission.

**Raises**

- `ValueError` — If any component is missing or invalid.
- `TypeError` — If a supplied component has the wrong container type.

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol_builder.py#L74-L94)

### particula.aerosol_builder.AerosolBuilder.set_environment

*method*

```python
def set_environment(environment: EnvironmentData, environment_units: str | None = None) -> AerosolBuilder
```

Retain environment; optional builder-protocol units are ignored.

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol_builder.py#L63-L72)

### particula.aerosol_builder.AerosolBuilder.set_gas

*method*

```python
def set_gas(gas: GasData, gas_units: str | None = None) -> AerosolBuilder
```

Retain full gas data; optional builder-protocol units are ignored.

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol_builder.py#L54-L61)

### particula.aerosol_builder.AerosolBuilder.set_particles

*method*

```python
def set_particles(particles: ParticleData | StatisticalParticleData | BulkParticleData, particles_units: str | None = None) -> AerosolBuilder
```

Retain an ordinary, statistical or bulk CPU population.

**Parameters**

- `particles` (`ParticleData | StatisticalParticleData | BulkParticleData`) — Native particle container to retain by identity.
- `particles_units` (`str | None`) (default: `None`) — Optional builder-protocol units; the population already stores SI data.

**Returns**

- (`AerosolBuilder`) — This aerosol builder for chaining.

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol_builder.py#L34-L52)

### particula.aerosol_builder.AerosolBuilder.check_keys

*method*

```python
def check_keys(parameters: dict[str, Any]) -> None
```

Inherited from: `particula.abc_builder.BuilderABC`

Check if the keys are present and valid.

**Parameters**

- `parameters` (`dict[str, Any]`) — The parameters dictionary to check.

**Raises**

- `ValueError` — If any required key is missing or if trying to set
an invalid parameter.

**Examples**

```py
builder = Builder()
builder.check_keys({
    "parameter1": 1,
    "parameter2": 2,
})
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L53-L94)

### particula.aerosol_builder.AerosolBuilder.pre_build_check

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

### particula.aerosol_builder.AerosolBuilder.set_parameters

*method*

```python
def set_parameters(parameters: dict[str, Any]) -> BuilderABC
```

Inherited from: `particula.abc_builder.BuilderABC`

Set parameters from a dictionary, handling any '_units' suffix.

**Parameters**

- `parameters` (`dict[str, Any]`) — The parameters dictionary to set.

**Returns**

- `BuilderABC` (`BuilderABC`) — This builder object with the set parameters.

**Raises**

- `ValueError` — If any required key is missing.
- `Warning` — If using default units for any parameter.

**Examples**

```py
builder = Builder().set_parameters({
    "parameter1": 1,
    "parameter2": 2,
    "parameter2_units": "K",
})
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L96-L130)
