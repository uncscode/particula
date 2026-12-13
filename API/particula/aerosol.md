# particula.aerosol

*module*

Identity-preserving aggregate of native CPU aerosol data.

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol.py#L1-L1)

## particula.aerosol._ParticleT

*attribute* · *module attribute*

```python
_ParticleT = TypeVar('_ParticleT', bound=ParticleData | StatisticalParticleData, default=ParticleData)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol.py#L16-L20)

## particula.aerosol.Aerosol

*class*

```python
class Aerosol(Generic[_ParticleT])
```

Bases: ``

Hold particle, gas and environment containers without copying.

Array mutation remains caller-owned. Processes must revalidate their
physical and chemical requirements. Construction never transfers data or
rebinds prepared execution state.

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol.py#L23-L218)

### particula.aerosol.Aerosol._fields

*attribute* · *instance attribute*

```python
_fields = fields
```

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol.py#L53-L53)

### particula.aerosol.Aerosol.environment

*property* · *writable*

```python
environment: EnvironmentData
```

Return the held environment container by identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol.py#L94-L96)

### particula.aerosol.Aerosol.fields

*property*

```python
fields: ExtensionFields
```

Return registered persistent extension storage by identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol.py#L59-L63)

### particula.aerosol.Aerosol.gas

*property* · *writable*

```python
gas: GasData
```

Return the held full gas container by identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol.py#L82-L84)

### particula.aerosol.Aerosol.particles

*property* · *writable*

```python
particles: _ParticleT
```

Return the ordinary or statistical CPU population by identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol.py#L66-L68)

### particula.aerosol.Aerosol.__init__

*method*

```python
def __init__(particles: _ParticleT, gas: GasData, environment: EnvironmentData, fields: ExtensionFields | None = None) -> None
```

Validate the complete triple before retaining supplied identities.

**Parameters**

- `particles` (`_ParticleT`) — Tagged ordinary or statistical CPU particle storage.
- `gas` (`GasData`) — Full ordered CPU gas storage, including inert species.
- `environment` (`EnvironmentData`) — CPU environment with one ratio lane per gas species.
- `fields` (`ExtensionFields | None`) (default: `None`) — Optional registered extension fields for this layout.

**Raises**

- `TypeError` — If a container has the wrong type.
- `ValueError` — If structure or particle representation is invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol.py#L31-L56)

### particula.aerosol.Aerosol.__str__

*method*

```python
def __str__() -> str
```

Summarize the current three containers.

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol.py#L216-L218)

### particula.aerosol.Aerosol._bind_data

*method*

```python
def _bind_data(particles: _ParticleT, gas: GasData, environment: EnvironmentData) -> None
```

Check extension fields before publishing a validated triple.

**Parameters**

- `particles` (`_ParticleT`) — Validated particle representation.
- `gas` (`GasData`) — Gas data matching the particles and environment.
- `environment` (`EnvironmentData`) — Forcing with compatible box and gas axes.

**Raises**

- `ValueError` — Existing extension fields do not match the layout.

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol.py#L187-L214)

### particula.aerosol.Aerosol._from_restored_statistical

*method* · *staticmethod*

```python
def _from_restored_statistical(particles: StatisticalParticleData, gas: GasData, environment: EnvironmentData) -> Aerosol[StatisticalParticleData]
```

Bind the newly validated result of a statistical layout restore.

Only the prepared snapshot path may pass its detached restore result
here, before exposing it to any caller. The restore loop checks the
boxes as it computes their moments. Rebuilding those moments during
ordinary construction would repeat the full diameter quadrature.

**Parameters**

- `particles` (`StatisticalParticleData`) — Freshly restored and validated statistical boxes.
- `gas` (`GasData`) — Detached gas data in the prepared species order.
- `environment` (`EnvironmentData`) — Detached forcing for the same boxes.

**Returns**

- (`Aerosol[StatisticalParticleData]`) — An independent CPU snapshot with empty extension fields.

**Raises**

- `ValueError` — The container dimensions disagree.

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol.py#L157-L185)

### particula.aerosol.Aerosol._replace_data

*method*

```python
def _replace_data(particles: _ParticleT, gas: GasData, environment: EnvironmentData) -> None
```

Publish candidate containers after all representation and field
checks.

**Parameters**

- `particles` (`_ParticleT`) — Tagged ordinary or statistical CPU population, retained by identity.
- `gas` (`GasData`) — Ordered gas container to retain.
- `environment` (`EnvironmentData`) — Environment matching the box and gas dimensions.

**Raises**

- `TypeError` — An input is not a supported CPU container.
- `ValueError` — The particle representation, shared dimensions or
registered fields are incompatible.

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol.py#L132-L155)

### particula.aerosol.Aerosol.replace_data

*method*

```python
def replace_data(particles: _ParticleT, gas: GasData, environment: EnvironmentData) -> None
```

Publish a complete candidate triple only after read-only admission.

**Parameters**

- `particles` (`_ParticleT`) — Ordinary or statistical CPU population, held by identity.
- `gas` (`GasData`) — Full ordered gas data, retained by identity.
- `environment` (`EnvironmentData`) — Matching per-box environment, retained by identity.

**Raises**

- `TypeError` — If a supplied container has the wrong type.
- `ValueError` — If structure or particle representation is invalid.

Rejection leaves old and candidate state unchanged. Same-object
replacements revalidate current data. Success selects supplied state;
it neither conserves/rescales inventory nor rebinds GPU resources.
This is validation atomicity, not a concurrent-access guarantee.

[View source](https://github.com/uncscode/particula/blob/main/particula/aerosol.py#L105-L130)
