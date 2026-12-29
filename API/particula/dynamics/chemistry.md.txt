# particula.dynamics.chemistry

*module*

Native, phase-qualified gas reaction mechanisms.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/__init__.py#L1-L1)

## particula.dynamics.chemistry.ReactionMechanism

*class* · *dataclass*

```python
class ReactionMechanism
```

Re-exported from: `particula.dynamics.chemistry.mechanism`

Closed reaction mechanism, independent of storage order and solver.

Construct with a version-1 Python mapping or load its JSON/YAML equivalent.
Version 2 admits explicit particle materials and reactive gas uptake.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L324-L486)

### particula.dynamics.chemistry.ReactionMechanism.declared_masses

*attribute* · *instance attribute*

```python
declared_masses: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L334-L334)

### particula.dynamics.chemistry.ReactionMechanism.reactions

*attribute* · *instance attribute*

```python
reactions: tuple[Reaction, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L333-L333)

### particula.dynamics.chemistry.ReactionMechanism.species

*attribute* · *instance attribute*

```python
species: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L332-L332)

### particula.dynamics.chemistry.ReactionMechanism.version

*attribute* · *instance attribute*

```python
version: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L335-L335)

### particula.dynamics.chemistry.ReactionMechanism.__init__

*method*

```python
def __init__(record: dict)
```

Validate the versioned fields and copy the reaction definitions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L337-L378)

### particula.dynamics.chemistry.ReactionMechanism._validate_balances

*method*

```python
def _validate_balances(masses)
```

Check every known net element and mass balance before assembly.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L416-L438)

### particula.dynamics.chemistry.ReactionMechanism.bind

*method*

```python
def bind(gas, overrides=None)
```

Resolve gas identities using exact names and explicit overrides.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L440-L452)

### particula.dynamics.chemistry.ReactionMechanism.bind_resolved

*method*

```python
def bind_resolved(aerosol, particle_columns, gas_overrides=None)
```

Bind explicit material columns and gas names in resolved state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L454-L464)

### particula.dynamics.chemistry.ReactionMechanism.bind_statistical

*method*

```python
def bind_statistical(aerosol, particle_columns, gas_overrides=None)
```

Bind dry material and liquid water lanes for statistical chemistry.

**Parameters**

- `aerosol` — Native aggregate with statistical particles.
- `particle_columns` — Mechanism particle IDs mapped to zero-based dry columns, with liquid water available after all dry materials.
- `gas_overrides` (default: `None`) — Optional gas IDs mapped to simulation gas names.

**Returns**

- StatisticalBinding with the ordered material registry and rates.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L466-L486)

### particula.dynamics.chemistry.ReactionMechanism.from_dict

*method* · *classmethod*

```python
def from_dict(record)
```

Validate and detach native Python mechanism data.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L380-L383)

### particula.dynamics.chemistry.ReactionMechanism.load

*method* · *classmethod*

```python
def load(path)
```

Read a native .json, .yaml or .yml file with unique mapping keys.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L400-L403)

### particula.dynamics.chemistry.ReactionMechanism.save

*method*

```python
def save(path)
```

Write a normalized native mechanism file.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L405-L414)

### particula.dynamics.chemistry.ReactionMechanism.to_dict

*method*

```python
def to_dict()
```

Return a detached, normalized representation for interchange.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L385-L398)

**Modules**

- `particula.dynamics.chemistry._resolved_device_opt`
- `particula.dynamics.chemistry.adapter`
- `particula.dynamics.chemistry.binding`
- `particula.dynamics.chemistry.catalog`
- `particula.dynamics.chemistry.device`
- `particula.dynamics.chemistry.discovery`
- `particula.dynamics.chemistry.gas_budget`
- `particula.dynamics.chemistry.inference`
- `particula.dynamics.chemistry.mechanism`
- `particula.dynamics.chemistry.ncar`
- `particula.dynamics.chemistry.observations`
- `particula.dynamics.chemistry.process`
- `particula.dynamics.chemistry.resolved`
- `particula.dynamics.chemistry.resolved_adapter`
- `particula.dynamics.chemistry.resolved_binding`
- `particula.dynamics.chemistry.resolved_device`
- `particula.dynamics.chemistry.statistical`
- `particula.dynamics.chemistry.statistical_adapter`
