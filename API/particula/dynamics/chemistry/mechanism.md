# particula.dynamics.chemistry.mechanism

*module*

Versioned native mechanism records for irreversible gas mass action.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L1-L1)

## particula.dynamics.chemistry.mechanism.MCM_SPECIES_PREFIX

*attribute* · *module attribute*

```python
MCM_SPECIES_PREFIX = 'mcm-species-correction:'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L11-L11)

## particula.dynamics.chemistry.mechanism.Reaction

*class* · *dataclass*

```python
class Reaction
```

Validated immutable reaction with SI molar coefficients.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L103-L220)

### particula.dynamics.chemistry.mechanism.Reaction.coefficient

*attribute* · *instance attribute*

```python
coefficient: float | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L112-L112)

### particula.dynamics.chemistry.mechanism.Reaction.diffusion_m2_per_s

*attribute* · *class attribute* · *instance attribute*

```python
diffusion_m2_per_s: float | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L116-L116)

### particula.dynamics.chemistry.mechanism.Reaction.energy

*attribute* · *instance attribute*

```python
energy: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L114-L114)

### particula.dynamics.chemistry.mechanism.Reaction.exponent

*attribute* · *instance attribute*

```python
exponent: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L113-L113)

### particula.dynamics.chemistry.mechanism.Reaction.law

*attribute* · *instance attribute*

```python
law: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L111-L111)

### particula.dynamics.chemistry.mechanism.Reaction.name

*attribute* · *instance attribute*

```python
name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L107-L107)

### particula.dynamics.chemistry.mechanism.Reaction.orders

*attribute* · *instance attribute*

```python
orders: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L110-L110)

### particula.dynamics.chemistry.mechanism.Reaction.products

*attribute* · *instance attribute*

```python
products: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L109-L109)

### particula.dynamics.chemistry.mechanism.Reaction.reactants

*attribute* · *instance attribute*

```python
reactants: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L108-L108)

### particula.dynamics.chemistry.mechanism.Reaction.reference_temperature

*attribute* · *instance attribute*

```python
reference_temperature: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L115-L115)

### particula.dynamics.chemistry.mechanism.Reaction.__init__

*method*

```python
def __init__(name: str, reactants: tuple, products: tuple, orders: tuple, law: str, coefficient: float | None, exponent: float, energy: float, reference_temperature: float, diffusion_m2_per_s: float | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L0-L0)

### particula.dynamics.chemistry.mechanism.Reaction.parse

*method* · *classmethod*

```python
def parse(record, names)
```

Check a reaction against the declared species and SI units.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L118-L174)

### particula.dynamics.chemistry.mechanism.Reaction.signed_coefficients

*method*

```python
def signed_coefficients()
```

Return affected species and net molecular counts per reaction.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L176-L183)

### particula.dynamics.chemistry.mechanism.Reaction.to_dict

*method*

```python
def to_dict()
```

Serialize reaction orders and rate parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L195-L220)

### particula.dynamics.chemistry.mechanism.Reaction.validate_masses

*method*

```python
def validate_masses(signed, masses)
```

Check closed mass balance when every net participant has a mass.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L185-L193)

## particula.dynamics.chemistry.mechanism.ReactionMechanism

*class* · *dataclass*

```python
class ReactionMechanism
```

Closed reaction mechanism, independent of storage order and solver.

Construct with a version-1 Python mapping or load its JSON/YAML equivalent.
Version 2 admits explicit particle materials and reactive gas uptake.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L355-L518)

### particula.dynamics.chemistry.mechanism.ReactionMechanism.declared_masses

*attribute* · *instance attribute*

```python
declared_masses: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L365-L365)

### particula.dynamics.chemistry.mechanism.ReactionMechanism.reactions

*attribute* · *instance attribute*

```python
reactions: tuple[Reaction, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L364-L364)

### particula.dynamics.chemistry.mechanism.ReactionMechanism.species

*attribute* · *instance attribute*

```python
species: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L363-L363)

### particula.dynamics.chemistry.mechanism.ReactionMechanism.version

*attribute* · *instance attribute*

```python
version: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L366-L366)

### particula.dynamics.chemistry.mechanism.ReactionMechanism.__init__

*method*

```python
def __init__(record: dict)
```

Validate the versioned fields and copy the reaction definitions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L368-L410)

### particula.dynamics.chemistry.mechanism.ReactionMechanism._validate_balances

*method*

```python
def _validate_balances(masses)
```

Check every known net element and mass balance before assembly.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L448-L470)

### particula.dynamics.chemistry.mechanism.ReactionMechanism.bind

*method*

```python
def bind(gas, overrides=None)
```

Resolve gas identities using exact names and explicit overrides.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L472-L484)

### particula.dynamics.chemistry.mechanism.ReactionMechanism.bind_resolved

*method*

```python
def bind_resolved(aerosol, particle_columns, gas_overrides=None)
```

Bind explicit material columns and gas names in resolved state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L486-L496)

### particula.dynamics.chemistry.mechanism.ReactionMechanism.bind_statistical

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L498-L518)

### particula.dynamics.chemistry.mechanism.ReactionMechanism.from_dict

*method* · *classmethod*

```python
def from_dict(record)
```

Validate and detach native Python mechanism data.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L412-L415)

### particula.dynamics.chemistry.mechanism.ReactionMechanism.load

*method* · *classmethod*

```python
def load(path)
```

Read a native .json, .yaml or .yml file with unique mapping keys.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L432-L435)

### particula.dynamics.chemistry.mechanism.ReactionMechanism.save

*method*

```python
def save(path)
```

Write a normalized native mechanism file.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L437-L446)

### particula.dynamics.chemistry.mechanism.ReactionMechanism.to_dict

*method*

```python
def to_dict()
```

Return a detached, normalized representation for interchange.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L417-L430)

## particula.dynamics.chemistry.mechanism._MechanismLoader

*class*

```python
class _MechanismLoader(yaml.SafeLoader)
```

Bases: `yaml.SafeLoader`

Preserve duplicate-key diagnostics for scientific input.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L23-L24)

## particula.dynamics.chemistry.mechanism._catalog

*function*

```python
def _catalog(catalog, phases)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L317-L339)

## particula.dynamics.chemistry.mechanism._check_ho2_self

*function*

```python
def _check_ho2_self(reactions, version)
```

Disallow mixing host-only rates with portable rate laws.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L223-L237)

## particula.dynamics.chemistry.mechanism._check_isolated

*function*

```python
def _check_isolated(reaction, version, count)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L253-L284)

## particula.dynamics.chemistry.mechanism._check_phases

*function*

```python
def _check_phases(reaction)
```

Restrict the kinetic collision law to one gas and particle products.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L287-L314)

## particula.dynamics.chemistry.mechanism._check_photolysis_network

*function*

```python
def _check_photolysis_network(reactions)
```

Reserve catalog IDs for the isolated, source-locked path.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L240-L250)

## particula.dynamics.chemistry.mechanism._counts

*function*

```python
def _counts(values, names, label, *, minimum)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L66-L76)

## particula.dynamics.chemistry.mechanism._declared_masses

*function*

```python
def _declared_masses(catalog)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L342-L352)

## particula.dynamics.chemistry.mechanism._fields

*function*

```python
def _fields(value, required, optional=())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L51-L57)

## particula.dynamics.chemistry.mechanism._number

*function*

```python
def _number(value, name)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L60-L63)

## particula.dynamics.chemistry.mechanism._read_mapping

*function*

```python
def _read_mapping(path)
```

Read JSON or YAML without silently discarding duplicate keys.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L36-L48)

## particula.dynamics.chemistry.mechanism._unique

*function*

```python
def _unique(pairs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L14-L20)

## particula.dynamics.chemistry.mechanism._units

*function*

```python
def _units(order)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L79-L86)

## particula.dynamics.chemistry.mechanism._uptake_parameters

*function*

```python
def _uptake_parameters(rate)
```

Read a probability and optional gas diffusivity in m²/s.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L89-L100)

## particula.dynamics.chemistry.mechanism._yaml_mapping

*function*

```python
def _yaml_mapping(loader, node)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/mechanism.py#L27-L28)
