# particula.dynamics.chemistry.resolved_binding

*module*

Immutable physical layout for bulk material reactions and gas uptake.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_binding.py#L1-L1)

## particula.dynamics.chemistry.resolved_binding.ResolvedBinding

*class* · *dataclass*

```python
class ResolvedBinding
```

Reaction columns follow all gas lanes, then all particle material lanes.

Densities are kg/m³ of material and molar masses are kg/mol. Unmapped
material contributes to geometry without participating in any reaction.
When diffusion is enabled, transport holds (D in m²/s, summed gamma)
per gas lane. Zero D denotes a lane without a diffusion correction.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_binding.py#L87-L225)

### particula.dynamics.chemistry.resolved_binding.ResolvedBinding.density

*attribute* · *instance attribute*

```python
density: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_binding.py#L100-L100)

### particula.dynamics.chemistry.resolved_binding.ResolvedBinding.gas_masses

*attribute* · *instance attribute*

```python
gas_masses: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_binding.py#L99-L99)

### particula.dynamics.chemistry.resolved_binding.ResolvedBinding.gas_names

*attribute* · *instance attribute*

```python
gas_names: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_binding.py#L98-L98)

### particula.dynamics.chemistry.resolved_binding.ResolvedBinding.indices

*attribute* · *instance attribute*

```python
indices: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_binding.py#L102-L102)

### particula.dynamics.chemistry.resolved_binding.ResolvedBinding.kinds

*attribute* · *instance attribute*

```python
kinds: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_binding.py#L106-L106)

### particula.dynamics.chemistry.resolved_binding.ResolvedBinding.mechanism

*attribute* · *instance attribute*

```python
mechanism: ReactionMechanism
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_binding.py#L97-L97)

### particula.dynamics.chemistry.resolved_binding.ResolvedBinding.net

*attribute* · *instance attribute*

```python
net: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_binding.py#L103-L103)

### particula.dynamics.chemistry.resolved_binding.ResolvedBinding.orders

*attribute* · *instance attribute*

```python
orders: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_binding.py#L104-L104)

### particula.dynamics.chemistry.resolved_binding.ResolvedBinding.parameters

*attribute* · *instance attribute*

```python
parameters: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_binding.py#L105-L105)

### particula.dynamics.chemistry.resolved_binding.ResolvedBinding.particle_masses

*attribute* · *instance attribute*

```python
particle_masses: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_binding.py#L101-L101)

### particula.dynamics.chemistry.resolved_binding.ResolvedBinding.sources

*attribute* · *instance attribute*

```python
sources: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_binding.py#L107-L107)

### particula.dynamics.chemistry.resolved_binding.ResolvedBinding.transport

*attribute* · *class attribute* · *instance attribute*

```python
transport: tuple = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_binding.py#L108-L108)

### particula.dynamics.chemistry.resolved_binding.ResolvedBinding.__init__

*method*

```python
def __init__(mechanism: ReactionMechanism, gas_names: tuple, gas_masses: tuple, density: tuple, particle_masses: tuple, indices: tuple, net: tuple, orders: tuple, parameters: tuple, kinds: tuple, sources: tuple, transport: tuple = ()) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_binding.py#L0-L0)

### particula.dynamics.chemistry.resolved_binding.ResolvedBinding.create

*method* · *classmethod*

```python
def create(mechanism, aerosol, particle_columns, gas_overrides)
```

Resolve names once and check units, stoichiometry and collisions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_binding.py#L110-L118)

### particula.dynamics.chemistry.resolved_binding.ResolvedBinding.from_materials

*method* · *classmethod*

```python
def from_materials(mechanism, gas, density, particle_columns, gas_overrides)
```

Compile shared gas and wet material metadata without solver nodes.

**Parameters**

- `mechanism` — Version-two particle reaction mechanism.
- `gas` — Ordered gas species and molar masses (kg/mol).
- `density` — Solver material densities (kg/m³), including inert lanes.
- `particle_columns` — Explicit mechanism ID to solver column mapping.
- `gas_overrides` — Optional mechanism ID to gas name mapping.

**Returns**

- Immutable reaction tables in solver column order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_binding.py#L120-L191)

### particula.dynamics.chemistry.resolved_binding.ResolvedBinding.validate

*method*

```python
def validate(aerosol)
```

Require the ordered metadata used at binding.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_binding.py#L193-L225)

## particula.dynamics.chemistry.resolved_binding._reaction_kinds

*function*

```python
def _reaction_kinds(mechanism, species, lanes, n_gas)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_binding.py#L53-L84)

## particula.dynamics.chemistry.resolved_binding._resolve_columns

*function*

```python
def _resolve_columns(species, materials, names, gas, particle_masses, declared, particle_columns, overrides)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_binding.py#L15-L50)
