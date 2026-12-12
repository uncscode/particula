# particula.dynamics.chemistry.statistical_adapter

*module*

Native resident bindings for one statistical chemistry process.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/statistical_adapter.py#L1-L1)

## particula.dynamics.chemistry.statistical_adapter._StatisticalAdapter

*class* · *dataclass*

```python
class _StatisticalAdapter(ResolvedChemistryAdapter)
```

Bases: `particula.dynamics.chemistry.resolved_adapter.ResolvedChemistryAdapter`

Use the resolved ODE kernels with statistical material identities.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/statistical_adapter.py#L22-L44)

### particula.dynamics.chemistry.statistical_adapter._StatisticalAdapter.independent_bulk

*attribute* · *class attribute* · *instance attribute*

```python
independent_bulk: bool = False
```

Inherited from: `particula.dynamics.chemistry.resolved_adapter.ResolvedChemistryAdapter`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_adapter.py#L30-L30)

### particula.dynamics.chemistry.statistical_adapter._StatisticalAdapter.workspace_bytes

*attribute* · *class attribute* · *instance attribute*

```python
workspace_bytes: int = 256 * 1024 ** 2
```

Inherited from: `particula.dynamics.chemistry.resolved_adapter.ResolvedChemistryAdapter`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_adapter.py#L29-L29)

### particula.dynamics.chemistry.statistical_adapter._StatisticalAdapter.plan

*method*

```python
def plan(process, aerosol)
```

Include dry species order and identifiers in the restart identity.

**Parameters**

- `process` — Statistical chemistry bound to the fitted materials.
- `aerosol` — Weighted wet endpoints with gas and environment.

**Returns**

- Frozen device plan including the validated scratch requirement.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/statistical_adapter.py#L25-L44)

### particula.dynamics.chemistry.statistical_adapter._StatisticalAdapter.__init__

*method*

```python
def __init__(workspace_bytes: int = 256 * 1024 ** 2, independent_bulk: bool = False) -> None
```

Inherited from: `particula.dynamics.chemistry.resolved_adapter.ResolvedChemistryAdapter`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_adapter.py#L0-L0)

### particula.dynamics.chemistry.statistical_adapter._StatisticalAdapter.prepare

*method*

```python
def prepare(plan, context)
```

Inherited from: `particula.dynamics.chemistry.resolved_adapter.ResolvedChemistryAdapter`

Bind native storage and allocate per-box trial workspace.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_adapter.py#L89-L176)

## particula.dynamics.chemistry.statistical_adapter.get_chemistry_nodes

*function*

```python
def get_chemistry_nodes(process, aerosol)
```

Detach the weighted state before a resident upload.

**Parameters**

- `process` — Native gas or statistical particle chemistry.
- `aerosol` — Initial native statistical aerosol.

**Returns**

- Immutable shape mapping and solver aerosol. Gas-only kinetics use
- subgroup inventories solely for diagnostics and leave the original
- fitted packet intact.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/statistical_adapter.py#L72-L97)

## particula.dynamics.chemistry.statistical_adapter.get_chemistry_registry

*function*

```python
def get_chemistry_registry(process)
```

Bind exactly one supported process to its resident kernels.

**Parameters**

- `process` — Native statistical particle or gas-only chemistry.

**Returns**

- Internal registry for preparing or restoring the requested process.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/statistical_adapter.py#L47-L69)
