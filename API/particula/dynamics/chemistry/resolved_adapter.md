# particula.dynamics.chemistry.resolved_adapter

*module*

Resident adapter for resolved bulk chemistry and reactive uptake.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_adapter.py#L1-L1)

## particula.dynamics.chemistry.resolved_adapter.ResolvedChemistryAdapter

*class* · *dataclass*

```python
class ResolvedChemistryAdapter
```

Preallocate trial vectors with a common failure latch across boxes.

**Parameters**

- `workspace_bytes` (`int`) (default: `256 * 1024 ** 2`) — Upper bound on temporary solver storage, in bytes.
- `independent_bulk` (`bool`) (default: `False`) — Give each particle its own adaptive RK23 controller. Requires exclusively bulk reactions. The default uses one controller for the entire box, including any shared reservoir.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_adapter.py#L23-L500)

### particula.dynamics.chemistry.resolved_adapter.ResolvedChemistryAdapter.independent_bulk

*attribute* · *class attribute* · *instance attribute*

```python
independent_bulk: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_adapter.py#L35-L35)

### particula.dynamics.chemistry.resolved_adapter.ResolvedChemistryAdapter.workspace_bytes

*attribute* · *class attribute* · *instance attribute*

```python
workspace_bytes: int = 256 * 1024 ** 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_adapter.py#L34-L34)

### particula.dynamics.chemistry.resolved_adapter.ResolvedChemistryAdapter.__init__

*method*

```python
def __init__(workspace_bytes: int = 256 * 1024 ** 2, independent_bulk: bool = False) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_adapter.py#L0-L0)

### particula.dynamics.chemistry.resolved_adapter.ResolvedChemistryAdapter.plan

*method*

```python
def plan(process, aerosol)
```

Validate metadata, index limits and scratch demand before upload.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_adapter.py#L37-L118)

### particula.dynamics.chemistry.resolved_adapter.ResolvedChemistryAdapter.prepare

*method*

```python
def prepare(plan, context)
```

Bind native storage and allocate per-box trial workspace.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_adapter.py#L120-L500)

## particula.dynamics.chemistry.resolved_adapter._stage_count

*function*

```python
def _stage_count(kinds)
```

Uptake needs accepted and trial roundoff for each coupled inventory.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_adapter.py#L18-L20)
