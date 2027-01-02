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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_adapter.py#L18-L503)

### particula.dynamics.chemistry.resolved_adapter.ResolvedChemistryAdapter._compensate_bulk

*attribute* · *class attribute* · *instance attribute*

```python
_compensate_bulk = True
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_adapter.py#L31-L31)

### particula.dynamics.chemistry.resolved_adapter.ResolvedChemistryAdapter.independent_bulk

*attribute* · *class attribute* · *instance attribute*

```python
independent_bulk: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_adapter.py#L30-L30)

### particula.dynamics.chemistry.resolved_adapter.ResolvedChemistryAdapter.workspace_bytes

*attribute* · *class attribute* · *instance attribute*

```python
workspace_bytes: int = 256 * 1024 ** 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_adapter.py#L29-L29)

### particula.dynamics.chemistry.resolved_adapter.ResolvedChemistryAdapter.__init__

*method*

```python
def __init__(workspace_bytes: int = 256 * 1024 ** 2, independent_bulk: bool = False) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_adapter.py#L0-L0)

### particula.dynamics.chemistry.resolved_adapter.ResolvedChemistryAdapter._stage_count

*method*

```python
def _stage_count(kinds)
```

Reserve both accepted and trial roundoff when needed.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_adapter.py#L33-L37)

### particula.dynamics.chemistry.resolved_adapter.ResolvedChemistryAdapter.plan

*method*

```python
def plan(process, aerosol)
```

Validate metadata, index limits and scratch demand before upload.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_adapter.py#L39-L120)

### particula.dynamics.chemistry.resolved_adapter.ResolvedChemistryAdapter.prepare

*method*

```python
def prepare(plan, context)
```

Bind native storage and allocate per-box trial workspace.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved_adapter.py#L122-L503)
