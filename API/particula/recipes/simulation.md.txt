# particula.recipes.simulation

*module*

Resolve deterministic CPU recipes and record native runs.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L1-L1)

## particula.recipes.simulation._MAX_HISTORY_BYTES

*attribute* · *module attribute*

```python
_MAX_HISTORY_BYTES = 64 * 1024 ** 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L54-L54)

## particula.recipes.simulation.ResolvedSimulation

*class* · *dataclass*

```python
class ResolvedSimulation
```

Describe a validated run without constructing a process.

**Attributes**

- `canonical_json` (`str`) — Sorted compact JSON with defaults, SI units, input identities and the physical observation schedule.
- `sha256` (`str`) — Hex digest of the canonical UTF-8 bytes.
- `state_bytes` (`int`) — Native initial-state array bytes.
- `output_bytes` (`int`) — Retained numeric history bytes including times and volume. Neither estimate includes solver workspace or copies.
- `total_substeps` (`int`) — Steps times the sum of the process substep counts.
- `slot_pair_steps` (`int`) — Zero for condensation. For Brownian coagulation, the squared bin count times the total number of Brownian substeps across all steps. This measures dense pair scaling, independent of observation frequency. Actual arithmetic depends on the algorithm and state.
- `wall_slot_steps` (`int`) — Bin count times wall updates, zero for v1.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L57-L83)

### particula.recipes.simulation.ResolvedSimulation.canonical_json

*attribute* · *instance attribute*

```python
canonical_json: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L77-L77)

### particula.recipes.simulation.ResolvedSimulation.output_bytes

*attribute* · *instance attribute*

```python
output_bytes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L80-L80)

### particula.recipes.simulation.ResolvedSimulation.sha256

*attribute* · *instance attribute*

```python
sha256: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L78-L78)

### particula.recipes.simulation.ResolvedSimulation.slot_pair_steps

*attribute* · *instance attribute*

```python
slot_pair_steps: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L82-L82)

### particula.recipes.simulation.ResolvedSimulation.state_bytes

*attribute* · *instance attribute*

```python
state_bytes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L79-L79)

### particula.recipes.simulation.ResolvedSimulation.total_substeps

*attribute* · *instance attribute*

```python
total_substeps: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L81-L81)

### particula.recipes.simulation.ResolvedSimulation.wall_slot_steps

*attribute* · *class attribute* · *instance attribute*

```python
wall_slot_steps: int = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L83-L83)

### particula.recipes.simulation.ResolvedSimulation.__init__

*method*

```python
def __init__(canonical_json: str, sha256: str, state_bytes: int, output_bytes: int, total_substeps: int, slot_pair_steps: int, wall_slot_steps: int = 0) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L0-L0)

## particula.recipes.simulation._bind_first

*function*

```python
def _bind_first(process)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L86-L118)

## particula.recipes.simulation._bounded_history_bytes

*function*

```python
def _bounded_history_bytes(output_bytes: int) -> int
```

Apply the same limit to planned and recorded numeric payloads.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L259-L263)

## particula.recipes.simulation._check_chamber_provenance

*function*

```python
def _check_chamber_provenance(metadata, arrays)
```

Rebind archived v2 controls without loading state or building solvers.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L278-L304)

## particula.recipes.simulation._check_output_paths

*function*

```python
def _check_output_paths(aerosol, output, citations_path)
```

Reject shared names, links and resolved paths before either write.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L479-L490)

## particula.recipes.simulation._check_state

*function*

```python
def _check_state(config, state)
```

Check transport and step constraints before staging or execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L307-L324)

## particula.recipes.simulation._check_transport

*function*

```python
def _check_transport(state: Aerosol) -> None
```

Check the common per-bin Brownian inputs without a pair matrix.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L202-L226)

## particula.recipes.simulation._complete_config

*function*

```python
def _complete_config(config, indices, digest)
```

Bind the input and derive the schedule, including the final step.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L266-L275)

## particula.recipes.simulation._history_bytes

*function*

```python
def _history_bytes(state: Aerosol, obs: dict, indices: range) -> int
```

Bound numeric storage for the scheduled observations plus final time.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L247-L256)

## particula.recipes.simulation._integration

*function*

```python
def _integration(settings, sub_steps)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L121-L138)

## particula.recipes.simulation._observations

*function*

```python
def _observations(obs, steps, operation)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L141-L161)

## particula.recipes.simulation._resolve

*function*

```python
def _resolve(recipe: str | bytes, aerosol: str | Path, required_operation: str | None = None, allow_ordered: bool = True) -> tuple[ResolvedSimulation, Aerosol]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L229-L244)

## particula.recipes.simulation._resolve_bound

*function*

```python
def _resolve_bound(config, indices, binding) -> ResolvedSimulation
```

Resolve a validated document against one immutable input snapshot.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L327-L350)

## particula.recipes.simulation._run_steps

*function*

```python
def _run_steps(config, output_bytes, state, evidence)
```

Advance the detached state and retain evidence only for this recipe.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L493-L538)

## particula.recipes.simulation._solver_settings

*function*

```python
def _solver_settings(config)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L459-L476)

## particula.recipes.simulation._validate

*function*

```python
def _validate(config, *, allow_ordered=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L164-L199)

## particula.recipes.simulation.resolve_simulation

*function*

```python
def resolve_simulation(recipe: str | bytes, *, aerosol: str | Path, required_operation: str | None = None, allow_ordered: bool = True) -> ResolvedSimulation
```

Validate a simulation and its single named input offline.

**Parameters**

- `recipe` (`str | bytes`) — Original v1 or ordered v2 JSON text or bytes. Duplicate keys are rejected.
- `aerosol` (`str | Path`) — Path bound to the initial state, outside the recipe.
- `required_operation` (`str | None`) (default: `None`) — Restrict a target to a single registered operation ID after structural validation and before opening the aerosol.
- `allow_ordered` (`bool`) (default: `True`) — Set False for consumers restricted to v1 recipes.

**Returns**

- (`ResolvedSimulation`) — Scientific identity, schedule, numeric storage and work estimates.

**Raises**

- `ValueError` — For invalid JSON, unsupported settings or invalid state.
- `OSError` — If the input file cannot be read.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L353-L377)

## particula.recipes.simulation.run_simulation

*function*

```python
def run_simulation(recipe: str | bytes, *, aerosol: str | Path, output: str | Path, expected_sha256: str | None = None, citations_path: str | Path | None = None) -> AnalysisResult
```

Execute a fixed-step native CPU simulation and reopen its analysis.

**Parameters**

- `recipe` (`str | bytes`) — Original v1 or ordered v2 JSON text or bytes with step duration in seconds.
- `aerosol` (`str | Path`) — Version 1 input path. A detached state is advanced.
- `output` (`str | Path`) — Separate analysis path, atomically replaced after recording.
- `expected_sha256` (`str | None`) (default: `None`) — Optional resolved simulation digest. Supply the planned digest to reject changed inputs before execution.
- `citations_path` (`str | Path | None`) (default: `None`) — Optional local destination for observed citations. Supply a separate path for each concurrently running case. Ordered recipes reject this option and enclosing collections.

**Returns**

- (`AnalysisResult`) — Reopened observations and provenance. Each array starts with time
- (`AnalysisResult`) — and box axes, except the one-dimensional time coordinate in seconds.

**Raises**

- `ValueError` — On validation failure, aliasing input or output paths,
or a populated water bin depleted before the final substep.
- `OSError` — If an input or output file cannot be accessed.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L380-L456)
