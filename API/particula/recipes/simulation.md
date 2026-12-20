# particula.recipes.simulation

*module*

Resolve deterministic single-process recipes and record native runs.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L1-L1)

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
- `total_substeps` (`int`) — Steps times equal substeps per execution call.
- `slot_pair_steps` (`int`) — Zero for condensation. For Brownian coagulation this is squared bin count times total substeps. This measures dense pair scaling, independent of observation frequency. Actual arithmetic depends on the algorithm and state.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L45-L68)

### particula.recipes.simulation.ResolvedSimulation.canonical_json

*attribute* · *instance attribute*

```python
canonical_json: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L63-L63)

### particula.recipes.simulation.ResolvedSimulation.output_bytes

*attribute* · *instance attribute*

```python
output_bytes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L66-L66)

### particula.recipes.simulation.ResolvedSimulation.sha256

*attribute* · *instance attribute*

```python
sha256: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L64-L64)

### particula.recipes.simulation.ResolvedSimulation.slot_pair_steps

*attribute* · *instance attribute*

```python
slot_pair_steps: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L68-L68)

### particula.recipes.simulation.ResolvedSimulation.state_bytes

*attribute* · *instance attribute*

```python
state_bytes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L65-L65)

### particula.recipes.simulation.ResolvedSimulation.total_substeps

*attribute* · *instance attribute*

```python
total_substeps: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L67-L67)

### particula.recipes.simulation.ResolvedSimulation.__init__

*method*

```python
def __init__(canonical_json: str, sha256: str, state_bytes: int, output_bytes: int, total_substeps: int, slot_pair_steps: int) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L0-L0)

## particula.recipes.simulation._check_output_paths

*function*

```python
def _check_output_paths(aerosol, output, citations_path)
```

Reject shared names, links and resolved paths before either write.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L366-L377)

## particula.recipes.simulation._check_transport

*function*

```python
def _check_transport(state: Aerosol) -> None
```

Check the common per-bin Brownian inputs without a pair matrix.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L178-L202)

## particula.recipes.simulation._integration

*function*

```python
def _integration(settings, sub_steps)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L109-L126)

## particula.recipes.simulation._observations

*function*

```python
def _observations(obs, steps, operation)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L129-L149)

## particula.recipes.simulation._process

*function*

```python
def _process(processes)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L71-L106)

## particula.recipes.simulation._resolve

*function*

```python
def _resolve(recipe: str | bytes, aerosol: str | Path, required_operation: str | None = None) -> tuple[ResolvedSimulation, Aerosol]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L205-L217)

## particula.recipes.simulation._resolve_bound

*function*

```python
def _resolve_bound(config, indices, binding) -> ResolvedSimulation
```

Resolve a validated document against one immutable input snapshot.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L220-L258)

## particula.recipes.simulation._run_steps

*function*

```python
def _run_steps(config, output_bytes, state, evidence)
```

Advance the detached state and retain evidence only for this recipe.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L380-L416)

## particula.recipes.simulation._validate

*function*

```python
def _validate(config)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L152-L175)

## particula.recipes.simulation.resolve_simulation

*function*

```python
def resolve_simulation(recipe: str | bytes, *, aerosol: str | Path, required_operation: str | None = None) -> ResolvedSimulation
```

Validate a simulation and its single named input offline.

**Parameters**

- `recipe` (`str | bytes`) — Original v1 JSON text or bytes. Duplicate keys are rejected.
- `aerosol` (`str | Path`) — Path bound to the initial state, outside the recipe.
- `required_operation` (`str | None`) (default: `None`) — Restrict a target to this registered operation ID after structural validation and before opening the aerosol.

**Returns**

- (`ResolvedSimulation`) — Scientific identity, schedule, numeric storage and work estimates.

**Raises**

- `ValueError` — For invalid JSON, unsupported settings or invalid state.
- `OSError` — If the input file cannot be read.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L261-L282)

## particula.recipes.simulation.run_simulation

*function*

```python
def run_simulation(recipe: str | bytes, *, aerosol: str | Path, output: str | Path, expected_sha256: str | None = None, citations_path: str | Path | None = None) -> AnalysisResult
```

Execute a fixed-step native CPU simulation and reopen its analysis.

**Parameters**

- `recipe` (`str | bytes`) — Original v1 JSON text or bytes with step duration in seconds.
- `aerosol` (`str | Path`) — Version 1 input path. A detached state is advanced.
- `output` (`str | Path`) — Separate analysis path, atomically replaced after recording.
- `expected_sha256` (`str | None`) (default: `None`) — Optional resolved simulation digest. Supply the planned digest to reject changed inputs before execution.
- `citations_path` (`str | Path | None`) (default: `None`) — Optional local destination for observed citations. Supply a separate path for each concurrently running case.

**Returns**

- (`AnalysisResult`) — Reopened observations and provenance. Each array starts with time
- (`AnalysisResult`) — and box axes, except the one-dimensional time coordinate in seconds.

**Raises**

- `ValueError` — On validation failure, aliasing input or output paths,
or a populated water bin depleted before the final substep.
- `OSError` — If an input or output file cannot be accessed.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L285-L363)
