# particula.recipes

*module*

Offline, versioned native CPU simulation recipes.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/__init__.py#L1-L1)

## particula.recipes.ResolvedSimulation

*class* · *dataclass*

```python
class ResolvedSimulation
```

Re-exported from: `particula.recipes.simulation`

Describe a validated run without constructing a process.

**Attributes**

- `canonical_json` (`str`) — Sorted compact JSON with defaults, SI units, input identities and the physical observation schedule.
- `sha256` (`str`) — Hex digest of the canonical UTF-8 bytes.
- `state_bytes` (`int`) — Native initial-state array bytes.
- `output_bytes` (`int`) — Retained numeric history bytes including times and volume. Neither estimate includes solver workspace or copies.
- `total_substeps` (`int`) — Steps times equal substeps per execution call.
- `slot_pair_steps` (`int`) — Squared bin count times total substeps. This measures dense pair scaling, independent of observation frequency. Actual arithmetic depends on the algorithm and state.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L28-L50)

### particula.recipes.ResolvedSimulation.canonical_json

*attribute* · *instance attribute*

```python
canonical_json: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L45-L45)

### particula.recipes.ResolvedSimulation.output_bytes

*attribute* · *instance attribute*

```python
output_bytes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L48-L48)

### particula.recipes.ResolvedSimulation.sha256

*attribute* · *instance attribute*

```python
sha256: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L46-L46)

### particula.recipes.ResolvedSimulation.slot_pair_steps

*attribute* · *instance attribute*

```python
slot_pair_steps: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L50-L50)

### particula.recipes.ResolvedSimulation.state_bytes

*attribute* · *instance attribute*

```python
state_bytes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L47-L47)

### particula.recipes.ResolvedSimulation.total_substeps

*attribute* · *instance attribute*

```python
total_substeps: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L49-L49)

### particula.recipes.ResolvedSimulation.__init__

*method*

```python
def __init__(canonical_json: str, sha256: str, state_bytes: int, output_bytes: int, total_substeps: int, slot_pair_steps: int) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L0-L0)

## particula.recipes.load_aerosol

*function*

```python
def load_aerosol(path: str | Path) -> Aerosol
```

Re-exported from: `particula.recipes.aerosol`

Read a detached, validated version 1 initial state.

**Parameters**

- `path` (`str | Path`) — Aerosol archive of at most 1 MiB on disk and expanded. Members must be unencrypted and stored or DEFLATE-compressed.

**Returns**

- (`Aerosol`) — A native aerosol with ordered gas species and raw bin counts.

**Raises**

- `ValueError` — For corrupt archives or unsupported scientific inputs.
- `OSError` — If the input file cannot be read.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/aerosol.py#L220-L234)

## particula.recipes.operation_catalog

*function*

```python
def operation_catalog(execution_mode: str = 'cpu_native') -> list[dict]
```

Re-exported from: `particula.recipes.registry`

Describe installed operations for a particular execution mode.

**Parameters**

- `execution_mode` (`str`) (default: `'cpu_native'`) — Only native NumPy CPU execution is available in v1.

**Returns**

- (`list[dict]`) — Detached JSON records with operation, version, input and observable
- (`list[dict]`) — axes and units, and parameter schemas. Unsupported modes return [].

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/registry.py#L32-L73)

## particula.recipes.resolve_simulation

*function*

```python
def resolve_simulation(recipe: str | bytes, *, aerosol: str | Path) -> ResolvedSimulation
```

Re-exported from: `particula.recipes.simulation`

Validate a simulation and its single named input offline.

**Parameters**

- `recipe` (`str | bytes`) — Original v1 JSON text or bytes. Duplicate keys are rejected.
- `aerosol` (`str | Path`) — Path bound to the initial state, outside the recipe.

**Returns**

- (`ResolvedSimulation`) — Scientific identity, schedule, numeric storage and work estimates.

**Raises**

- `ValueError` — For invalid JSON, unsupported settings or invalid state.
- `OSError` — If the input file cannot be read.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L242-L258)

## particula.recipes.run_simulation

*function*

```python
def run_simulation(recipe: str | bytes, *, aerosol: str | Path, output: str | Path) -> AnalysisResult
```

Re-exported from: `particula.recipes.simulation`

Execute a fixed-step native CPU simulation and reopen its analysis.

**Parameters**

- `recipe` (`str | bytes`) — Original v1 JSON text or bytes with step duration in seconds.
- `aerosol` (`str | Path`) — Version 1 input path. A detached state is advanced.
- `output` (`str | Path`) — Separate analysis path, atomically replaced after recording.

**Returns**

- (`AnalysisResult`) — Reopened observations and provenance. Each array starts with time
- (`AnalysisResult`) — and box axes, except the one-dimensional time coordinate in seconds.

**Raises**

- `ValueError` — On validation failure or identical input and output paths.
- `OSError` — If an input or output file cannot be accessed.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L261-L317)

## particula.recipes.save_aerosol

*function*

```python
def save_aerosol(state: Aerosol, path: str | Path) -> None
```

Re-exported from: `particula.recipes.aerosol`

Save a version 1 initial state without advancing or mutating it.

**Parameters**

- `state` (`Aerosol`) — One discrete box, one material, 4–1024 increasing radii. Supply finite float64 SI arrays and a boolean gas mask. Counts, gas concentrations and saturation ratios are nonnegative. Charge may have either sign. Other numeric inputs are positive.
- `path` (`str | Path`) — Destination for the bounded numeric archive. Replaced atomically.

**Raises**

- `ValueError` — For unsupported layouts, extensions or invalid values.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/aerosol.py#L141-L181)

## particula.recipes.simulation_schema

*function*

```python
def simulation_schema() -> dict
```

Re-exported from: `particula.recipes.registry`

Return a fresh copy of the installed simulation v1 JSON Schema.

The schema describes JSON structure. Use resolve_simulation to
check the input binding, physical state and numerical limits as well.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/registry.py#L22-L29)

**Modules**

- `particula.recipes.aerosol`
- `particula.recipes.registry`
- `particula.recipes.simulation`
