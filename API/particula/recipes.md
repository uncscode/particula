# particula.recipes

*module*

Offline native CPU simulations, parameter sweeps and archive analysis.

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
- `slot_pair_steps` (`int`) — Zero for condensation. For Brownian coagulation this is squared bin count times total substeps. This measures dense pair scaling, independent of observation frequency. Actual arithmetic depends on the algorithm and state.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L45-L68)

### particula.recipes.ResolvedSimulation.canonical_json

*attribute* · *instance attribute*

```python
canonical_json: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L63-L63)

### particula.recipes.ResolvedSimulation.output_bytes

*attribute* · *instance attribute*

```python
output_bytes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L66-L66)

### particula.recipes.ResolvedSimulation.sha256

*attribute* · *instance attribute*

```python
sha256: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L64-L64)

### particula.recipes.ResolvedSimulation.slot_pair_steps

*attribute* · *instance attribute*

```python
slot_pair_steps: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L68-L68)

### particula.recipes.ResolvedSimulation.state_bytes

*attribute* · *instance attribute*

```python
state_bytes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L65-L65)

### particula.recipes.ResolvedSimulation.total_substeps

*attribute* · *instance attribute*

```python
total_substeps: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L67-L67)

### particula.recipes.ResolvedSimulation.__init__

*method*

```python
def __init__(canonical_json: str, sha256: str, state_bytes: int, output_bytes: int, total_substeps: int, slot_pair_steps: int) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/simulation.py#L0-L0)

## particula.recipes.ResolvedSweep

*class* · *dataclass*

```python
class ResolvedSweep
```

Re-exported from: `particula.recipes.sweep`

Ordered immutable cases and their total numeric output in bytes.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L41-L46)

### particula.recipes.ResolvedSweep.cases

*attribute* · *instance attribute*

```python
cases: tuple[SweepCase, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L45-L45)

### particula.recipes.ResolvedSweep.output_bytes

*attribute* · *instance attribute*

```python
output_bytes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L46-L46)

### particula.recipes.ResolvedSweep.__init__

*method*

```python
def __init__(cases: tuple[SweepCase, ...], output_bytes: int) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L0-L0)

## particula.recipes.SizeHistogram

*class* · *dataclass*

```python
class SizeHistogram
```

Re-exported from: `particula.recipes.analysis`

Integrated number density per radius interval for one box and time.

**Attributes**

- `sha256` (`str`) — Digest of the normalized analysis request, including parent.
- `parent_sha256` (`str`) — Digest of the exact source archive bytes.
- `time_row` (`int`) — Zero-based index into the parent time axis.
- `time_s` (`float`) — Recorded physical time in seconds.
- `radius_edges_m` (`tuple[float, ...]`) — Increasing edges in metres, length N + 1.
- `number_density_m3` (`tuple[float, ...]`) — N bin totals in m⁻³ of air. Intervals include their left edge. Only the last includes its right edge.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L31-L50)

### particula.recipes.SizeHistogram.number_density_m3

*attribute* · *instance attribute*

```python
number_density_m3: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L50-L50)

### particula.recipes.SizeHistogram.parent_sha256

*attribute* · *instance attribute*

```python
parent_sha256: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L46-L46)

### particula.recipes.SizeHistogram.radius_edges_m

*attribute* · *instance attribute*

```python
radius_edges_m: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L49-L49)

### particula.recipes.SizeHistogram.sha256

*attribute* · *instance attribute*

```python
sha256: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L45-L45)

### particula.recipes.SizeHistogram.time_row

*attribute* · *instance attribute*

```python
time_row: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L47-L47)

### particula.recipes.SizeHistogram.time_s

*attribute* · *instance attribute*

```python
time_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L48-L48)

### particula.recipes.SizeHistogram.__init__

*method*

```python
def __init__(sha256: str, parent_sha256: str, time_row: int, time_s: float, radius_edges_m: tuple[float, ...], number_density_m3: tuple[float, ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L0-L0)

## particula.recipes.SweepCase

*class* · *dataclass*

```python
class SweepCase
```

Re-exported from: `particula.recipes.sweep`

One replayable v1 simulation and its separate sweep assignment.

**Attributes**

- `case_id` (`str`) — SHA-256 of the version, matrix seed and simulation digest.
- `seed` (`int`) — First 64 bits of the case ID as an unsigned integer. Reserved for stream assignment. Deterministic simulations consume no RNG.
- `recipe_json` (`str`) — Standalone input to run_simulation.
- `simulation_sha256` (`str`) — Expected scientific identity including aerosol.
- `output_bytes` (`int`) — Estimated numeric history size in bytes.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L21-L38)

### particula.recipes.SweepCase.case_id

*attribute* · *instance attribute*

```python
case_id: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L34-L34)

### particula.recipes.SweepCase.output_bytes

*attribute* · *instance attribute*

```python
output_bytes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L38-L38)

### particula.recipes.SweepCase.recipe_json

*attribute* · *instance attribute*

```python
recipe_json: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L36-L36)

### particula.recipes.SweepCase.seed

*attribute* · *instance attribute*

```python
seed: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L35-L35)

### particula.recipes.SweepCase.simulation_sha256

*attribute* · *instance attribute*

```python
simulation_sha256: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L37-L37)

### particula.recipes.SweepCase.__init__

*method*

```python
def __init__(case_id: str, seed: int, recipe_json: str, simulation_sha256: str, output_bytes: int) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L0-L0)

## particula.recipes.analysis_catalog

*function*

```python
def analysis_catalog() -> list[dict]
```

Re-exported from: `particula.recipes.analysis`

Describe offline analysis operations and required parent measurements.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L58-L77)

## particula.recipes.analysis_schema

*function*

```python
def analysis_schema() -> dict
```

Re-exported from: `particula.recipes.analysis`

Return a detached JSON Schema for registered v1 analysis requests.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L53-L55)

## particula.recipes.expand_sweep

*function*

```python
def expand_sweep(recipe: str | bytes, *, aerosol: str | Path, max_cases: int = _MAX_CASES, max_output_bytes: int = _MAX_OUTPUT) -> ResolvedSweep
```

Re-exported from: `particula.recipes.sweep`

Validate the entire matrix and return standalone cases without running.

**Parameters**

- `recipe` (`str | bytes`) — Sweep v1 JSON, at most 65,536 characters or bytes. Each row sets step count and duration in seconds. Water rows may also specify diffusivity in m²/s.
- `aerosol` (`str | Path`) — Shared aerosol v1 path, read once for all cases.
- `max_cases` (`int`) (default: `_MAX_CASES`) — Positive admission limit up to 256 cases.
- `max_output_bytes` (`int`) (default: `_MAX_OUTPUT`) — Positive aggregate numeric history limit up to 256 MiB, excluding solver workspace, metadata and copies.

**Raises**

- `ValueError` — On unsupported inputs, duplicate scientific cases,
seed collisions or estimates outside the requested limits.
- `OSError` — If the aerosol cannot be read.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L151-L218)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/aerosol.py#L224-L238)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/registry.py#L64-L111)

## particula.recipes.resolve_simulation

*function*

```python
def resolve_simulation(recipe: str | bytes, *, aerosol: str | Path, required_operation: str | None = None) -> ResolvedSimulation
```

Re-exported from: `particula.recipes.simulation`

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

## particula.recipes.run_analysis

*function*

```python
def run_analysis(recipe: str | bytes, *, parent: str | Path) -> SizeHistogram
```

Re-exported from: `particula.recipes.analysis`

Bin raw counts divided by air volume without running a simulation.

**Parameters**

- `recipe` (`str | bytes`) — Analysis v1 JSON text or bytes up to 65,536 characters or bytes. Pin the complete archive SHA-256 and a zero-based row.
- `parent` (`str | Path`) — Single-material simulation archive, at most 128 MiB on disk and expanded. Only native v2 extensive discrete histories qualify. The selected row requires positive masses and radii in all bins. The initial grid and all Brownian grids require representable positive radii. Closed water histories require fixed counts per bin. A populated bin may reach zero mass only in the final recorded row, which still permits analysis of earlier wet rows. Depletion between observations can go undetected.

**Returns**

- (`SizeHistogram`) — Per-bin number density for spherical radii in the covered range.

**Raises**

- `ValueError` — For invalid requests, stale or incompatible parents,
missing histories or nonrepresentable radii or densities.
- `OSError` — If the parent cannot be read.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L287-L330)

## particula.recipes.run_simulation

*function*

```python
def run_simulation(recipe: str | bytes, *, aerosol: str | Path, output: str | Path, expected_sha256: str | None = None, citations_path: str | Path | None = None) -> AnalysisResult
```

Re-exported from: `particula.recipes.simulation`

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

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/aerosol.py#L145-L185)

## particula.recipes.simulation_schema

*function*

```python
def simulation_schema(operation: str | None = None) -> dict
```

Re-exported from: `particula.recipes.registry`

Return a detached v1 schema for all simulations or one operation ID.

Use resolve_simulation for input binding and numerical limits. A target
restricted to one operation can request only that operation's schema.
Unknown identifiers raise ValueError.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/registry.py#L41-L61)

## particula.recipes.sweep_schema

*function*

```python
def sweep_schema() -> dict
```

Re-exported from: `particula.recipes.sweep`

Return the installed v1 matrix schema with operation-specific rows.

Use expand_sweep for scientific validity, distinct cases and output limits.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L72-L112)

**Modules**

- `particula.recipes._citations`
- `particula.recipes._condensation`
- `particula.recipes._validation`
- `particula.recipes.aerosol`
- `particula.recipes.analysis`
- `particula.recipes.registry`
- `particula.recipes.simulation`
- `particula.recipes.sweep`
