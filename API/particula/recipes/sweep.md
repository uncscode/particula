# particula.recipes.sweep

*module*

Expand explicit parameter rows without stepping or scheduling physics.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L1-L1)

## particula.recipes.sweep._MAX_CASES

*attribute* · *module attribute*

```python
_MAX_CASES = 256
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L16-L16)

## particula.recipes.sweep._MAX_OUTPUT

*attribute* · *module attribute*

```python
_MAX_OUTPUT = 256 * 1024 ** 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L17-L17)

## particula.recipes.sweep._MAX_SEED

*attribute* · *module attribute*

```python
_MAX_SEED = 2 ** 32 - 1
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L18-L18)

## particula.recipes.sweep.ResolvedSweep

*class* · *dataclass*

```python
class ResolvedSweep
```

Ordered immutable cases and their total numeric output in bytes.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L41-L46)

### particula.recipes.sweep.ResolvedSweep.cases

*attribute* · *instance attribute*

```python
cases: tuple[SweepCase, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L45-L45)

### particula.recipes.sweep.ResolvedSweep.output_bytes

*attribute* · *instance attribute*

```python
output_bytes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L46-L46)

### particula.recipes.sweep.ResolvedSweep.__init__

*method*

```python
def __init__(cases: tuple[SweepCase, ...], output_bytes: int) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L0-L0)

## particula.recipes.sweep.SweepCase

*class* · *dataclass*

```python
class SweepCase
```

One replayable v1 simulation and its separate sweep assignment.

**Attributes**

- `case_id` (`str`) — SHA-256 of the version, matrix seed and simulation digest.
- `seed` (`int`) — First 64 bits of the case ID as an unsigned integer. Reserved for stream assignment. Deterministic simulations consume no RNG.
- `recipe_json` (`str`) — Standalone input to run_simulation.
- `simulation_sha256` (`str`) — Expected scientific identity including aerosol.
- `output_bytes` (`int`) — Estimated numeric history size in bytes.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L21-L38)

### particula.recipes.sweep.SweepCase.case_id

*attribute* · *instance attribute*

```python
case_id: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L34-L34)

### particula.recipes.sweep.SweepCase.output_bytes

*attribute* · *instance attribute*

```python
output_bytes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L38-L38)

### particula.recipes.sweep.SweepCase.recipe_json

*attribute* · *instance attribute*

```python
recipe_json: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L36-L36)

### particula.recipes.sweep.SweepCase.seed

*attribute* · *instance attribute*

```python
seed: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L35-L35)

### particula.recipes.sweep.SweepCase.simulation_sha256

*attribute* · *instance attribute*

```python
simulation_sha256: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L37-L37)

### particula.recipes.sweep.SweepCase.__init__

*method*

```python
def __init__(case_id: str, seed: int, recipe_json: str, simulation_sha256: str, output_bytes: int) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L0-L0)

## particula.recipes.sweep._apply_row

*function*

```python
def _apply_row(base, row, index)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L115-L148)

## particula.recipes.sweep._row_schema

*function*

```python
def _row_schema(operation)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L49-L69)

## particula.recipes.sweep.expand_sweep

*function*

```python
def expand_sweep(recipe: str | bytes, *, aerosol: str | Path, max_cases: int = _MAX_CASES, max_output_bytes: int = _MAX_OUTPUT) -> ResolvedSweep
```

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

## particula.recipes.sweep.sweep_schema

*function*

```python
def sweep_schema() -> dict
```

Return the installed v1 matrix schema with operation-specific rows.

Use expand_sweep for scientific validity, distinct cases and output limits.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/sweep.py#L72-L112)
