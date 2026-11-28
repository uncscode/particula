# particula.data.recipe

*module*

Validate and replay measurement processes from Python, YAML or JSON.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L1-L1)

## particula.data.recipe.Recipe

*class* · *dataclass*

```python
class Recipe
```

Ordered, explicitly bound operations for Python composition.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L24-L73)

### particula.data.recipe.Recipe.processes

*attribute* · *instance attribute*

```python
processes: tuple[MeasurementProcess, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L29-L29)

### particula.data.recipe.Recipe.steps

*attribute* · *instance attribute*

```python
steps: tuple[dict, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L28-L28)

### particula.data.recipe.Recipe.__init__

*method*

```python
def __init__(steps: tuple[dict, ...], processes: tuple[MeasurementProcess, ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L0-L0)

### particula.data.recipe.Recipe.__or__

*method*

```python
def __or__(other: Recipe) -> Recipe
```

Compose ordered steps with explicit input roles.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L49-L53)

### particula.data.recipe.Recipe.describe

*method*

```python
def describe() -> dict
```

Return an independently editable prescription for JSON or YAML.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L55-L61)

### particula.data.recipe.Recipe.execute

*method*

```python
def execute(inputs: Mapping[str, Measurement], destination: str | PathLike[str] | None = None, batch_scans: int = 65536) -> DerivedMeasurement
```

Validate and execute the sequence and optionally publish it.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L63-L73)

### particula.data.recipe.Recipe.from_process

*method* · *classmethod*

```python
def from_process(process: MeasurementProcess, inputs: dict[str, str], output: str) -> Recipe
```

Create a single step with named input and output aliases.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L31-L47)

## particula.data.recipe._check_bindings

*function*

```python
def _check_bindings(recipe: dict, processes: tuple[MeasurementProcess, ...], inputs: Mapping[str, Measurement]) -> None
```

Check aliases, units and parameters before calling an operation.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L88-L118)

## particula.data.recipe._check_structure

*function*

```python
def _check_structure(recipe: dict) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L76-L85)

## particula.data.recipe._execute

*function*

```python
def _execute(recipe: dict, processes: tuple[MeasurementProcess, ...], inputs: Mapping[str, Measurement], destination: str | PathLike[str] | None, batch_scans: int) -> DerivedMeasurement
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L121-L148)

## particula.data.recipe._resolve

*function*

```python
def _resolve(recipe: ProfileSource, registry: OperationRegistry) -> tuple[dict, tuple[MeasurementProcess, ...]]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L151-L162)

## particula.data.recipe.describe_recipe

*function*

```python
def describe_recipe() -> dict
```

Return the installed processing recipe schema for offline validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L19-L21)

## particula.data.recipe.run_recipe

*function*

```python
def run_recipe(recipe: ProfileSource, *, inputs: Mapping[str, Measurement], registry: OperationRegistry, destination: str | PathLike[str] | None = None, batch_scans: int = 65536) -> DerivedMeasurement
```

Replay a recipe with explicitly supplied code and inputs.

**Parameters**

- `recipe` (`ProfileSource`) — Recipe mapping or path to JSON or YAML.
- `inputs` (`Mapping[str, Measurement]`) — Named input measurements, including collection members.
- `registry` (`OperationRegistry`) — Trusted Python implementations for the referenced versions.
- `destination` (`str | PathLike[str] | None`) (default: `None`) — Optional path to atomically publish the completed result.
- `batch_scans` (`int`) (default: `65536`) — Maximum rows per Parquet row group when publishing.

**Returns**

- (`DerivedMeasurement`) — Derived measurement with parent lineage and the replayable recipe.

**Raises**

- `ValueError` — Recipe structure, input bindings or physical contracts fail.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L190-L214)

## particula.data.recipe.validate_recipe

*function*

```python
def validate_recipe(recipe: ProfileSource, *, inputs: Mapping[str, Measurement], registry: OperationRegistry) -> dict
```

Validate a prescription and its named inputs before executing any step.

**Parameters**

- `recipe` (`ProfileSource`) — Recipe mapping or path to YAML or JSON.
- `inputs` (`Mapping[str, Measurement]`) — Named measurements available to the first or later steps.
- `registry` (`OperationRegistry`) — Trusted operations used for signature and parameter checks.

**Returns**

- (`dict`) — Decoded prescription with validated operation versions, parameters,
- (`dict`) — field units and upstream aliases. Row-level checks occur at execution.

**Raises**

- `ValueError` — An operation, physical role, unit or output is unresolved.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/recipe.py#L165-L187)
