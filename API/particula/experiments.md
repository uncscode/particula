# particula.experiments

*module*

Prepare a single discrete Brownian case for local recipe execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/__init__.py#L1-L1)

## particula.experiments.BrownianCoagulation

*class* · *dataclass*

```python
class BrownianCoagulation
```

Re-exported from: `particula.experiments.model`

Request the profile's discrete, optimized CPU Brownian recipe.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L99-L101)

### particula.experiments.BrownianCoagulation.__init__

*method*

```python
def __init__() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L0-L0)

## particula.experiments.Experiment

*class* · *dataclass*

```python
class Experiment
```

Re-exported from: `particula.experiments.model`

Describe one local case without constructing a strategy or running it.

Use profile "tutorial-v1" and a duration in s, min or hours. The fixed
step is 0.1 s. Planning can describe longer runs than admission permits.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L104-L274)

### particula.experiments.Experiment._case

*attribute* · *class attribute* · *instance attribute*

```python
_case: str | None = field(default=None, init=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L116-L116)

### particula.experiments.Experiment.aerosol

*attribute* · *instance attribute*

```python
aerosol: Lognormal
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L114-L114)

### particula.experiments.Experiment.duration

*attribute* · *instance attribute*

```python
duration: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L115-L115)

### particula.experiments.Experiment.name

*attribute* · *instance attribute*

```python
name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L112-L112)

### particula.experiments.Experiment.profile

*attribute* · *instance attribute*

```python
profile: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L113-L113)

### particula.experiments.Experiment.__init__

*method*

```python
def __init__(name: str, profile: str, aerosol: Lognormal, duration: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L0-L0)

### particula.experiments.Experiment._prepare

*method*

```python
def _prepare() -> tuple[Aerosol, dict, dict]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L210-L262)

### particula.experiments.Experiment.add_case

*method*

```python
def add_case(name: str, processes: list[BrownianCoagulation]) -> None
```

Attach exactly one named case with one Brownian process.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L118-L127)

### particula.experiments.Experiment.from_json

*method* · *classmethod*

```python
def from_json(document: str | bytes) -> Experiment
```

Parse strict experiment v1 JSON. Use validate for physical checks.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L129-L175)

### particula.experiments.Experiment.plan

*method*

```python
def plan() -> ExperimentPlan
```

Prepare a local case without submitting it.

Writes the request, recipe, aerosol, job and review under
`.artifacts/experiments/<handle>` in the working directory. Returns
an ExperimentPlan with the handle and review digest. Invalid inputs
raise ValueError. File operations can raise OSError.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L264-L274)

### particula.experiments.Experiment.to_json

*method*

```python
def to_json() -> str
```

Export the user choices in the original units as experiment v1.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L177-L200)

### particula.experiments.Experiment.validate

*method*

```python
def validate() -> list[str]
```

Return input issues together without writing files or launching.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L202-L208)

## particula.experiments.ExperimentError

*class*

```python
class ExperimentError(ValueError)
```

Bases: `ValueError`

Re-exported from: `particula.experiments.local`

Retain Compute's error code and known run and attempt identifiers.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L28-L35)

### particula.experiments.ExperimentError.code

*attribute* · *instance attribute*

```python
code = code
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L34-L34)

### particula.experiments.ExperimentError.ids

*attribute* · *instance attribute*

```python
ids = ids
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L35-L35)

### particula.experiments.ExperimentError.__init__

*method*

```python
def __init__(code: str, message: str, **ids: str)
```

Bind a failed operation to the available identifiers.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L31-L35)

## particula.experiments.ExperimentPlan

*class* · *dataclass*

```python
class ExperimentPlan
```

Re-exported from: `particula.experiments.local`

Reopen with the handle and plan_sha256 in the same working directory.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L132-L279)

### particula.experiments.ExperimentPlan.handle

*attribute* · *instance attribute*

```python
handle: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L136-L136)

### particula.experiments.ExperimentPlan.plan_sha256

*attribute* · *instance attribute*

```python
plan_sha256: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L137-L137)

### particula.experiments.ExperimentPlan.directory

*property*

```python
directory: Path
```

Return the private case directory within the fixed workspace.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L140-L144)

### particula.experiments.ExperimentPlan.summary

*property*

```python
summary: dict
```

Return the verified review plus its SHA-256 digest.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L157-L160)

### particula.experiments.ExperimentPlan.__init__

*method*

```python
def __init__(handle: str, plan_sha256: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L0-L0)

### particula.experiments.ExperimentPlan._inputs

*method*

```python
def _inputs(review: dict) -> dict[str, bytes]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L162-L179)

### particula.experiments.ExperimentPlan._read_result

*method*

```python
def _read_result(client: ComputeClient, ref: dict, review: dict) -> ExperimentResults
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L238-L279)

### particula.experiments.ExperimentPlan._review

*method*

```python
def _review() -> tuple[bytes, dict]
```

Keep the verified source bytes separate from the public summary.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L146-L154)

### particula.experiments.ExperimentPlan.inspect

*method*

```python
def inspect() -> ExperimentResults
```

Look up the submission and fetch a verified copy into the case.

Raises ExperimentError for a missing or unsuccessful attempt, a
changed review or a mismatch between the job and the returned data.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L214-L236)

### particula.experiments.ExperimentPlan.run

*method*

```python
def run() -> ExperimentResults
```

Submit once and reopen the verified local history.

The first call checks the inputs and budget, then writes a claim in
the case directory before submission. Even after interruption, later
calls only inspect that submission. ExperimentError carries the
failure code and any known run and attempt IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L181-L212)

## particula.experiments.ExperimentResults

*class* · *dataclass*

```python
class ExperimentResults
```

Re-exported from: `particula.experiments.local`

Expose the reopened AnalysisResult and concise one-box diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L282-L340)

### particula.experiments.ExperimentResults._path

*attribute* · *instance attribute*

```python
_path: Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L289-L289)

### particula.experiments.ExperimentResults.history

*attribute* · *instance attribute*

```python
history: AnalysisResult
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L288-L288)

### particula.experiments.ExperimentResults.ids

*attribute* · *instance attribute*

```python
ids: dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L287-L287)

### particula.experiments.ExperimentResults.plan

*attribute* · *instance attribute*

```python
plan: ExperimentPlan
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L286-L286)

### particula.experiments.ExperimentResults.__init__

*method*

```python
def __init__(plan: ExperimentPlan, ids: dict, history: AnalysisResult, _path: Path) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L0-L0)

### particula.experiments.ExperimentResults.save

*method*

```python
def save(directory: str | Path) -> Path
```

Export the reviewed inputs, history and a standalone replay script.

Returns the new bundle path. An existing directory raises
FileExistsError. Changed inputs raise ExperimentError before writing.
An I/O failure can leave a partial directory. The final replay.py
appears only after all bundle files have been written and closed.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L316-L340)

### particula.experiments.ExperimentResults.summary

*method*

```python
def summary() -> dict
```

Report initial and final time (s) and densities (m⁻³ and kg/m³).

Maximum relative mass drift is the largest absolute fractional
change from the initial particle mass density across saved times.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L291-L314)

## particula.experiments.Lognormal

*class* · *dataclass*

```python
class Lognormal
```

Re-exported from: `particula.experiments.model`

Dry number median (nm or m), dimensionless GSD and counts per air volume.

Supply exactly one of median_radius and median_diameter. Number density
takes /cm^3 or /m^3. Missing inputs can be inspected with validate().

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L85-L96)

### particula.experiments.Lognormal.geometric_std

*attribute* · *class attribute* · *instance attribute*

```python
geometric_std: float | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L95-L95)

### particula.experiments.Lognormal.median_diameter

*attribute* · *class attribute* · *instance attribute*

```python
median_diameter: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L93-L93)

### particula.experiments.Lognormal.median_radius

*attribute* · *class attribute* · *instance attribute*

```python
median_radius: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L94-L94)

### particula.experiments.Lognormal.number_density

*attribute* · *class attribute* · *instance attribute*

```python
number_density: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L96-L96)

### particula.experiments.Lognormal.__init__

*method*

```python
def __init__(median_diameter: str | None = None, median_radius: str | None = None, geometric_std: float | None = None, number_density: str | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L0-L0)

## particula.experiments.describe_process

*function*

```python
def describe_process(operation: str) -> dict
```

Re-exported from: `particula.experiments.model`

Show the accepted case entry and its underlying factory schema.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L53-L61)

## particula.experiments.list_processes

*function*

```python
def list_processes() -> list[str]
```

Re-exported from: `particula.experiments.model`

List the factory operations supported by this profile and target.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L46-L50)

**Modules**

- `particula.experiments.local`
- `particula.experiments.mcp`
- `particula.experiments.model`
