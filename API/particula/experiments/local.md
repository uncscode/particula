# particula.experiments.local

*module*

Bind a reviewed experiment to recoverable Local Compute submissions.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L1-L1)

## particula.experiments.local._LIMITS

*attribute* · *module attribute*

```python
_LIMITS = {'slot_pair_steps': 2250000, 'output_bytes': 26752}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L23-L23)

## particula.experiments.local._RESOURCES

*attribute* · *module attribute*

```python
_RESOURCES = {'backend': 'numpy', 'cpus': 1, 'memory_mib': 1024, 'walltime_s': 60}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L24-L29)

## particula.experiments.local.ExperimentError

*class*

```python
class ExperimentError(ValueError)
```

Bases: `ValueError`

Expose the error code, known IDs and any case budget details.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L32-L51)

### particula.experiments.local.ExperimentError.code

*attribute* · *instance attribute*

```python
code = code
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L47-L47)

### particula.experiments.local.ExperimentError.details

*attribute* · *instance attribute*

```python
details = details
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L51-L51)

### particula.experiments.local.ExperimentError.ids

*attribute* · *instance attribute*

```python
ids = ids
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L48-L48)

### particula.experiments.local.ExperimentError.operation

*attribute* · *instance attribute*

```python
operation = operation
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L50-L50)

### particula.experiments.local.ExperimentError.state

*attribute* · *instance attribute*

```python
state = state
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L49-L49)

### particula.experiments.local.ExperimentError.__init__

*method*

```python
def __init__(code: str, message: str, *, state: str | None = None, operation: str | None = None, details: dict | None = None, **ids: str)
```

Bind a failed operation to the available identifiers.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L35-L51)

## particula.experiments.local.ExperimentPlan

*class* · *dataclass*

```python
class ExperimentPlan
```

Reopen with the handle and plan_sha256 in the same working directory.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L162-L327)

### particula.experiments.local.ExperimentPlan.handle

*attribute* · *instance attribute*

```python
handle: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L166-L166)

### particula.experiments.local.ExperimentPlan.plan_sha256

*attribute* · *instance attribute*

```python
plan_sha256: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L167-L167)

### particula.experiments.local.ExperimentPlan.directory

*property*

```python
directory: Path
```

Return the private case directory within the fixed workspace.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L170-L174)

### particula.experiments.local.ExperimentPlan.summary

*property*

```python
summary: dict
```

Return the verified review plus its SHA-256 digest.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L190-L193)

### particula.experiments.local.ExperimentPlan.__init__

*method*

```python
def __init__(handle: str, plan_sha256: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L0-L0)

### particula.experiments.local.ExperimentPlan._inputs

*method*

```python
def _inputs(review: dict) -> dict[str, bytes]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L195-L212)

### particula.experiments.local.ExperimentPlan._read_result

*method*

```python
def _read_result(client: ComputeClient, ref: dict, review: dict) -> ExperimentResults
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L285-L327)

### particula.experiments.local.ExperimentPlan._review

*method*

```python
def _review() -> tuple[bytes, dict]
```

Keep the verified source bytes separate from the public summary.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L176-L187)

### particula.experiments.local.ExperimentPlan.inspect

*method*

```python
def inspect() -> ExperimentResults | PairedResults
```

Look up the submission and fetch a verified copy into the case.

Single-case failures raise ExperimentError. Paired inspection
reports each outcome, including failed, unknown and unstarted cases.
Changed reviews raise ExperimentError for both profiles.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L253-L283)

### particula.experiments.local.ExperimentPlan.run

*method*

```python
def run() -> ExperimentResults | PairedResults
```

Submit once and reopen the verified local histories.

The first call checks the inputs and budget, then writes a claim in
the case directory before submission. Even after interruption, later
calls only inspect that submission. ExperimentError carries the
failure code and any known run and attempt IDs. For a paired mass
budget failure, its details include the case, signed relative
residuals, record times in seconds and exclusive limit.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L214-L251)

## particula.experiments.local.ExperimentResults

*class* · *dataclass*

```python
class ExperimentResults
```

Expose the reopened AnalysisResult and concise one-box diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L330-L390)

### particula.experiments.local.ExperimentResults._path

*attribute* · *instance attribute*

```python
_path: Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L337-L337)

### particula.experiments.local.ExperimentResults.history

*attribute* · *instance attribute*

```python
history: AnalysisResult
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L336-L336)

### particula.experiments.local.ExperimentResults.ids

*attribute* · *instance attribute*

```python
ids: dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L335-L335)

### particula.experiments.local.ExperimentResults.plan

*attribute* · *instance attribute*

```python
plan: ExperimentPlan
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L334-L334)

### particula.experiments.local.ExperimentResults.__init__

*method*

```python
def __init__(plan: ExperimentPlan, ids: dict, history: AnalysisResult, _path: Path) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L0-L0)

### particula.experiments.local.ExperimentResults.save

*method*

```python
def save(directory: str | Path) -> Path
```

Export the reviewed inputs, history and a standalone replay script.

Returns the new bundle path. An existing directory raises
FileExistsError. Changed inputs raise ExperimentError before writing.
An I/O failure can leave a partial directory. The final replay.py
appears only after all bundle files have been written and closed.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L364-L390)

### particula.experiments.local.ExperimentResults.summary

*method*

```python
def summary() -> dict
```

Report initial and final time (s) and densities (m⁻³ and kg/m³).

Maximum relative mass drift is the largest absolute fractional
change from the initial particle mass density across saved times.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L339-L362)

## particula.experiments.local._allowed

*function*

```python
def _allowed(estimates: dict) -> bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L92-L93)

## particula.experiments.local._declare

*function*

```python
def _declare(path: Path, kind: str) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L82-L89)

## particula.experiments.local._ordinary

*function*

```python
def _ordinary(path: Path) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L72-L75)

## particula.experiments.local._request

*function*

```python
def _request(client: ComputeClient, action: str, **options) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L54-L65)

## particula.experiments.local._sha

*function*

```python
def _sha(data: bytes) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L68-L69)

## particula.experiments.local._stage

*function*

```python
def _stage(client: ComputeClient, case: Path, submission_id: str, resources: dict) -> dict
```

Declare exactly two inputs and resolve the local Compute job.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L96-L112)

## particula.experiments.local._workspace

*function*

```python
def _workspace() -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L78-L79)

## particula.experiments.local.prepare

*function*

```python
def prepare(experiment: Experiment, state: Aerosol, recipe: dict, assumptions: dict) -> ExperimentPlan
```

Stage the original executable v1 inputs separately from the review.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L115-L159)
