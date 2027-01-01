# particula.experiments.local

*module*

Bind a reviewed experiment to one recoverable Local Compute submission.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L1-L1)

## particula.experiments.local._LIMITS

*attribute* · *module attribute*

```python
_LIMITS = {'slot_pair_steps': 2250000, 'output_bytes': 26752}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L19-L19)

## particula.experiments.local._RESOURCES

*attribute* · *module attribute*

```python
_RESOURCES = {'backend': 'numpy', 'cpus': 1, 'memory_mib': 1024, 'walltime_s': 60}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L20-L25)

## particula.experiments.local.ExperimentError

*class*

```python
class ExperimentError(ValueError)
```

Bases: `ValueError`

Retain Compute's error code and known run and attempt identifiers.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L28-L35)

### particula.experiments.local.ExperimentError.code

*attribute* · *instance attribute*

```python
code = code
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L34-L34)

### particula.experiments.local.ExperimentError.ids

*attribute* · *instance attribute*

```python
ids = ids
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L35-L35)

### particula.experiments.local.ExperimentError.__init__

*method*

```python
def __init__(code: str, message: str, **ids: str)
```

Bind a failed operation to the available identifiers.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L31-L35)

## particula.experiments.local.ExperimentPlan

*class* · *dataclass*

```python
class ExperimentPlan
```

Reopen with the handle and plan_sha256 in the same working directory.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L132-L279)

### particula.experiments.local.ExperimentPlan.handle

*attribute* · *instance attribute*

```python
handle: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L136-L136)

### particula.experiments.local.ExperimentPlan.plan_sha256

*attribute* · *instance attribute*

```python
plan_sha256: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L137-L137)

### particula.experiments.local.ExperimentPlan.directory

*property*

```python
directory: Path
```

Return the private case directory within the fixed workspace.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L140-L144)

### particula.experiments.local.ExperimentPlan.summary

*property*

```python
summary: dict
```

Return the verified review plus its SHA-256 digest.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L157-L160)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L162-L179)

### particula.experiments.local.ExperimentPlan._read_result

*method*

```python
def _read_result(client: ComputeClient, ref: dict, review: dict) -> ExperimentResults
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L238-L279)

### particula.experiments.local.ExperimentPlan._review

*method*

```python
def _review() -> tuple[bytes, dict]
```

Keep the verified source bytes separate from the public summary.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L146-L154)

### particula.experiments.local.ExperimentPlan.inspect

*method*

```python
def inspect() -> ExperimentResults
```

Look up the submission and fetch a verified copy into the case.

Raises ExperimentError for a missing or unsuccessful attempt, a
changed review or a mismatch between the job and the returned data.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L214-L236)

### particula.experiments.local.ExperimentPlan.run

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

## particula.experiments.local.ExperimentResults

*class* · *dataclass*

```python
class ExperimentResults
```

Expose the reopened AnalysisResult and concise one-box diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L282-L340)

### particula.experiments.local.ExperimentResults._path

*attribute* · *instance attribute*

```python
_path: Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L289-L289)

### particula.experiments.local.ExperimentResults.history

*attribute* · *instance attribute*

```python
history: AnalysisResult
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L288-L288)

### particula.experiments.local.ExperimentResults.ids

*attribute* · *instance attribute*

```python
ids: dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L287-L287)

### particula.experiments.local.ExperimentResults.plan

*attribute* · *instance attribute*

```python
plan: ExperimentPlan
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L286-L286)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L316-L340)

### particula.experiments.local.ExperimentResults.summary

*method*

```python
def summary() -> dict
```

Report initial and final time (s) and densities (m⁻³ and kg/m³).

Maximum relative mass drift is the largest absolute fractional
change from the initial particle mass density across saved times.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L291-L314)

## particula.experiments.local._allowed

*function*

```python
def _allowed(estimates: dict) -> bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L71-L72)

## particula.experiments.local._declare

*function*

```python
def _declare(path: Path, kind: str) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L61-L68)

## particula.experiments.local._ordinary

*function*

```python
def _ordinary(path: Path) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L51-L54)

## particula.experiments.local._request

*function*

```python
def _request(client: ComputeClient, action: str, **options) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L38-L44)

## particula.experiments.local._sha

*function*

```python
def _sha(data: bytes) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L47-L48)

## particula.experiments.local._workspace

*function*

```python
def _workspace() -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L57-L58)

## particula.experiments.local.prepare

*function*

```python
def prepare(experiment: Experiment, state: Aerosol, recipe: dict, assumptions: dict) -> ExperimentPlan
```

Stage the original executable v1 inputs separately from the review.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L75-L129)
