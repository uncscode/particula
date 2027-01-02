# particula.experiments

*module*

Prepare local Brownian and paired dry chamber experiments.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/__init__.py#L1-L1)

## particula.experiments.BrownianCoagulation

*class* · *dataclass*

```python
class BrownianCoagulation
```

Re-exported from: `particula.experiments.model`

Request the profile's discrete, optimized CPU Brownian recipe.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L127-L129)

### particula.experiments.BrownianCoagulation.__init__

*method*

```python
def __init__() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L0-L0)

## particula.experiments.Environment

*class* · *dataclass*

```python
class Environment
```

Re-exported from: `particula.experiments.model`

Fixed temperature (K), pressure (Pa or atm) and explicit RH (%).

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L132-L138)

### particula.experiments.Environment.pressure

*attribute* · *instance attribute*

```python
pressure: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L137-L137)

### particula.experiments.Environment.relative_humidity

*attribute* · *instance attribute*

```python
relative_humidity: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L138-L138)

### particula.experiments.Environment.temperature

*attribute* · *instance attribute*

```python
temperature: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L136-L136)

### particula.experiments.Environment.__init__

*method*

```python
def __init__(temperature: str, pressure: str, relative_humidity: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L0-L0)

## particula.experiments.Experiment

*class* · *dataclass*

```python
class Experiment
```

Re-exported from: `particula.experiments.model`

Describe a local tutorial or paired dry chamber calculation.

Use s, min or hours for time fields. The tutorial fixes a 0.1 s step.
The chamber requires explicit environment, step, recording interval,
ammonium sulfate material and CPU backend. All cases share one mode.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L231-L619)

### particula.experiments.Experiment._cases

*attribute* · *class attribute* · *instance attribute*

```python
_cases: dict[str, SphericalWallLoss | None] = field(default_factory=dict, init=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L248-L250)

### particula.experiments.Experiment.aerosol

*attribute* · *instance attribute*

```python
aerosol: Lognormal
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L242-L242)

### particula.experiments.Experiment.backend

*attribute* · *class attribute* · *instance attribute*

```python
backend: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L247-L247)

### particula.experiments.Experiment.duration

*attribute* · *instance attribute*

```python
duration: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L243-L243)

### particula.experiments.Experiment.environment

*attribute* · *class attribute* · *instance attribute*

```python
environment: Environment | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L244-L244)

### particula.experiments.Experiment.name

*attribute* · *instance attribute*

```python
name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L240-L240)

### particula.experiments.Experiment.profile

*attribute* · *instance attribute*

```python
profile: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L241-L241)

### particula.experiments.Experiment.record_every

*attribute* · *class attribute* · *instance attribute*

```python
record_every: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L246-L246)

### particula.experiments.Experiment.time_step

*attribute* · *class attribute* · *instance attribute*

```python
time_step: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L245-L245)

### particula.experiments.Experiment.__init__

*method*

```python
def __init__(name: str, profile: str, aerosol: Lognormal, duration: str, environment: Environment | None = None, time_step: str | None = None, record_every: str | None = None, backend: str | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L0-L0)

### particula.experiments.Experiment._chamber

*method*

```python
def _chamber() -> tuple[Aerosol, dict, dict]
```

Check independent inputs before deriving the common state.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L511-L607)

### particula.experiments.Experiment._descriptions

*method*

```python
def _descriptions() -> tuple[dict, dict]
```

Bind each case before assigning names to distinct wall settings.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L386-L419)

### particula.experiments.Experiment._prepare

*method*

```python
def _prepare() -> tuple[Aerosol, dict, dict]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L482-L509)

### particula.experiments.Experiment._read_cases

*method*

```python
def _read_cases(data: dict, chamber: bool) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L357-L384)

### particula.experiments.Experiment._tutorial

*method*

```python
def _tutorial() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L454-L472)

### particula.experiments.Experiment.add_case

*method*

```python
def add_case(name: str, processes: list[BrownianCoagulation | SphericalWallLoss]) -> None
```

Add Brownian alone or Brownian followed by spherical deposition.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L252-L286)

### particula.experiments.Experiment.from_json

*method* · *classmethod*

```python
def from_json(document: str | bytes) -> Experiment
```

Parse strict experiment v1 JSON. Use validate for physical checks.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L288-L355)

### particula.experiments.Experiment.plan

*method*

```python
def plan() -> ExperimentPlan
```

Prepare reviewed local inputs under .artifacts/experiments.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L609-L615)

### particula.experiments.Experiment.run

*method*

```python
def run() -> ExperimentResults | PairedResults
```

Plan the current definition and submit under its local limits.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L617-L619)

### particula.experiments.Experiment.to_json

*method*

```python
def to_json() -> str
```

Export the user choices in the original units as experiment v1.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L421-L452)

### particula.experiments.Experiment.validate

*method*

```python
def validate() -> list[str]
```

Report independent input issues before staging or launching.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L474-L480)

## particula.experiments.ExperimentError

*class*

```python
class ExperimentError(ValueError)
```

Bases: `ValueError`

Re-exported from: `particula.experiments.local`

Expose the error code, known IDs and any case budget details.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L32-L51)

### particula.experiments.ExperimentError.code

*attribute* · *instance attribute*

```python
code = code
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L47-L47)

### particula.experiments.ExperimentError.details

*attribute* · *instance attribute*

```python
details = details
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L51-L51)

### particula.experiments.ExperimentError.ids

*attribute* · *instance attribute*

```python
ids = ids
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L48-L48)

### particula.experiments.ExperimentError.operation

*attribute* · *instance attribute*

```python
operation = operation
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L50-L50)

### particula.experiments.ExperimentError.state

*attribute* · *instance attribute*

```python
state = state
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L49-L49)

### particula.experiments.ExperimentError.__init__

*method*

```python
def __init__(code: str, message: str, *, state: str | None = None, operation: str | None = None, details: dict | None = None, **ids: str)
```

Bind a failed operation to the available identifiers.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L35-L51)

## particula.experiments.ExperimentPlan

*class* · *dataclass*

```python
class ExperimentPlan
```

Re-exported from: `particula.experiments.local`

Reopen with the handle and plan_sha256 in the same working directory.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L162-L327)

### particula.experiments.ExperimentPlan.handle

*attribute* · *instance attribute*

```python
handle: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L166-L166)

### particula.experiments.ExperimentPlan.plan_sha256

*attribute* · *instance attribute*

```python
plan_sha256: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L167-L167)

### particula.experiments.ExperimentPlan.directory

*property*

```python
directory: Path
```

Return the private case directory within the fixed workspace.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L170-L174)

### particula.experiments.ExperimentPlan.summary

*property*

```python
summary: dict
```

Return the verified review plus its SHA-256 digest.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L190-L193)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L195-L212)

### particula.experiments.ExperimentPlan._read_result

*method*

```python
def _read_result(client: ComputeClient, ref: dict, review: dict) -> ExperimentResults
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L285-L327)

### particula.experiments.ExperimentPlan._review

*method*

```python
def _review() -> tuple[bytes, dict]
```

Keep the verified source bytes separate from the public summary.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L176-L187)

### particula.experiments.ExperimentPlan.inspect

*method*

```python
def inspect() -> ExperimentResults | PairedResults
```

Look up the submission and fetch a verified copy into the case.

Single-case failures raise ExperimentError. Paired inspection
reports each outcome, including failed, unknown and unstarted cases.
Changed reviews raise ExperimentError for both profiles.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L253-L283)

### particula.experiments.ExperimentPlan.run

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

## particula.experiments.ExperimentResults

*class* · *dataclass*

```python
class ExperimentResults
```

Re-exported from: `particula.experiments.local`

Expose the reopened AnalysisResult and concise one-box diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L330-L390)

### particula.experiments.ExperimentResults._path

*attribute* · *instance attribute*

```python
_path: Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L337-L337)

### particula.experiments.ExperimentResults.history

*attribute* · *instance attribute*

```python
history: AnalysisResult
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L336-L336)

### particula.experiments.ExperimentResults.ids

*attribute* · *instance attribute*

```python
ids: dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L335-L335)

### particula.experiments.ExperimentResults.plan

*attribute* · *instance attribute*

```python
plan: ExperimentPlan
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L334-L334)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L364-L390)

### particula.experiments.ExperimentResults.summary

*method*

```python
def summary() -> dict
```

Report initial and final time (s) and densities (m⁻³ and kg/m³).

Maximum relative mass drift is the largest absolute fractional
change from the initial particle mass density across saved times.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/local.py#L339-L362)

## particula.experiments.Lognormal

*class* · *dataclass*

```python
class Lognormal
```

Re-exported from: `particula.experiments.model`

Dry number median (nm or m), dimensionless GSD and counts per air volume.

Supply exactly one of median_radius and median_diameter. Number density
takes /cm^3 or /m^3. Missing inputs can be inspected with validate().

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L112-L124)

### particula.experiments.Lognormal.geometric_std

*attribute* · *class attribute* · *instance attribute*

```python
geometric_std: float | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L122-L122)

### particula.experiments.Lognormal.material

*attribute* · *class attribute* · *instance attribute*

```python
material: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L124-L124)

### particula.experiments.Lognormal.median_diameter

*attribute* · *class attribute* · *instance attribute*

```python
median_diameter: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L120-L120)

### particula.experiments.Lognormal.median_radius

*attribute* · *class attribute* · *instance attribute*

```python
median_radius: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L121-L121)

### particula.experiments.Lognormal.number_density

*attribute* · *class attribute* · *instance attribute*

```python
number_density: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L123-L123)

### particula.experiments.Lognormal.__init__

*method*

```python
def __init__(median_diameter: str | None = None, median_radius: str | None = None, geometric_std: float | None = None, number_density: str | None = None, material: str | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L0-L0)

## particula.experiments.PairedResults

*class* · *dataclass*

```python
class PairedResults
```

Re-exported from: `particula.experiments.paired`

Access verified histories by name, including after partial execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L381-L426)

### particula.experiments.PairedResults._summary

*attribute* · *instance attribute*

```python
_summary: dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L387-L387)

### particula.experiments.PairedResults._verified

*attribute* · *instance attribute*

```python
_verified: dict[str, ExperimentResults]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L386-L386)

### particula.experiments.PairedResults.plan

*attribute* · *instance attribute*

```python
plan: ExperimentPlan
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L385-L385)

### particula.experiments.PairedResults.histories

*property*

```python
histories: dict[str, AnalysisResult]
```

Return the complete arrays and metadata for each verified case.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L390-L392)

### particula.experiments.PairedResults.__init__

*method*

```python
def __init__(plan: ExperimentPlan, _verified: dict[str, ExperimentResults], _summary: dict) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L0-L0)

### particula.experiments.PairedResults.save

*method*

```python
def save(directory: str | Path) -> Path
```

Reverify both cases and publish the replay script last.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L398-L426)

### particula.experiments.PairedResults.summary

*method*

```python
def summary() -> dict
```

Report both outcomes and compare only complete verified histories.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L394-L396)

## particula.experiments.SphericalWallLoss

*class* · *dataclass*

```python
class SphericalWallLoss
```

Re-exported from: `particula.experiments.model`

Neutral deposition with internal radius (m) and eddy rate (1/s).

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L141-L163)

### particula.experiments.SphericalWallLoss.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L145-L145)

### particula.experiments.SphericalWallLoss.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L146-L146)

### particula.experiments.SphericalWallLoss.__init__

*method*

```python
def __init__(chamber_radius: str, wall_eddy_diffusivity: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L0-L0)

### particula.experiments.SphericalWallLoss._key

*method*

```python
def _key() -> bytes
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L151-L163)

### particula.experiments.SphericalWallLoss._parameters

*method*

```python
def _parameters() -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L148-L149)

## particula.experiments.describe_process

*function*

```python
def describe_process(operation: str) -> dict
```

Re-exported from: `particula.experiments.model`

Show the case entry and factory schema for tutorial-v1 only.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L80-L88)

## particula.experiments.list_processes

*function*

```python
def list_processes() -> list[str]
```

Re-exported from: `particula.experiments.model`

List supported operations for the tutorial-v1 profile only.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L73-L77)

**Modules**

- `particula.experiments.local`
- `particula.experiments.mcp`
- `particula.experiments.model`
- `particula.experiments.paired`
