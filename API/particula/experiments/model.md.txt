# particula.experiments.model

*module*

Author local Brownian and dry chamber experiments in Python or JSON.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L1-L1)

## particula.experiments.model.CHAMBER

*attribute* · *module attribute*

```python
CHAMBER = 'dry_chamber_v1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L52-L52)

## particula.experiments.model._COMMON

*attribute* · *module attribute*

```python
_COMMON: dict = {'volume_m3': 0.25, 'shape': 'dry spheres', 'charge_e': 0, 'carrier': 'inert', 'molar_mass_kg_mol': 0.02897, 'concentration_kg_m3': 0, 'saturation_ratio': 0, 'bins': 150, 'forcing': None}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L34-L44)

## particula.experiments.model._DRY

*attribute* · *module attribute*

```python
_DRY = {: _COMMON, 'material_density_kg_m3': 1770, 'radius_bounds_m': [5e-09, 5e-06], 'grid': 'log-spaced radii', 'phase': 'dry solid', 'carrier': 'inert nonpartitioning air', 'mixing': 'well mixed', 'sources': False, 'dilution': False, 'water_uptake': False}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L53-L64)

## particula.experiments.model._HEADER

*attribute* · *module attribute*

```python
_HEADER = {'schema_version': '1', 'kind': 'experiment'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L66-L66)

## particula.experiments.model._LENGTH

*attribute* · *module attribute*

```python
_LENGTH = {'nm': '1e-9', 'm': '1'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L68-L68)

## particula.experiments.model._NUMBER

*attribute* · *module attribute*

```python
_NUMBER = {'/cm^3': '1e6', '/m^3': '1'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L69-L69)

## particula.experiments.model._PROCESS

*attribute* · *module attribute*

```python
_PROCESS = {'type': BROWNIAN_V1.operation, 'parameters': {}}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L67-L67)

## particula.experiments.model._PROFILE

*attribute* · *module attribute*

```python
_PROFILE = {: _COMMON, 'material_density_kg_m3': 1000, 'temperature_K': 298.15, 'pressure_Pa': 101325, 'radius_bounds_m': [1e-08, 1e-05]}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L45-L51)

## particula.experiments.model._TIME

*attribute* · *module attribute*

```python
_TIME = {'s': '1', 'min': '60', 'hours': '3600'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L70-L70)

## particula.experiments.model.BrownianCoagulation

*class* · *dataclass*

```python
class BrownianCoagulation
```

Request the profile's discrete, optimized CPU Brownian recipe.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L127-L129)

### particula.experiments.model.BrownianCoagulation.__init__

*method*

```python
def __init__() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L0-L0)

## particula.experiments.model.Environment

*class* · *dataclass*

```python
class Environment
```

Fixed temperature (K), pressure (Pa or atm) and explicit RH (%).

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L132-L138)

### particula.experiments.model.Environment.pressure

*attribute* · *instance attribute*

```python
pressure: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L137-L137)

### particula.experiments.model.Environment.relative_humidity

*attribute* · *instance attribute*

```python
relative_humidity: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L138-L138)

### particula.experiments.model.Environment.temperature

*attribute* · *instance attribute*

```python
temperature: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L136-L136)

### particula.experiments.model.Environment.__init__

*method*

```python
def __init__(temperature: str, pressure: str, relative_humidity: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L0-L0)

## particula.experiments.model.Experiment

*class* · *dataclass*

```python
class Experiment
```

Describe a local tutorial or paired dry chamber calculation.

Use s, min or hours for time fields. The tutorial fixes a 0.1 s step.
The chamber requires explicit environment, step, recording interval,
ammonium sulfate material and CPU backend. All cases share one mode.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L231-L619)

### particula.experiments.model.Experiment._cases

*attribute* · *class attribute* · *instance attribute*

```python
_cases: dict[str, SphericalWallLoss | None] = field(default_factory=dict, init=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L248-L250)

### particula.experiments.model.Experiment.aerosol

*attribute* · *instance attribute*

```python
aerosol: Lognormal
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L242-L242)

### particula.experiments.model.Experiment.backend

*attribute* · *class attribute* · *instance attribute*

```python
backend: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L247-L247)

### particula.experiments.model.Experiment.duration

*attribute* · *instance attribute*

```python
duration: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L243-L243)

### particula.experiments.model.Experiment.environment

*attribute* · *class attribute* · *instance attribute*

```python
environment: Environment | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L244-L244)

### particula.experiments.model.Experiment.name

*attribute* · *instance attribute*

```python
name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L240-L240)

### particula.experiments.model.Experiment.profile

*attribute* · *instance attribute*

```python
profile: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L241-L241)

### particula.experiments.model.Experiment.record_every

*attribute* · *class attribute* · *instance attribute*

```python
record_every: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L246-L246)

### particula.experiments.model.Experiment.time_step

*attribute* · *class attribute* · *instance attribute*

```python
time_step: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L245-L245)

### particula.experiments.model.Experiment.__init__

*method*

```python
def __init__(name: str, profile: str, aerosol: Lognormal, duration: str, environment: Environment | None = None, time_step: str | None = None, record_every: str | None = None, backend: str | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L0-L0)

### particula.experiments.model.Experiment._chamber

*method*

```python
def _chamber() -> tuple[Aerosol, dict, dict]
```

Check independent inputs before deriving the common state.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L511-L607)

### particula.experiments.model.Experiment._descriptions

*method*

```python
def _descriptions() -> tuple[dict, dict]
```

Bind each case before assigning names to distinct wall settings.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L386-L419)

### particula.experiments.model.Experiment._prepare

*method*

```python
def _prepare() -> tuple[Aerosol, dict, dict]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L482-L509)

### particula.experiments.model.Experiment._read_cases

*method*

```python
def _read_cases(data: dict, chamber: bool) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L357-L384)

### particula.experiments.model.Experiment._tutorial

*method*

```python
def _tutorial() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L454-L472)

### particula.experiments.model.Experiment.add_case

*method*

```python
def add_case(name: str, processes: list[BrownianCoagulation | SphericalWallLoss]) -> None
```

Add Brownian alone or Brownian followed by spherical deposition.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L252-L286)

### particula.experiments.model.Experiment.from_json

*method* · *classmethod*

```python
def from_json(document: str | bytes) -> Experiment
```

Parse strict experiment v1 JSON. Use validate for physical checks.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L288-L355)

### particula.experiments.model.Experiment.plan

*method*

```python
def plan() -> ExperimentPlan
```

Prepare reviewed local inputs under .artifacts/experiments.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L609-L615)

### particula.experiments.model.Experiment.run

*method*

```python
def run() -> ExperimentResults | PairedResults
```

Plan the current definition and submit under its local limits.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L617-L619)

### particula.experiments.model.Experiment.to_json

*method*

```python
def to_json() -> str
```

Export the user choices in the original units as experiment v1.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L421-L452)

### particula.experiments.model.Experiment.validate

*method*

```python
def validate() -> list[str]
```

Report independent input issues before staging or launching.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L474-L480)

## particula.experiments.model.Lognormal

*class* · *dataclass*

```python
class Lognormal
```

Dry number median (nm or m), dimensionless GSD and counts per air volume.

Supply exactly one of median_radius and median_diameter. Number density
takes /cm^3 or /m^3. Missing inputs can be inspected with validate().

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L112-L124)

### particula.experiments.model.Lognormal.geometric_std

*attribute* · *class attribute* · *instance attribute*

```python
geometric_std: float | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L122-L122)

### particula.experiments.model.Lognormal.material

*attribute* · *class attribute* · *instance attribute*

```python
material: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L124-L124)

### particula.experiments.model.Lognormal.median_diameter

*attribute* · *class attribute* · *instance attribute*

```python
median_diameter: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L120-L120)

### particula.experiments.model.Lognormal.median_radius

*attribute* · *class attribute* · *instance attribute*

```python
median_radius: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L121-L121)

### particula.experiments.model.Lognormal.number_density

*attribute* · *class attribute* · *instance attribute*

```python
number_density: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L123-L123)

### particula.experiments.model.Lognormal.__init__

*method*

```python
def __init__(median_diameter: str | None = None, median_radius: str | None = None, geometric_std: float | None = None, number_density: str | None = None, material: str | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L0-L0)

## particula.experiments.model.SphericalWallLoss

*class* · *dataclass*

```python
class SphericalWallLoss
```

Neutral deposition with internal radius (m) and eddy rate (1/s).

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L141-L163)

### particula.experiments.model.SphericalWallLoss.chamber_radius

*attribute* · *instance attribute*

```python
chamber_radius: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L145-L145)

### particula.experiments.model.SphericalWallLoss.wall_eddy_diffusivity

*attribute* · *instance attribute*

```python
wall_eddy_diffusivity: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L146-L146)

### particula.experiments.model.SphericalWallLoss.__init__

*method*

```python
def __init__(chamber_radius: str, wall_eddy_diffusivity: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L0-L0)

### particula.experiments.model.SphericalWallLoss._key

*method*

```python
def _key() -> bytes
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L151-L163)

### particula.experiments.model.SphericalWallLoss._parameters

*method*

```python
def _parameters() -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L148-L149)

## particula.experiments.model._collect

*function*

```python
def _collect(issues: list[str], check: Callable, *args)
```

Record one independent input error and defer dependent checks.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L622-L628)

## particula.experiments.model._initial

*function*

```python
def _initial(parameters: dict, profile: dict) -> Aerosol
```

Check coverage in log radius for both number and r³-weighted mass.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L671-L723)

## particula.experiments.model._label

*function*

```python
def _label(value: object, path: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L631-L635)

## particula.experiments.model._normalize

*function*

```python
def _normalize(mode: Lognormal) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L638-L668)

## particula.experiments.model._process

*function*

```python
def _process(entry: dict) -> BrownianCoagulation | SphericalWallLoss
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L166-L174)

## particula.experiments.model._quantity

*function*

```python
def _quantity(value: object, units: dict, path: str, scale: int = 1) -> Decimal
```

Scale a bounded decimal exactly, before binary64 conversion.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L91-L109)

## particula.experiments.model._recipe

*function*

```python
def _recipe(steps: int, step: float, stride: int, wall: SphericalWallLoss | None) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L185-L228)

## particula.experiments.model._steps

*function*

```python
def _steps(value: Decimal, dt: Decimal, field: str) -> int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L177-L182)

## particula.experiments.model.describe_process

*function*

```python
def describe_process(operation: str) -> dict
```

Show the case entry and factory schema for tutorial-v1 only.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L80-L88)

## particula.experiments.model.list_processes

*function*

```python
def list_processes() -> list[str]
```

List supported operations for the tutorial-v1 profile only.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L73-L77)
