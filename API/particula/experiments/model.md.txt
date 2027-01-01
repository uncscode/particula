# particula.experiments.model

*module*

One dry lognormal mode and one fixed tutorial-v1 Brownian process.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L1-L1)

## particula.experiments.model._HEADER

*attribute* · *module attribute*

```python
_HEADER = {'schema_version': '1', 'kind': 'experiment'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L39-L39)

## particula.experiments.model._LENGTH

*attribute* · *module attribute*

```python
_LENGTH = {'nm': '1e-9', 'm': '1'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L41-L41)

## particula.experiments.model._NUMBER

*attribute* · *module attribute*

```python
_NUMBER = {'/cm^3': '1e6', '/m^3': '1'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L42-L42)

## particula.experiments.model._PROCESS

*attribute* · *module attribute*

```python
_PROCESS = {'type': BROWNIAN_V1.operation, 'parameters': {}}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L40-L40)

## particula.experiments.model._PROFILE

*attribute* · *module attribute*

```python
_PROFILE: dict = {'volume_m3': 0.25, 'material_density_kg_m3': 1000, 'shape': 'dry spheres', 'charge_e': 0, 'carrier': 'inert', 'molar_mass_kg_mol': 0.02897, 'concentration_kg_m3': 0, 'saturation_ratio': 0, 'temperature_K': 298.15, 'pressure_Pa': 101325, 'radius_bounds_m': [1e-08, 1e-05], 'bins': 150, 'forcing': None}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L24-L38)

## particula.experiments.model._TIME

*attribute* · *module attribute*

```python
_TIME = {'s': '1', 'min': '60', 'hours': '3600'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L43-L43)

## particula.experiments.model.BrownianCoagulation

*class* · *dataclass*

```python
class BrownianCoagulation
```

Request the profile's discrete, optimized CPU Brownian recipe.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L99-L101)

### particula.experiments.model.BrownianCoagulation.__init__

*method*

```python
def __init__() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L0-L0)

## particula.experiments.model.Experiment

*class* · *dataclass*

```python
class Experiment
```

Describe one local case without constructing a strategy or running it.

Use profile "tutorial-v1" and a duration in s, min or hours. The fixed
step is 0.1 s. Planning can describe longer runs than admission permits.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L104-L274)

### particula.experiments.model.Experiment._case

*attribute* · *class attribute* · *instance attribute*

```python
_case: str | None = field(default=None, init=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L116-L116)

### particula.experiments.model.Experiment.aerosol

*attribute* · *instance attribute*

```python
aerosol: Lognormal
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L114-L114)

### particula.experiments.model.Experiment.duration

*attribute* · *instance attribute*

```python
duration: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L115-L115)

### particula.experiments.model.Experiment.name

*attribute* · *instance attribute*

```python
name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L112-L112)

### particula.experiments.model.Experiment.profile

*attribute* · *instance attribute*

```python
profile: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L113-L113)

### particula.experiments.model.Experiment.__init__

*method*

```python
def __init__(name: str, profile: str, aerosol: Lognormal, duration: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L0-L0)

### particula.experiments.model.Experiment._prepare

*method*

```python
def _prepare() -> tuple[Aerosol, dict, dict]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L210-L262)

### particula.experiments.model.Experiment.add_case

*method*

```python
def add_case(name: str, processes: list[BrownianCoagulation]) -> None
```

Attach exactly one named case with one Brownian process.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L118-L127)

### particula.experiments.model.Experiment.from_json

*method* · *classmethod*

```python
def from_json(document: str | bytes) -> Experiment
```

Parse strict experiment v1 JSON. Use validate for physical checks.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L129-L175)

### particula.experiments.model.Experiment.plan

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

### particula.experiments.model.Experiment.to_json

*method*

```python
def to_json() -> str
```

Export the user choices in the original units as experiment v1.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L177-L200)

### particula.experiments.model.Experiment.validate

*method*

```python
def validate() -> list[str]
```

Return input issues together without writing files or launching.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L202-L208)

## particula.experiments.model.Lognormal

*class* · *dataclass*

```python
class Lognormal
```

Dry number median (nm or m), dimensionless GSD and counts per air volume.

Supply exactly one of median_radius and median_diameter. Number density
takes /cm^3 or /m^3. Missing inputs can be inspected with validate().

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L85-L96)

### particula.experiments.model.Lognormal.geometric_std

*attribute* · *class attribute* · *instance attribute*

```python
geometric_std: float | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L95-L95)

### particula.experiments.model.Lognormal.median_diameter

*attribute* · *class attribute* · *instance attribute*

```python
median_diameter: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L93-L93)

### particula.experiments.model.Lognormal.median_radius

*attribute* · *class attribute* · *instance attribute*

```python
median_radius: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L94-L94)

### particula.experiments.model.Lognormal.number_density

*attribute* · *class attribute* · *instance attribute*

```python
number_density: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L96-L96)

### particula.experiments.model.Lognormal.__init__

*method*

```python
def __init__(median_diameter: str | None = None, median_radius: str | None = None, geometric_std: float | None = None, number_density: str | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L0-L0)

## particula.experiments.model._initial

*function*

```python
def _initial(parameters: dict) -> Aerosol
```

Check coverage in log radius for both number and r³-weighted mass.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L317-L371)

## particula.experiments.model._label

*function*

```python
def _label(value: object, path: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L277-L281)

## particula.experiments.model._normalize

*function*

```python
def _normalize(mode: Lognormal) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L284-L314)

## particula.experiments.model._quantity

*function*

```python
def _quantity(value: object, units: dict, path: str, scale: int = 1) -> Decimal
```

Scale a bounded decimal exactly, before binary64 conversion.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L64-L82)

## particula.experiments.model.describe_process

*function*

```python
def describe_process(operation: str) -> dict
```

Show the accepted case entry and its underlying factory schema.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L53-L61)

## particula.experiments.model.list_processes

*function*

```python
def list_processes() -> list[str]
```

List the factory operations supported by this profile and target.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/model.py#L46-L50)
