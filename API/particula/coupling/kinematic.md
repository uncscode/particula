# particula.coupling.kinematic

*module*

Couple two-dimensional cloud mass streamfunctions to aerosol transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kinematic.py#L1-L1)

## particula.coupling.kinematic.StratocumulusBuilder

*class*

```python
class StratocumulusBuilder(BuilderABC)
```

Bases: `particula.abc_builder.BuilderABC`

Build the fixed 2015 published stratocumulus benchmark.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kinematic.py#L116-L121)

### particula.coupling.kinematic.StratocumulusBuilder.required_parameters

*attribute* · *instance attribute*

```python
required_parameters = required_parameters or []
```

Inherited from: `particula.abc_builder.BuilderABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L51-L51)

### particula.coupling.kinematic.StratocumulusBuilder.build

*method*

```python
def build()
```

Return its spatial and parcel forcing adapter.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kinematic.py#L119-L121)

### particula.coupling.kinematic.StratocumulusBuilder.__init__

*method*

```python
def __init__(required_parameters: Optional[list[str]] = None) -> None
```

Inherited from: `particula.abc_builder.BuilderABC`

Initialize builder with required parameters.

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L49-L51)

### particula.coupling.kinematic.StratocumulusBuilder.check_keys

*method*

```python
def check_keys(parameters: dict[str, Any]) -> None
```

Inherited from: `particula.abc_builder.BuilderABC`

Check if the keys are present and valid.

**Parameters**

- `parameters` (`dict[str, Any]`) — The parameters dictionary to check.

**Raises**

- `ValueError` — If any required key is missing or if trying to set
an invalid parameter.

**Examples**

```py
builder = Builder()
builder.check_keys({
    "parameter1": 1,
    "parameter2": 2,
})
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L53-L94)

### particula.coupling.kinematic.StratocumulusBuilder.pre_build_check

*method*

```python
def pre_build_check() -> None
```

Inherited from: `particula.abc_builder.BuilderABC`

Check if all required attribute parameters are set before building.

**Raises**

- `ValueError` — If any required parameter is missing.

**Examples**

```py
builder = Builder()
builder.pre_build_check()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L132-L151)

### particula.coupling.kinematic.StratocumulusBuilder.set_parameters

*method*

```python
def set_parameters(parameters: dict[str, Any]) -> BuilderABC
```

Inherited from: `particula.abc_builder.BuilderABC`

Set parameters from a dictionary, handling any '_units' suffix.

**Parameters**

- `parameters` (`dict[str, Any]`) — The parameters dictionary to set.

**Returns**

- `BuilderABC` (`BuilderABC`) — This builder object with the set parameters.

**Raises**

- `ValueError` — If any required key is missing.
- `Warning` — If using default units for any parameter.

**Examples**

```py
builder = Builder().set_parameters({
    "parameter1": 1,
    "parameter2": 2,
    "parameter2_units": "K",
})
```

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L96-L130)

## particula.coupling.kinematic.StratocumulusFlow

*class* · *dataclass*

```python
class StratocumulusFlow(SpatialFlow)
```

Bases: `particula.coupling.flows.SpatialFlow`

Combine the published wind and sounding for parcel and grid forcing.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kinematic.py#L43-L113)

### particula.coupling.kinematic.StratocumulusFlow.eddy

*attribute* · *class attribute* · *instance attribute*

```python
eddy: StratocumulusEddy = field(default_factory=StratocumulusEddy)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kinematic.py#L47-L47)

### particula.coupling.kinematic.StratocumulusFlow.__init__

*method*

```python
def __init__(eddy: StratocumulusEddy = StratocumulusEddy()) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kinematic.py#L0-L0)

### particula.coupling.kinematic.StratocumulusFlow.interval

*method*

```python
def interval(grid, start, end, mixing=None, *, device='cpu')
```

Integrate dry-air transfers on the full periodic eddy domain.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kinematic.py#L55-L113)

### particula.coupling.kinematic.StratocumulusFlow.sample

*method*

```python
def sample(xyz, time, *, device='cpu')
```

Return wind, T, p and dry-air vapor ratio at world coordinates.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kinematic.py#L49-L53)

### particula.coupling.kinematic.StratocumulusFlow.parcel_trace

*method*

```python
def parcel_trace(parcel_id, xyz, time, aerosol, *, provenance)
```

Inherited from: `particula.coupling.flows.SpatialFlow`

Follow air with the point sampler and build a native replay trace.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L136-L169)

### particula.coupling.kinematic.StratocumulusFlow.reference_air

*method*

```python
def reference_air(grid, coord, time, device)
```

Inherited from: `particula.coupling.flows.SpatialFlow`

Sample physical fields on a flat grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L171-L175)

### particula.coupling.kinematic.StratocumulusFlow.trajectory

*method*

```python
def trajectory(parcel_id)
```

Inherited from: `particula.coupling.flows.FlowStrategy`

Return a recorded native parcel history by stable identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L124-L126)

## particula.coupling.kinematic.streamfunction_transfers

*function*

```python
def streamfunction_transfers(grid, psi, seconds)
```

Integrate signed outward face transfers from a corner streamfunction.

**Parameters**

- `grid` — Cartesian grid with uniform slice thickness in metres.
- `psi` — Streamfunction at east and upward edges, shape (nx+1, nz+1). Use kg/(m s) for dry-air mass transport or m²/s for volume transport. Positive eastward flux is minus its z derivative. Positive upward flux is its x derivative.
- `seconds` — Duration in seconds, or one for a time-integrated field.

**Returns**

- Array of shape (cells, 6), ordered west, east, south, north, bottom,
- top. Transfers use kg dry air or m³, following the input measure.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kinematic.py#L16-L40)
