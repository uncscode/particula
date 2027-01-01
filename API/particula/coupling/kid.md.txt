# particula.coupling.kid

*module*

Parcel and conservative-grid adapters for prescribed KiD-A fields.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kid.py#L1-L1)

## particula.coupling.kid.KidBuilder

*class*

```python
class KidBuilder(BuilderABC)
```

Bases: `particula.abc_builder.BuilderABC`

Construct a KiD spatial provider, optionally setting the Sc peak wind.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kid.py#L108-L138)

### particula.coupling.kid.KidBuilder.case

*attribute* · *instance attribute*

```python
case = case
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kid.py#L114-L114)

### particula.coupling.kid.KidBuilder.peak_speed

*attribute* · *instance attribute*

```python
peak_speed = 0.25
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kid.py#L115-L115)

### particula.coupling.kid.KidBuilder.required_parameters

*attribute* · *instance attribute*

```python
required_parameters = required_parameters or []
```

Inherited from: `particula.abc_builder.BuilderABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/abc_builder.py#L51-L51)

### particula.coupling.kid.KidBuilder.__init__

*method*

```python
def __init__(case)
```

Select a spatial case by name.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kid.py#L111-L115)

### particula.coupling.kid.KidBuilder.build

*method*

```python
def build()
```

Return the fixed-domain, named spatial case adapter.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kid.py#L128-L138)

### particula.coupling.kid.KidBuilder.set_peak_speed

*method*

```python
def set_peak_speed(value, units='m/s')
```

Set nominal vertical wind (m/s) for the weak or strong Sc case.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kid.py#L117-L126)

### particula.coupling.kid.KidBuilder.check_keys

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

### particula.coupling.kid.KidBuilder.pre_build_check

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

### particula.coupling.kid.KidBuilder.set_parameters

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

## particula.coupling.kid.KidFlow

*class* · *dataclass*

```python
class KidFlow(SpatialFlow)
```

Bases: `particula.coupling.flows.SpatialFlow`

Pair a spatial KiD-A wind with its original initialized atmosphere.

Use a periodic section for warm stratocumulus, and open east and west
faces for the Hawaiian shower and storm-relative squall line. All cases
have impermeable air at the lid and floor, with optional particle
deposition at the floor. The host orchestrates parcel and grid forcing.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kid.py#L21-L105)

### particula.coupling.kid.KidFlow.field

*attribute* · *instance attribute*

```python
field: KidField
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kid.py#L31-L31)

### particula.coupling.kid.KidFlow.__init__

*method*

```python
def __init__(field: KidField) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kid.py#L0-L0)

### particula.coupling.kid.KidFlow._transfers

*method*

```python
def _transfers(grid, time)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kid.py#L40-L45)

### particula.coupling.kid.KidFlow.interval

*method*

```python
def interval(grid, start, end, mixing=None, *, device='cpu')
```

Integrate kg of reference air, stopping at knots and sign changes.

Between source knots each face rate is linear in time. A reversal
changes the donor and therefore starts a new accepted interval.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kid.py#L47-L105)

### particula.coupling.kid.KidFlow.sample

*method*

```python
def sample(xyz, time, *, device='cpu')
```

Return u, v, w (m/s), T (K), p (Pa), vapor (kg/kg dry air).

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/kid.py#L33-L38)

### particula.coupling.kid.KidFlow.parcel_trace

*method*

```python
def parcel_trace(parcel_id, xyz, time, aerosol, *, provenance)
```

Inherited from: `particula.coupling.flows.SpatialFlow`

Follow air with the point sampler and build a native replay trace.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L136-L169)

### particula.coupling.kid.KidFlow.reference_air

*method*

```python
def reference_air(grid, coord, time, device)
```

Inherited from: `particula.coupling.flows.SpatialFlow`

Sample physical fields on a flat grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L171-L175)

### particula.coupling.kid.KidFlow.trajectory

*method*

```python
def trajectory(parcel_id)
```

Inherited from: `particula.coupling.flows.FlowStrategy`

Return a recorded native parcel history by stable identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L124-L126)
