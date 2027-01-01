# particula.coupling.flows

*module*

Flow strategies for point observations and accepted grid intervals.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L1-L1)

## particula.coupling.flows.DirectionalMixing

*class* · *dataclass*

```python
class DirectionalMixing
```

Prescribed directional K in m²/s along x, y and layer coordinates.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L296-L311)

### particula.coupling.flows.DirectionalMixing.diffusivity

*attribute* · *class attribute* · *instance attribute*

```python
diffusivity: tuple = (0.0, 0.0, 0.0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L300-L300)

### particula.coupling.flows.DirectionalMixing.__init__

*method*

```python
def __init__(diffusivity: tuple = (0.0, 0.0, 0.0)) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L0-L0)

### particula.coupling.flows.DirectionalMixing.__post_init__

*method*

```python
def __post_init__()
```

Require three finite nonnegative coefficients.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L302-L307)

### particula.coupling.flows.DirectionalMixing.coefficient

*method*

```python
def coefficient(flow, grid, ref, axis)
```

Return K for one face direction.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L309-L311)

## particula.coupling.flows.DuneFlowStrategy

*class* · *dataclass*

```python
class DuneFlowStrategy(SpatialFlow)
```

Bases: `particula.coupling.flows.SpatialFlow`

Adapt the moving-parcel dune to point and terrain-grid sampling.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L248-L293)

### particula.coupling.flows.DuneFlowStrategy.dune

*attribute* · *instance attribute*

```python
dune: DuneFlow
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L252-L252)

### particula.coupling.flows.DuneFlowStrategy.__init__

*method*

```python
def __init__(dune: DuneFlow) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L0-L0)

### particula.coupling.flows.DuneFlowStrategy.parcel_trace

*method*

```python
def parcel_trace(parcel_id, xyz, time, aerosol, *, provenance)
```

Use the terrain-coordinate integrator on continuous streamlines.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L254-L258)

### particula.coupling.flows.DuneFlowStrategy.reference_air

*method*

```python
def reference_air(grid, coord, time, device)
```

Evaluate the same streamlines on the piecewise-linear grid bed.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L264-L293)

### particula.coupling.flows.DuneFlowStrategy.sample

*method*

```python
def sample(xyz, time, *, device='cpu')
```

Sample the continuous Gaussian dune at physical xyz.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L260-L262)

### particula.coupling.flows.DuneFlowStrategy.interval

*method*

```python
def interval(grid, start, end, mixing, *, device='cpu')
```

Inherited from: `particula.coupling.flows.SpatialFlow`

Integrate steady face volume flux and mixing across one interval.

On each unblocked face, the outward-positive transfer (m³) is the
midpoint normal wind (m/s) times face area (m²) times duration (s).
Scaling the three factors together allows the volume to fit in
float64 even when the intermediate rate (m³/s) would underflow or
overflow. At the float64 range limits the product is rounded
once. Underflow signaling at the smallest normal value follows
the host's NumPy multiplication under round-to-nearest with
gradual underflow. The wind and area must be representable. Flow
along terrain layers gives zero transfer across their interfaces.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L177-L237)

### particula.coupling.flows.DuneFlowStrategy.trajectory

*method*

```python
def trajectory(parcel_id)
```

Inherited from: `particula.coupling.flows.FlowStrategy`

Return a recorded native parcel history by stable identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L124-L126)

## particula.coupling.flows.FlowStrategy

*class*

```python
class FlowStrategy
```

A forcing provider exposing the operations its data support.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L117-L126)

### particula.coupling.flows.FlowStrategy.interval

*method*

```python
def interval(grid, start, end, mixing, *, device='cpu')
```

Offer a grid interval or reject an incompatible provider.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L120-L122)

### particula.coupling.flows.FlowStrategy.trajectory

*method*

```python
def trajectory(parcel_id)
```

Return a recorded native parcel history by stable identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L124-L126)

## particula.coupling.flows.GridInterval

*class* · *dataclass*

```python
class GridInterval
```

Accepted forcing for one interval, with outward-positive transfers.

air columns are u,v,w (m/s), T (K), p (Pa), vapor (kg/kg dry air).
speed contains cell-centered reference-coordinate velocities (m/s).
With dry_air_mass absent, transfer and mixing are in m³. With fixed
dry_air_mass (kg per cell), both face arrays are in kg of dry air.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L97-L114)

### particula.coupling.flows.GridInterval.air

*attribute* · *instance attribute*

```python
air: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L109-L109)

### particula.coupling.flows.GridInterval.diffusivity

*attribute* · *instance attribute*

```python
diffusivity: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L113-L113)

### particula.coupling.flows.GridInterval.dry_air_mass

*attribute* · *class attribute* · *instance attribute*

```python
dry_air_mass: np.ndarray | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L114-L114)

### particula.coupling.flows.GridInterval.end

*attribute* · *instance attribute*

```python
end: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L108-L108)

### particula.coupling.flows.GridInterval.mixing

*attribute* · *instance attribute*

```python
mixing: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L111-L111)

### particula.coupling.flows.GridInterval.speed

*attribute* · *instance attribute*

```python
speed: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L112-L112)

### particula.coupling.flows.GridInterval.start

*attribute* · *instance attribute*

```python
start: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L107-L107)

### particula.coupling.flows.GridInterval.transfer

*attribute* · *instance attribute*

```python
transfer: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L110-L110)

### particula.coupling.flows.GridInterval.__init__

*method*

```python
def __init__(start: float, end: float, air: np.ndarray, transfer: np.ndarray, mixing: np.ndarray, speed: np.ndarray, diffusivity: np.ndarray, dry_air_mass: np.ndarray | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L0-L0)

## particula.coupling.flows.SoundingFlow

*class* · *dataclass*

```python
class SoundingFlow(SoundingAir, SpatialFlow)
```

Bases: `particula.flow.fields.SoundingAir`, `particula.coupling.flows.SpatialFlow`

Adapt a vertical sounding to parcel and grid transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L244-L245)

### particula.coupling.flows.SoundingFlow.sounding

*attribute* · *instance attribute*

```python
sounding: Sounding
```

Inherited from: `particula.flow.fields.SoundingAir`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L61-L61)

### particula.coupling.flows.SoundingFlow.__init__

*method*

```python
def __init__(sounding: Sounding) -> None
```

Inherited from: `particula.flow.fields.SoundingAir`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L0-L0)

### particula.coupling.flows.SoundingFlow.sample

*method*

```python
def sample(xyz, time, *, device='cpu')
```

Inherited from: `particula.flow.fields.SoundingAir`

Interpolate wind and thermodynamics against geometric height.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L63-L69)

### particula.coupling.flows.SoundingFlow.interval

*method*

```python
def interval(grid, start, end, mixing, *, device='cpu')
```

Inherited from: `particula.coupling.flows.SpatialFlow`

Integrate steady face volume flux and mixing across one interval.

On each unblocked face, the outward-positive transfer (m³) is the
midpoint normal wind (m/s) times face area (m²) times duration (s).
Scaling the three factors together allows the volume to fit in
float64 even when the intermediate rate (m³/s) would underflow or
overflow. At the float64 range limits the product is rounded
once. Underflow signaling at the smallest normal value follows
the host's NumPy multiplication under round-to-nearest with
gradual underflow. The wind and area must be representable. Flow
along terrain layers gives zero transfer across their interfaces.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L177-L237)

### particula.coupling.flows.SoundingFlow.parcel_trace

*method*

```python
def parcel_trace(parcel_id, xyz, time, aerosol, *, provenance)
```

Inherited from: `particula.coupling.flows.SpatialFlow`

Follow air with the point sampler and build a native replay trace.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L136-L169)

### particula.coupling.flows.SoundingFlow.reference_air

*method*

```python
def reference_air(grid, coord, time, device)
```

Inherited from: `particula.coupling.flows.SpatialFlow`

Sample physical fields on a flat grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L171-L175)

### particula.coupling.flows.SoundingFlow.trajectory

*method*

```python
def trajectory(parcel_id)
```

Inherited from: `particula.coupling.flows.FlowStrategy`

Return a recorded native parcel history by stable identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L124-L126)

## particula.coupling.flows.SpatialFlow

*class*

```python
class SpatialFlow(FlowStrategy, ABC)
```

Bases: `particula.coupling.flows.FlowStrategy`, `ABC`

Spatial air sampling and fixed-grid face quadrature.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L129-L237)

### particula.coupling.flows.SpatialFlow.interval

*method*

```python
def interval(grid, start, end, mixing, *, device='cpu')
```

Integrate steady face volume flux and mixing across one interval.

On each unblocked face, the outward-positive transfer (m³) is the
midpoint normal wind (m/s) times face area (m²) times duration (s).
Scaling the three factors together allows the volume to fit in
float64 even when the intermediate rate (m³/s) would underflow or
overflow. At the float64 range limits the product is rounded
once. Underflow signaling at the smallest normal value follows
the host's NumPy multiplication under round-to-nearest with
gradual underflow. The wind and area must be representable. Flow
along terrain layers gives zero transfer across their interfaces.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L177-L237)

### particula.coupling.flows.SpatialFlow.parcel_trace

*method*

```python
def parcel_trace(parcel_id, xyz, time, aerosol, *, provenance)
```

Follow air with the point sampler and build a native replay trace.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L136-L169)

### particula.coupling.flows.SpatialFlow.reference_air

*method*

```python
def reference_air(grid, coord, time, device)
```

Sample physical fields on a flat grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L171-L175)

### particula.coupling.flows.SpatialFlow.sample

*method* · *abstract*

```python
def sample(xyz, time, *, device='cpu')
```

Sample the six air fields at (n,3) points in metres and seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L132-L134)

### particula.coupling.flows.SpatialFlow.trajectory

*method*

```python
def trajectory(parcel_id)
```

Inherited from: `particula.coupling.flows.FlowStrategy`

Return a recorded native parcel history by stable identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L124-L126)

## particula.coupling.flows.StabilityMixing

*class* · *dataclass*

```python
class StabilityMixing
```

Effective transverse K = U/2 d(sigma²)/dx for a flat rural plume.

Use one Pasquill stability class (A–F) and measure downwind distance
from `source_x` (m). The Briggs open-country widths apply from 100 m
to 10 km downwind for averages of about 30 minutes (Briggs, 1973,
pp. 13, 51). For classes A and B the vertical width follows Pasquill's
curves only below 100 m. It reaches 100 m at 500 m downwind for A
and about 830 m for B. The calculation does not enforce these limits.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L314-L371)

### particula.coupling.flows.StabilityMixing.source_x

*attribute* · *instance attribute*

```python
source_x: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L327-L327)

### particula.coupling.flows.StabilityMixing.stability

*attribute* · *instance attribute*

```python
stability: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L326-L326)

### particula.coupling.flows.StabilityMixing.__init__

*method*

```python
def __init__(stability: str, source_x: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L0-L0)

### particula.coupling.flows.StabilityMixing.coefficient

*method*

```python
def coefficient(flow, grid, ref, axis)
```

Differentiate the Briggs open-country variance at positive fetch.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L329-L371)

## particula.coupling.flows.UniformFlow

*class* · *dataclass*

```python
class UniformFlow(UniformAir, SpatialFlow)
```

Bases: `particula.flow.fields.UniformAir`, `particula.coupling.flows.SpatialFlow`

Adapt a uniform atmosphere to parcel and grid transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L240-L241)

### particula.coupling.flows.UniformFlow.pressure

*attribute* · *instance attribute*

```python
pressure: float
```

Inherited from: `particula.flow.fields.UniformAir`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L28-L28)

### particula.coupling.flows.UniformFlow.temperature

*attribute* · *instance attribute*

```python
temperature: float
```

Inherited from: `particula.flow.fields.UniformAir`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L27-L27)

### particula.coupling.flows.UniformFlow.vapor

*attribute* · *instance attribute*

```python
vapor: float
```

Inherited from: `particula.flow.fields.UniformAir`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L29-L29)

### particula.coupling.flows.UniformFlow.velocity

*attribute* · *instance attribute*

```python
velocity: tuple
```

Inherited from: `particula.flow.fields.UniformAir`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L26-L26)

### particula.coupling.flows.UniformFlow.__init__

*method*

```python
def __init__(velocity: tuple, temperature: float, pressure: float, vapor: float) -> None
```

Inherited from: `particula.flow.fields.UniformAir`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L0-L0)

### particula.coupling.flows.UniformFlow.__post_init__

*method*

```python
def __post_init__()
```

Inherited from: `particula.flow.fields.UniformAir`

Check velocity and positive thermodynamic inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L31-L44)

### particula.coupling.flows.UniformFlow.sample

*method*

```python
def sample(xyz, time, *, device='cpu')
```

Inherited from: `particula.flow.fields.UniformAir`

Broadcast uniform air to each world point.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/fields.py#L46-L54)

### particula.coupling.flows.UniformFlow.interval

*method*

```python
def interval(grid, start, end, mixing, *, device='cpu')
```

Inherited from: `particula.coupling.flows.SpatialFlow`

Integrate steady face volume flux and mixing across one interval.

On each unblocked face, the outward-positive transfer (m³) is the
midpoint normal wind (m/s) times face area (m²) times duration (s).
Scaling the three factors together allows the volume to fit in
float64 even when the intermediate rate (m³/s) would underflow or
overflow. At the float64 range limits the product is rounded
once. Underflow signaling at the smallest normal value follows
the host's NumPy multiplication under round-to-nearest with
gradual underflow. The wind and area must be representable. Flow
along terrain layers gives zero transfer across their interfaces.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L177-L237)

### particula.coupling.flows.UniformFlow.parcel_trace

*method*

```python
def parcel_trace(parcel_id, xyz, time, aerosol, *, provenance)
```

Inherited from: `particula.coupling.flows.SpatialFlow`

Follow air with the point sampler and build a native replay trace.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L136-L169)

### particula.coupling.flows.UniformFlow.reference_air

*method*

```python
def reference_air(grid, coord, time, device)
```

Inherited from: `particula.coupling.flows.SpatialFlow`

Sample physical fields on a flat grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L171-L175)

### particula.coupling.flows.UniformFlow.trajectory

*method*

```python
def trajectory(parcel_id)
```

Inherited from: `particula.coupling.flows.FlowStrategy`

Return a recorded native parcel history by stable identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L124-L126)

## particula.coupling.flows._factor_ratio

*function*

```python
def _factor_ratio(value)
```

Extract a single factor without narrowing integers or long doubles.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L29-L33)

## particula.coupling.flows._interval_duration

*function*

```python
def _interval_duration(start, end)
```

Subtract accepted times at their precision or higher, in seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L16-L26)

## particula.coupling.flows._swept_volume

*function*

```python
def _swept_volume(wind, area, dt, active, out)
```

Write signed volumes (m³) into a zeroed face column.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L36-L94)
