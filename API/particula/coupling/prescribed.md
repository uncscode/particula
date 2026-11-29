# particula.coupling.prescribed

*module*

One-way, terrain-following air and settling-particle trajectories.

Map upstream streamline height eta to z = h(x) + J(x) eta with
J = 1 - h/lid. Conserving horizontal volume flux gives u = U(eta)/J.
The fixed lid and Gaussian ridge bound a kinematic, attached flow.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/prescribed.py#L1-L1)

## particula.coupling.prescribed.DuneFlow

*class* · *dataclass*

```python
class DuneFlow(DuneWind)
```

Bases: `particula.flow.kinematic.dune.DuneWind`

Add parcel tracking and bed interaction to the Gaussian dune wind.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/prescribed.py#L29-L142)

### particula.coupling.prescribed.DuneFlow.height

*attribute* · *instance attribute*

```python
height: float
```

Inherited from: `particula.flow.kinematic.dune.DuneWind`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L16-L16)

### particula.coupling.prescribed.DuneFlow.lid

*attribute* · *instance attribute*

```python
lid: float
```

Inherited from: `particula.flow.kinematic.dune.DuneWind`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L18-L18)

### particula.coupling.prescribed.DuneFlow.sounding

*attribute* · *instance attribute*

```python
sounding: Sounding
```

Inherited from: `particula.flow.kinematic.dune.DuneWind`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L15-L15)

### particula.coupling.prescribed.DuneFlow.width

*attribute* · *instance attribute*

```python
width: float
```

Inherited from: `particula.flow.kinematic.dune.DuneWind`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L17-L17)

### particula.coupling.prescribed.DuneFlow.parcel_trace

*method*

```python
def parcel_trace(parcel_id, xyz, time, aerosol: ParcelInitialState, *, provenance)
```

Return a moving center and replay trace with fixed dry-air mass.

The sounding supplies initial and subsequent thermodynamics. The
aerosol template supplies dry mass, represented counts, radii and κ.
Volume follows the moist gas law. Replay owns aerosol water exchange.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/prescribed.py#L92-L106)

### particula.coupling.prescribed.DuneFlow.pickup

*method*

```python
def pickup(x, *, reference_height, drag_coefficient, threshold, available_mass, pulse_mass)
```

Return lifted mass (kg) from a finite dry bed patch in one pulse.

Diagnose friction velocity as sqrt(Cd) times the horizontal wind at
reference_height (m above bed). Above threshold (m/s), release the
requested pulse capped by available mass (both kg). The caller debits
the bed once. Cd, threshold and pulse size are experiment inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/prescribed.py#L108-L142)

### particula.coupling.prescribed.DuneFlow.track

*method*

```python
def track(xyz, time, *, settling=0.0)
```

Advect one center or particle with constant downward slip (m/s).

xyz is a world position in metres and time contains increasing sample
seconds. After first impact a settling particle stays at its impact
point. A zero-slip air marker follows its initial streamline.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/prescribed.py#L32-L90)

### particula.coupling.prescribed.DuneFlow.__init__

*method*

```python
def __init__(sounding: Sounding, height: float, width: float, lid: float) -> None
```

Inherited from: `particula.flow.kinematic.dune.DuneWind`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L0-L0)

### particula.coupling.prescribed.DuneFlow.__post_init__

*method*

```python
def __post_init__()
```

Inherited from: `particula.flow.kinematic.dune.DuneWind`

Require an open passage and sounding coverage of the layer.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L20-L28)

### particula.coupling.prescribed.DuneFlow._wind

*method*

```python
def _wind(x, eta)
```

Inherited from: `particula.flow.kinematic.dune.DuneWind`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L34-L38)

### particula.coupling.prescribed.DuneFlow.ground

*method*

```python
def ground(x)
```

Inherited from: `particula.flow.kinematic.dune.DuneWind`

Return bed elevation above the sounding datum in metres.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L30-L32)

### particula.coupling.prescribed.DuneFlow.sample

*method*

```python
def sample(xyz, time, *, device='cpu')
```

Inherited from: `particula.flow.kinematic.dune.DuneWind`

Sample wind, T, pressure and vapor at world positions.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L50-L60)

### particula.coupling.prescribed.DuneFlow.velocity

*method*

```python
def velocity(x, z)
```

Inherited from: `particula.flow.kinematic.dune.DuneWind`

Sample east, north and vertical wind (m/s) at one world position.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L40-L48)

## particula.coupling.prescribed.Track

*class* · *dataclass*

```python
class Track
```

World positions (m), sample times (s), and optional impact time (s).

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/prescribed.py#L20-L26)

### particula.coupling.prescribed.Track.deposition_time

*attribute* · *instance attribute*

```python
deposition_time: float | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/prescribed.py#L26-L26)

### particula.coupling.prescribed.Track.time

*attribute* · *instance attribute*

```python
time: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/prescribed.py#L24-L24)

### particula.coupling.prescribed.Track.xyz

*attribute* · *instance attribute*

```python
xyz: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/prescribed.py#L25-L25)

### particula.coupling.prescribed.Track.__init__

*method*

```python
def __init__(time: np.ndarray, xyz: np.ndarray, deposition_time: float | None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/prescribed.py#L0-L0)

## particula.coupling.prescribed.make_parcel_trace

*function*

```python
def make_parcel_trace(parcel_id, track, aerosol, provenance, temperature, pressure, vapor)
```

Bind sampled SI thermodynamics and fixed dry air to native replay.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/prescribed.py#L145-L169)
