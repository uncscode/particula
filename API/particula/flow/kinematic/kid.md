# particula.flow.kinematic.kid

*module*

Time-dependent KiD-A mass streamfunctions for two warm-cloud cases.

Source: Adehill/KiD-A, revision dcaf19a5, src/test_cases_2d.f90,
set_2D_Cu_wind_field and set_WMO_Case1_wind_field. Original case controls
are documented at https://adehill.github.io/KiD-A/.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L1-L1)

## particula.flow.kinematic.kid.HawaiianCumulus

*class*

```python
class HawaiianCumulus(KidField)
```

Bases: `particula.flow.kinematic.kid.KidField`

KiD-A case 601, its 9 km by 3 km grid and 2.7 km convective layer.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L99-L161)

### particula.flow.kinematic.kid.HawaiianCumulus.knots

*attribute* · *class attribute* · *instance attribute*

```python
knots = tuple(range(0, 2401, 100)) + (3600)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L105-L105)

### particula.flow.kinematic.kid.HawaiianCumulus.name

*attribute* · *class attribute* · *instance attribute*

```python
name = 'cumulus'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L102-L102)

### particula.flow.kinematic.kid.HawaiianCumulus.periodic

*attribute* · *class attribute* · *instance attribute*

```python
periodic = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L104-L104)

### particula.flow.kinematic.kid.HawaiianCumulus.depth

*attribute* · *class attribute*

```python
depth: float
```

Inherited from: `particula.flow.kinematic.kid.KidField`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L27-L27)

### particula.flow.kinematic.kid.HawaiianCumulus.duration

*attribute* · *class attribute*

```python
duration: float
```

Inherited from: `particula.flow.kinematic.kid.KidField`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L28-L28)

### particula.flow.kinematic.kid.HawaiianCumulus.width

*attribute* · *class attribute*

```python
width: float
```

Inherited from: `particula.flow.kinematic.kid.KidField`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L26-L26)

### particula.flow.kinematic.kid.HawaiianCumulus.profile

*property* · *cached*

```python
profile
```

Inherited from: `particula.flow.kinematic.kid.KidField`

Atmosphere initialized on the published case grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L34-L36)

### particula.flow.kinematic.kid.HawaiianCumulus._controls

*method* · *staticmethod*

```python
def _controls(t)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L107-L123)

### particula.flow.kinematic.kid.HawaiianCumulus._warp_parameters

*method*

```python
def _warp_parameters(time)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L134-L137)

### particula.flow.kinematic.kid.HawaiianCumulus.controls

*method*

```python
def controls(time)
```

Interpolate crest and shear parameters on 100-second source knots.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L125-L132)

### particula.flow.kinematic.kid.HawaiianCumulus.section

*method*

```python
def section(x, z, time)
```

Evaluate the Appendix A central updraft, flanks and weak shear.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L139-L161)

### particula.flow.kinematic.kid.HawaiianCumulus._check_time

*method*

```python
def _check_time(time)
```

Inherited from: `particula.flow.kinematic.kid.KidField`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L38-L44)

### particula.flow.kinematic.kid.HawaiianCumulus.streamfunction

*method*

```python
def streamfunction(x, z, time)
```

Inherited from: `particula.flow.kinematic.kid.KidField`

Sample the mass streamfunction (kg/m/s) at broadcast x and z.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L50-L62)

### particula.flow.kinematic.kid.HawaiianCumulus.velocity

*method*

```python
def velocity(xyz: ArrayLike, time: float, *, device: object = 'cpu') -> NDArray[np.float64]
```

Inherited from: `particula.flow.kinematic.kid.KidField`

Return the east, north and up wind in m/s.

**Parameters**

- `xyz` (`ArrayLike`) — Positions in metres of shape (n, 3).
- `time` (`float`) — Seconds since case initialization, inside its forcing record.
- `device` (`object`) (default: `'cpu'`) — NumPy on "cpu", direct Warp on "warp:cpu" or a CUDA device.

**Returns**

- (`NDArray[np.float64]`) — Wind (m/s) with shape (n, 3) in a host array.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L67-L96)

## particula.flow.kinematic.kid.KidColumn

*class* · *dataclass*

```python
class KidColumn
```

KiD-A case 101 warm-rain column with fixed 1 kg/m³ reference density.

The input profiles come from the workshop's RICO sounding. An initial
half-sine wind pulse lasts ten minutes. W2 and W3 use peaks of 2 and
3 m/s respectively in the 3 km column.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L205-L230)

### particula.flow.kinematic.kid.KidColumn.peak_speed

*attribute* · *class attribute* · *instance attribute*

```python
peak_speed: float = 2.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L214-L214)

### particula.flow.kinematic.kid.KidColumn.profile

*attribute* · *class attribute*

```python
profile: KidProfile = KidProfile('column')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L215-L215)

### particula.flow.kinematic.kid.KidColumn.__init__

*method*

```python
def __init__(peak_speed: float = 2.0) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L0-L0)

### particula.flow.kinematic.kid.KidColumn.__post_init__

*method*

```python
def __post_init__()
```

Check the prescribed pulse strength.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L217-L220)

### particula.flow.kinematic.kid.KidColumn.history

*method*

```python
def history()
```

Return the one-second source wind schedule across one hour.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L222-L230)

## particula.flow.kinematic.kid.KidField

*class*

```python
class KidField
```

Continuous KiD wind derived from dry-air mass streamfunction.

Each case supplies the streamfunction (kg/m/s) and its x and z
derivatives. Time interpolation matches the reference forcing clock.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L19-L96)

### particula.flow.kinematic.kid.KidField.depth

*attribute* · *class attribute*

```python
depth: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L27-L27)

### particula.flow.kinematic.kid.KidField.duration

*attribute* · *class attribute*

```python
duration: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L28-L28)

### particula.flow.kinematic.kid.KidField.knots

*attribute* · *class attribute*

```python
knots: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L29-L29)

### particula.flow.kinematic.kid.KidField.name

*attribute* · *class attribute*

```python
name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L30-L30)

### particula.flow.kinematic.kid.KidField.periodic

*attribute* · *class attribute*

```python
periodic: bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L31-L31)

### particula.flow.kinematic.kid.KidField.width

*attribute* · *class attribute*

```python
width: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L26-L26)

### particula.flow.kinematic.kid.KidField.profile

*property* · *cached*

```python
profile
```

Atmosphere initialized on the published case grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L34-L36)

### particula.flow.kinematic.kid.KidField._check_time

*method*

```python
def _check_time(time)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L38-L44)

### particula.flow.kinematic.kid.KidField._warp_parameters

*method*

```python
def _warp_parameters(time)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L64-L65)

### particula.flow.kinematic.kid.KidField.section

*method*

```python
def section(x, z, time)
```

Return psi, dpsi/dx and dpsi/dz at coordinates in metres.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L46-L48)

### particula.flow.kinematic.kid.KidField.streamfunction

*method*

```python
def streamfunction(x, z, time)
```

Sample the mass streamfunction (kg/m/s) at broadcast x and z.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L50-L62)

### particula.flow.kinematic.kid.KidField.velocity

*method*

```python
def velocity(xyz: ArrayLike, time: float, *, device: object = 'cpu') -> NDArray[np.float64]
```

Return the east, north and up wind in m/s.

**Parameters**

- `xyz` (`ArrayLike`) — Positions in metres of shape (n, 3).
- `time` (`float`) — Seconds since case initialization, inside its forcing record.
- `device` (`object`) (default: `'cpu'`) — NumPy on "cpu", direct Warp on "warp:cpu" or a CUDA device.

**Returns**

- (`NDArray[np.float64]`) — Wind (m/s) with shape (n, 3) in a host array.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L67-L96)

## particula.flow.kinematic.kid.KidStratocumulus

*class* · *dataclass*

```python
class KidStratocumulus(KidField)
```

Bases: `particula.flow.kinematic.kid.KidField`

Workshop case 650 with 600–1200 s startup and a 1.5 km active layer.

peak_speed is the prescribed nominal wind parameter in m/s. The density
scaling in the original code changes the diagnosed maximum.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L164-L202)

### particula.flow.kinematic.kid.KidStratocumulus.knots

*attribute* · *class attribute* · *instance attribute*

```python
knots = (0.0, 600.0, 1200.0, 10800.0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L176-L176)

### particula.flow.kinematic.kid.KidStratocumulus.name

*attribute* · *class attribute* · *instance attribute*

```python
name = 'stratocumulus'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L173-L173)

### particula.flow.kinematic.kid.KidStratocumulus.peak_speed

*attribute* · *class attribute* · *instance attribute*

```python
peak_speed: float = 0.25
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L172-L172)

### particula.flow.kinematic.kid.KidStratocumulus.periodic

*attribute* · *class attribute* · *instance attribute*

```python
periodic = True
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L175-L175)

### particula.flow.kinematic.kid.KidStratocumulus.depth

*attribute* · *class attribute*

```python
depth: float
```

Inherited from: `particula.flow.kinematic.kid.KidField`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L27-L27)

### particula.flow.kinematic.kid.KidStratocumulus.duration

*attribute* · *class attribute*

```python
duration: float
```

Inherited from: `particula.flow.kinematic.kid.KidField`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L28-L28)

### particula.flow.kinematic.kid.KidStratocumulus.width

*attribute* · *class attribute*

```python
width: float
```

Inherited from: `particula.flow.kinematic.kid.KidField`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L26-L26)

### particula.flow.kinematic.kid.KidStratocumulus.profile

*property* · *cached*

```python
profile
```

Inherited from: `particula.flow.kinematic.kid.KidField`

Atmosphere initialized on the published case grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L34-L36)

### particula.flow.kinematic.kid.KidStratocumulus.__init__

*method*

```python
def __init__(peak_speed: float = 0.25) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L0-L0)

### particula.flow.kinematic.kid.KidStratocumulus.__post_init__

*method*

```python
def __post_init__()
```

Validate the prescribed updraft strength.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L178-L181)

### particula.flow.kinematic.kid.KidStratocumulus._warp_parameters

*method*

```python
def _warp_parameters(time)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L183-L188)

### particula.flow.kinematic.kid.KidStratocumulus.section

*method*

```python
def section(x, z, time)
```

Evaluate the workshop streamfunction and spatial derivatives.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L190-L202)

### particula.flow.kinematic.kid.KidStratocumulus._check_time

*method*

```python
def _check_time(time)
```

Inherited from: `particula.flow.kinematic.kid.KidField`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L38-L44)

### particula.flow.kinematic.kid.KidStratocumulus.streamfunction

*method*

```python
def streamfunction(x, z, time)
```

Inherited from: `particula.flow.kinematic.kid.KidField`

Sample the mass streamfunction (kg/m/s) at broadcast x and z.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L50-L62)

### particula.flow.kinematic.kid.KidStratocumulus.velocity

*method*

```python
def velocity(xyz: ArrayLike, time: float, *, device: object = 'cpu') -> NDArray[np.float64]
```

Inherited from: `particula.flow.kinematic.kid.KidField`

Return the east, north and up wind in m/s.

**Parameters**

- `xyz` (`ArrayLike`) — Positions in metres of shape (n, 3).
- `time` (`float`) — Seconds since case initialization, inside its forcing record.
- `device` (`object`) (default: `'cpu'`) — NumPy on "cpu", direct Warp on "warp:cpu" or a CUDA device.

**Returns**

- (`NDArray[np.float64]`) — Wind (m/s) with shape (n, 3) in a host array.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L67-L96)
