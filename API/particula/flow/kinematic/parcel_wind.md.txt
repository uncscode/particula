# particula.flow.kinematic.parcel_wind

*module*

Time-dependent vertical wind along an air-parcel trajectory.

The monochromatic wave follows the ten-minute cirrus parcel experiment in
"Dynamical Influences on Cirrus Cloud Formation Process" (1998), JAS 55,
1940–1949. Heights are geometric
displacements in metres relative to the first forcing time.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L1-L1)

## particula.flow.kinematic.parcel_wind.CirrusWave

*class* · *dataclass*

```python
class CirrusWave
```

Monochromatic parcel motion with an arbitrary starting phase.

**Attributes**

- `amplitude` (`float`) — Peak vertical air speed in m/s.
- `period` (`float`) — Wave period in seconds.
- `phase` (`float`) — Initial phase in radians. Zero gives maximum initial ascent.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L96-L147)

### particula.flow.kinematic.parcel_wind.CirrusWave.amplitude

*attribute* · *class attribute* · *instance attribute*

```python
amplitude: float = 0.3
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L106-L106)

### particula.flow.kinematic.parcel_wind.CirrusWave.period

*attribute* · *class attribute* · *instance attribute*

```python
period: float = 600.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L107-L107)

### particula.flow.kinematic.parcel_wind.CirrusWave.phase

*attribute* · *class attribute* · *instance attribute*

```python
phase: float = 0.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L108-L108)

### particula.flow.kinematic.parcel_wind.CirrusWave.__init__

*method*

```python
def __init__(amplitude: float = 0.3, period: float = 600.0, phase: float = 0.0) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L0-L0)

### particula.flow.kinematic.parcel_wind.CirrusWave.__post_init__

*method*

```python
def __post_init__()
```

Check the period and amplitude of the wave.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L110-L119)

### particula.flow.kinematic.parcel_wind.CirrusWave._angle

*method*

```python
def _angle(time)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L121-L125)

### particula.flow.kinematic.parcel_wind.CirrusWave.breakpoints

*method*

```python
def breakpoints(stop)
```

Return interior quarter periods up to stop (s).

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L144-L147)

### particula.flow.kinematic.parcel_wind.CirrusWave.displacement

*method*

```python
def displacement(time)
```

Return the wave's signed vertical displacement (m) since zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L132-L142)

### particula.flow.kinematic.parcel_wind.CirrusWave.velocity

*method*

```python
def velocity(time)
```

Return the signed vertical speed (m/s) at elapsed seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L127-L130)

## particula.flow.kinematic.parcel_wind.TabulatedUpdraft

*class* · *dataclass*

```python
class TabulatedUpdraft
```

Piecewise-linear vertical speed with its exact displacement integral.

**Attributes**

- `times` (`NDArray[np.float64]`) — Increasing elapsed seconds starting at zero, one per knot.
- `speeds` (`NDArray[np.float64]`) — Vertical wind (m/s, positive upward) on the same knots.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L18-L93)

### particula.flow.kinematic.parcel_wind.TabulatedUpdraft.speeds

*attribute* · *instance attribute*

```python
speeds: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L28-L28)

### particula.flow.kinematic.parcel_wind.TabulatedUpdraft.times

*attribute* · *instance attribute*

```python
times: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L27-L27)

### particula.flow.kinematic.parcel_wind.TabulatedUpdraft._cumulative_height

*property* · *cached*

```python
_cumulative_height
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L66-L72)

### particula.flow.kinematic.parcel_wind.TabulatedUpdraft.__init__

*method*

```python
def __init__(times: NDArray[np.float64], speeds: NDArray[np.float64]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L0-L0)

### particula.flow.kinematic.parcel_wind.TabulatedUpdraft.__post_init__

*method*

```python
def __post_init__()
```

Own immutable copies and reject an ambiguous forcing history.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L30-L49)

### particula.flow.kinematic.parcel_wind.TabulatedUpdraft._query

*method*

```python
def _query(time)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L51-L63)

### particula.flow.kinematic.parcel_wind.TabulatedUpdraft.breakpoints

*method*

```python
def breakpoints(stop)
```

Return interior forcing knots before stop time (s).

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L90-L93)

### particula.flow.kinematic.parcel_wind.TabulatedUpdraft.displacement

*method*

```python
def displacement(time)
```

Return integrated signed vertical displacement (m) since zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L78-L88)

### particula.flow.kinematic.parcel_wind.TabulatedUpdraft.velocity

*method*

```python
def velocity(time)
```

Return interpolated vertical wind (m/s) at elapsed seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L74-L76)
