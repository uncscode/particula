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

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L94-L143)

### particula.flow.kinematic.parcel_wind.CirrusWave.amplitude

*attribute* · *class attribute* · *instance attribute*

```python
amplitude: float = 0.3
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L104-L104)

### particula.flow.kinematic.parcel_wind.CirrusWave.period

*attribute* · *class attribute* · *instance attribute*

```python
period: float = 600.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L105-L105)

### particula.flow.kinematic.parcel_wind.CirrusWave.phase

*attribute* · *class attribute* · *instance attribute*

```python
phase: float = 0.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L106-L106)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L108-L117)

### particula.flow.kinematic.parcel_wind.CirrusWave._angle

*method*

```python
def _angle(time)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L119-L123)

### particula.flow.kinematic.parcel_wind.CirrusWave.breakpoints

*method*

```python
def breakpoints(stop)
```

Return interior quarter periods up to stop (s).

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L140-L143)

### particula.flow.kinematic.parcel_wind.CirrusWave.displacement

*method*

```python
def displacement(time)
```

Return the wave's signed vertical displacement (m) since zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L129-L138)

### particula.flow.kinematic.parcel_wind.CirrusWave.velocity

*method*

```python
def velocity(time)
```

Return the signed vertical speed (m/s) at elapsed seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L125-L127)

## particula.flow.kinematic.parcel_wind.TabulatedUpdraft

*class* · *dataclass*

```python
class TabulatedUpdraft
```

Piecewise-linear vertical speed with its exact displacement integral.

**Attributes**

- `times` (`NDArray[np.float64]`) — Increasing elapsed seconds starting at zero, one per knot.
- `speeds` (`NDArray[np.float64]`) — Vertical wind (m/s, positive upward) on the same knots.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L16-L91)

### particula.flow.kinematic.parcel_wind.TabulatedUpdraft.speeds

*attribute* · *instance attribute*

```python
speeds: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L26-L26)

### particula.flow.kinematic.parcel_wind.TabulatedUpdraft.times

*attribute* · *instance attribute*

```python
times: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L25-L25)

### particula.flow.kinematic.parcel_wind.TabulatedUpdraft._cumulative_height

*property* · *cached*

```python
_cumulative_height
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L64-L70)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L28-L47)

### particula.flow.kinematic.parcel_wind.TabulatedUpdraft._query

*method*

```python
def _query(time)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L49-L61)

### particula.flow.kinematic.parcel_wind.TabulatedUpdraft.breakpoints

*method*

```python
def breakpoints(stop)
```

Return interior forcing knots before stop time (s).

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L88-L91)

### particula.flow.kinematic.parcel_wind.TabulatedUpdraft.displacement

*method*

```python
def displacement(time)
```

Return integrated signed vertical displacement (m) since zero.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L76-L86)

### particula.flow.kinematic.parcel_wind.TabulatedUpdraft.velocity

*method*

```python
def velocity(time)
```

Return interpolated vertical wind (m/s) at elapsed seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/parcel_wind.py#L72-L74)
