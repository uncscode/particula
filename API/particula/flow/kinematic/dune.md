# particula.flow.kinematic.dune

*module*

Steady, attached Gaussian dune airflow in terrain coordinates.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L1-L1)

## particula.flow.kinematic.dune.DuneWind

*class* · *dataclass*

```python
class DuneWind
```

Gaussian ridge centered at x=0 and uniform along y, in metres.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L11-L60)

### particula.flow.kinematic.dune.DuneWind.height

*attribute* · *instance attribute*

```python
height: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L16-L16)

### particula.flow.kinematic.dune.DuneWind.lid

*attribute* · *instance attribute*

```python
lid: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L18-L18)

### particula.flow.kinematic.dune.DuneWind.sounding

*attribute* · *instance attribute*

```python
sounding: Sounding
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L15-L15)

### particula.flow.kinematic.dune.DuneWind.width

*attribute* · *instance attribute*

```python
width: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L17-L17)

### particula.flow.kinematic.dune.DuneWind.__init__

*method*

```python
def __init__(sounding: Sounding, height: float, width: float, lid: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L0-L0)

### particula.flow.kinematic.dune.DuneWind.__post_init__

*method*

```python
def __post_init__()
```

Require an open passage and sounding coverage of the layer.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L20-L28)

### particula.flow.kinematic.dune.DuneWind._wind

*method*

```python
def _wind(x, eta)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L34-L38)

### particula.flow.kinematic.dune.DuneWind.ground

*method*

```python
def ground(x)
```

Return bed elevation above the sounding datum in metres.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L30-L32)

### particula.flow.kinematic.dune.DuneWind.sample

*method*

```python
def sample(xyz, time, *, device='cpu')
```

Sample wind, T, pressure and vapor at world positions.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L50-L60)

### particula.flow.kinematic.dune.DuneWind.velocity

*method*

```python
def velocity(x, z)
```

Sample east, north and vertical wind (m/s) at one world position.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/dune.py#L40-L48)
