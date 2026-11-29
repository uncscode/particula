# particula.flow.kinematic.kid_squall

*module*

KiD-A case 605 squall-line circulation from Sławinska et al. (2009).

The case namelist and set_squall routine at KiD-A dcaf19a5 specify a
density-skewed convective core and two stratiform branches in the storm
frame. Source GATE reference densities enter the primitive twice.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid_squall.py#L1-L1)

## particula.flow.kinematic.kid_squall.KidSquallLine

*class*

```python
class KidSquallLine(KidField)
```

Bases: `particula.flow.kinematic.kid.KidField`

240 km by 12 km steady storm section with open lateral boundaries.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid_squall.py#L15-L78)

### particula.flow.kinematic.kid_squall.KidSquallLine.knots

*attribute* · *class attribute* · *instance attribute*

```python
knots = (0.0, 3600.0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid_squall.py#L21-L21)

### particula.flow.kinematic.kid_squall.KidSquallLine.name

*attribute* · *class attribute* · *instance attribute*

```python
name = 'squall'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid_squall.py#L18-L18)

### particula.flow.kinematic.kid_squall.KidSquallLine.periodic

*attribute* · *class attribute* · *instance attribute*

```python
periodic = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid_squall.py#L20-L20)

### particula.flow.kinematic.kid_squall.KidSquallLine.depth

*attribute* · *class attribute*

```python
depth: float
```

Inherited from: `particula.flow.kinematic.kid.KidField`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L27-L27)

### particula.flow.kinematic.kid_squall.KidSquallLine.duration

*attribute* · *class attribute*

```python
duration: float
```

Inherited from: `particula.flow.kinematic.kid.KidField`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L28-L28)

### particula.flow.kinematic.kid_squall.KidSquallLine.width

*attribute* · *class attribute*

```python
width: float
```

Inherited from: `particula.flow.kinematic.kid.KidField`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L26-L26)

### particula.flow.kinematic.kid_squall.KidSquallLine.normalization

*property* · *cached*

```python
normalization
```

Discrete reference maximum used in the Fortran convective term.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid_squall.py#L24-L32)

### particula.flow.kinematic.kid_squall.KidSquallLine.profile

*property* · *cached*

```python
profile
```

Inherited from: `particula.flow.kinematic.kid.KidField`

Atmosphere initialized on the published case grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L34-L36)

### particula.flow.kinematic.kid_squall.KidSquallLine._warp_parameters

*method*

```python
def _warp_parameters(time)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid_squall.py#L34-L37)

### particula.flow.kinematic.kid_squall.KidSquallLine.section

*method*

```python
def section(x, z, time)
```

Evaluate both storm-relative branches and the background shear.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid_squall.py#L39-L78)

### particula.flow.kinematic.kid_squall.KidSquallLine._check_time

*method*

```python
def _check_time(time)
```

Inherited from: `particula.flow.kinematic.kid.KidField`

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L38-L44)

### particula.flow.kinematic.kid_squall.KidSquallLine.streamfunction

*method*

```python
def streamfunction(x, z, time)
```

Inherited from: `particula.flow.kinematic.kid.KidField`

Sample the mass streamfunction (kg/m/s) at broadcast x and z.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/kid.py#L50-L62)

### particula.flow.kinematic.kid_squall.KidSquallLine.velocity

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
