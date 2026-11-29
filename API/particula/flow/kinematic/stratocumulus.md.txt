# particula.flow.kinematic.stratocumulus

*module*

Prescribed marine stratocumulus circulation from Arabas et al. (2015).

The ICMW8 case uses equations 1–2 of doi:10.5194/gmd-8-1677-2015 and the
paper-era libcloudph++ implementation (commit 37967bce, paper_GMD_2015).

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/stratocumulus.py#L1-L1)

## particula.flow.kinematic.stratocumulus.StratocumulusEddy

*class* · *dataclass*

```python
class StratocumulusEddy
```

Periodic two-dimensional circulation with impermeable lid and floor.

**Attributes**

- `width` (`float`) — Horizontal wavelength in metres.
- `depth` (`float`) — Lid height above z=0 in metres.
- `nominal_speed` (`float`) — Signed paper-era velocity parameter (m/s). The SI streamfunction amplitude is width times this parameter times the reference normalization of 1 kg/m³, divided by pi. The peak physical wind depends on the reference density profile.
- `profile` (`VocalsProfile`) — Reference hydrostatic dry-air density and thermodynamics.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/stratocumulus.py#L15-L124)

### particula.flow.kinematic.stratocumulus.StratocumulusEddy.depth

*attribute* · *class attribute* · *instance attribute*

```python
depth: float = 1500.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/stratocumulus.py#L30-L30)

### particula.flow.kinematic.stratocumulus.StratocumulusEddy.nominal_speed

*attribute* · *class attribute* · *instance attribute*

```python
nominal_speed: float = 0.6
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/stratocumulus.py#L31-L31)

### particula.flow.kinematic.stratocumulus.StratocumulusEddy.profile

*attribute* · *class attribute* · *instance attribute*

```python
profile: VocalsProfile = field(default_factory=VocalsProfile)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/stratocumulus.py#L32-L32)

### particula.flow.kinematic.stratocumulus.StratocumulusEddy.width

*attribute* · *class attribute* · *instance attribute*

```python
width: float = 1500.0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/stratocumulus.py#L29-L29)

### particula.flow.kinematic.stratocumulus.StratocumulusEddy.__init__

*method*

```python
def __init__(width: float = 1500.0, depth: float = 1500.0, nominal_speed: float = 0.6, profile: VocalsProfile = VocalsProfile()) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/stratocumulus.py#L0-L0)

### particula.flow.kinematic.stratocumulus.StratocumulusEddy.__post_init__

*method*

```python
def __post_init__()
```

Validate finite geometry, circulation, and the atmospheric lid.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/stratocumulus.py#L34-L41)

### particula.flow.kinematic.stratocumulus.StratocumulusEddy._angles

*method*

```python
def _angles(x, z)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/stratocumulus.py#L43-L56)

### particula.flow.kinematic.stratocumulus.StratocumulusEddy.streamfunction

*method*

```python
def streamfunction(x, z)
```

Return dry-mass streamfunction (kg/m/s) at broadcast x and z (m).

The horizontal coordinate repeats every width. The streamfunction
vanishes at both vertical boundaries. Positive x-wind corresponds
to the negative vertical derivative divided by dry-air density.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/stratocumulus.py#L58-L72)

### particula.flow.kinematic.stratocumulus.StratocumulusEddy.velocity

*method*

```python
def velocity(xyz: ArrayLike, time: float, *, device: object = 'cpu') -> NDArray[np.float64]
```

Sample east, north and upward wind (m/s) at world positions.

**Parameters**

- `xyz` (`ArrayLike`) — Finite array of shape (n, 3) in metres, within the vertical domain. Northing has no effect on the field.
- `time` (`float`) — Finite elapsed seconds. The circulation is steady.
- `device` (`object`) (default: `'cpu'`) — Use "cpu" for NumPy, "warp:cpu" for a direct Warp CPU kernel, or a Warp CUDA device for direct CUDA evaluation.

**Returns**

- (`NDArray[np.float64]`) — NumPy array of shape (n, 3) with sampled wind in m/s.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/stratocumulus.py#L74-L124)
