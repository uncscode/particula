# particula.flow.kinematic.mountain_wave

*module*

Steady linear Boussinesq mountain waves over a sinusoidal ridge.

See Smith & Barstad (2004), J. Atmos. Sci. 61, 1377–1391, section 3,
doi:10.1175/1520-0469(2004)061<1377:ALTOOP>2.0.CO;2. The solution assumes
uniform cross-ridge wind and buoyancy frequency, inviscid small perturbations
and a lower boundary linearized about z=0.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/mountain_wave.py#L1-L1)

## particula.flow.kinematic.mountain_wave.MountainWave

*class* · *dataclass*

```python
class MountainWave
```

Eastward wind passing over a sinusoidal ridge in a stable atmosphere.

**Attributes**

- `wind_speed` (`float`) — Positive upstream cross-ridge wind (m/s).
- `buoyancy_frequency` (`float`) — Constant Brunt–Väisälä frequency (1/s).
- `wavelength` (`float`) — Terrain wavelength (m).
- `ridge_amplitude` (`float`) — Half the peak-to-trough terrain height (m).

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/mountain_wave.py#L16-L101)

### particula.flow.kinematic.mountain_wave.MountainWave.buoyancy_frequency

*attribute* · *instance attribute*

```python
buoyancy_frequency: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/mountain_wave.py#L28-L28)

### particula.flow.kinematic.mountain_wave.MountainWave.ridge_amplitude

*attribute* · *instance attribute*

```python
ridge_amplitude: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/mountain_wave.py#L30-L30)

### particula.flow.kinematic.mountain_wave.MountainWave.wavelength

*attribute* · *instance attribute*

```python
wavelength: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/mountain_wave.py#L29-L29)

### particula.flow.kinematic.mountain_wave.MountainWave.wind_speed

*attribute* · *instance attribute*

```python
wind_speed: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/mountain_wave.py#L27-L27)

### particula.flow.kinematic.mountain_wave.MountainWave.vertical_wavenumber_squared

*property*

```python
vertical_wavenumber_squared
```

Squared vertical wavenumber (1/m²), negative for evanescence.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/mountain_wave.py#L53-L57)

### particula.flow.kinematic.mountain_wave.MountainWave.__init__

*method*

```python
def __init__(wind_speed: float, buoyancy_frequency: float, wavelength: float, ridge_amplitude: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/mountain_wave.py#L0-L0)

### particula.flow.kinematic.mountain_wave.MountainWave.__post_init__

*method*

```python
def __post_init__()
```

Validate dimensional parameters of the linear solution.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/mountain_wave.py#L32-L49)

### particula.flow.kinematic.mountain_wave.MountainWave.velocity

*method*

```python
def velocity(xyz, time=0.0, *, device='cpu')
```

Return total east, north, and up wind (m/s) at shape (n,3) xyz (m).

The terrain is h(x)=a cos(kx), linearized about z=0. Heights must be
nonnegative. Supply elapsed seconds as a scalar time. Select "cpu" for
NumPy, "warp:cpu" for direct Warp CPU or a Warp CUDA device.
The returned host array has shape (n, 3). Both ka and |m|a must be
small compared with one. Zero vertical wavenumber gives the
height-independent limit.

[View source](https://github.com/uncscode/particula/blob/main/particula/flow/kinematic/mountain_wave.py#L59-L101)
