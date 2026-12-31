# particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy

*module*

Sedimentation coagulation strategies for aerosols.

Provides a sedimentation-based collision kernel following Seinfeld & Pandis
(2016). Implements a strategy class for gravitational-settling-driven
particle collisions.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/sedimentation_coagulation_strategy.py#L1-L1)

## particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.logger

*attribute* · *module attribute*

```python
logger = logging.getLogger('particula')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/sedimentation_coagulation_strategy.py#L33-L33)

## particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy

*class*

```python
class SedimentationCoagulationStrategy(SettlingShape, CoagulationStrategyABC)
```

Bases: `particula.dynamics._settling.SettlingShape`, `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

Compute collisions from differential settling and pair efficiency.

Both laws use the arithmetic mean effective density of positive-mass
particles, independent of population counts. The default slip-corrected
Stokes law neglects buoyancy. The CPU drag option uses a sphere drag law
and ideal dry-air density for buoyancy and Reynolds number. Prepared
Warp supports spherical Stokes settling with no supplied efficiency.

**Attributes**

- `distribution_type` (`str`) — Particle representation for this strategy.
- `settling_model` — "stokes" (default) or "drag". CPU checkpoints require the same law on resume.
- `shape_factor` — Drag multiplier for settling at equal volume.
- `collision_efficiency` (`CollisionEfficiency | None`) — Optional constant or radius-pair function. CPU checkpoints support constants only.

**Examples**

```py
import particula as par
strategy = par.dynamics.SedimentationCoagulationStrategy(
    "discrete", settling_model="drag"
)
```

> **References**
>
> - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric Chemistry and
>   Physics, Chapter 13, Equation 13A.4, Wiley.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/sedimentation_coagulation_strategy.py#L36-L171)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy.settling_model

*attribute* · *instance attribute*

```python
settling_model = settling_model
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/sedimentation_coagulation_strategy.py#L92-L92)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy.shape_factor

*attribute* · *instance attribute*

```python
shape_factor = shape_factor
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/sedimentation_coagulation_strategy.py#L93-L93)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type: str
```

Inherited from: `particula.dynamics._settling.SettlingShape`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L18-L18)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy.particle_resolved_bins_number

*attribute* · *instance attribute*

```python
particle_resolved_bins_number = particle_resolved_kernel_bins_number
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L377-L379)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy.particle_resolved_bins_per_decade

*attribute* · *instance attribute*

```python
particle_resolved_bins_per_decade = particle_resolved_kernel_bins_per_decade
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L380-L382)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy.particle_resolved_radius

*attribute* · *instance attribute*

```python
particle_resolved_radius = particle_resolved_kernel_radius
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L376-L376)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L374-L374)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy.use_direct_kernel

*attribute* · *instance attribute*

```python
use_direct_kernel = use_direct_kernel
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L383-L383)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy.collision_efficiency

*property* · *writable*

```python
collision_efficiency: CollisionEfficiency | None
```

Return the configured collision efficiency or radius-pair law.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/sedimentation_coagulation_strategy.py#L97-L99)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy.__init__

*method*

```python
def __init__(distribution_type: str, *, settling_model: str = 'stokes', shape_factor: ShapeFactor = 1.0, collision_efficiency: CollisionEfficiency | None = None)
```

Initialize the sedimentation coagulation strategy.

**Parameters**

- `distribution_type` (`str`) — Type of particle distribution ("discrete", "continuous_pdf", or "particle_resolved").
- `settling_model` (`str`) (default: `'stokes'`) — "stokes" (default) or "drag" for particles with mean effective density greater than air density.
- `shape_factor` (`ShapeFactor`) (default: `1.0`) — Drag ratio ≥ 1 at the volume-equivalent diameter. Scalar or one per fixed bin. Resolved particles need a scalar.
- `collision_efficiency` (`CollisionEfficiency | None`) (default: `None`) — Dimensionless constant or deterministic function of (smaller radius, larger radius) in metres with finite nonnegative values. None uses unit efficiency.

**Raises**

- `ValueError` — Invalid distribution, settling law or constant.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/sedimentation_coagulation_strategy.py#L66-L94)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy.dimensionless_kernel

*method*

```python
def dimensionless_kernel(diffusive_knudsen: NDArray[np.float64], coulomb_potential_ratio: NDArray[np.float64]) -> NDArray[np.float64]
```

Raise NotImplementedError for dimensionless kernel in sedimentation
strategy.

This method is not applicable to sedimentation-based collisions.

**Parameters**

- `diffusive_knudsen` (`NDArray[np.float64]`) — The diffusive Knudsen number [dimensionless].
- `coulomb_potential_ratio` (`NDArray[np.float64]`) — The Coulomb potential ratio [dimensionless].

**Raises**

- `NotImplementedError` — Always raised for this strategy.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/sedimentation_coagulation_strategy.py#L105-L128)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy.kernel

*method*

```python
def kernel(particle: ParticleData, temperature: float, pressure: float) -> Union[float, NDArray[np.float64]]
```

Compute the sedimentation coagulation kernel [m^3/s].

Uses the Seinfeld & Pandis (2016) sedimentation kernel via
`get_sedimentation_kernel_sp2016_via_system_state`.

**Parameters**

- `particle` (`ParticleData`) — Particle data providing particle radius and density.
- `temperature` (`float`) — The system temperature [K].
- `pressure` (`float`) — The system pressure [Pa].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The sedimentation coagulation kernel.

**Examples**

```py
k_values = strategy.kernel(
    particle_data, temperature=298.15, pressure=101325
)
# k_values may be a single float or an array
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/sedimentation_coagulation_strategy.py#L130-L171)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy._select_bins

*method*

```python
def _select_bins(size: int, selected: np.ndarray) -> Self
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Apply the material mask to χ without changing process state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L49-L59)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy._validate_shape_mode

*method*

```python
def _validate_shape_mode() -> None
```

Inherited from: `particula.dynamics._settling.SettlingShape`

Recheck mutable distribution controls even for empty populations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/_settling.py#L20-L25)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy._diffusive_potential_ratio

*method*

```python
def _diffusive_potential_ratio(particle: ParticleData, temperature: float) -> float | NDArray[np.float64]
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

Return the potential ratio for the selected contact model.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L708-L714)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy._transport_radius

*method*

```python
def _transport_radius(particle: ParticleData) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

Return radii [m] for friction and diffusive contact diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L704-L706)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy.coulomb_potential_ratio

*method*

```python
def coulomb_potential_ratio(particle: ParticleData, temperature: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

Calculate the Coulomb potential ratio for each particle.

This ratio characterizes the influence of electrostatic forces on
coagulation processes. CPU ``ParticleData`` inputs are supported only
for ``n_boxes == 1``.

**Parameters**

- `particle` (`ParticleData`) — The particle data.
- `temperature` (`float`) — The gas-phase temperature [K].

**Returns**

- (`NDArray[np.float64]`) — NDArray[np.float64]: Coulomb potential ratio(s) [dimensionless].

**Raises**

- `ValueError` — If a CPU ``ParticleData`` input has ``n_boxes != 1``.

**Examples**

```py
phi = strategy.coulomb_potential_ratio(particle, 298.15)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L768-L803)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy.diffusive_knudsen

*method*

```python
def diffusive_knudsen(particle: ParticleData, temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

Calculate the diffusive Knudsen number for each particle pair.

The Knudsen number is used to characterize the relative importance of
diffusion-controlled processes. CPU ``ParticleData`` inputs are
supported only for ``n_boxes == 1``.

**Parameters**

- `particle` (`ParticleData`) — The particle data.
- `temperature` (`float`) — The gas-phase temperature [K].
- `pressure` (`float`) — The gas-phase pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — NDArray[np.float64]: Diffusive Knudsen number(s) [dimensionless].

**Raises**

- `ValueError` — If a CPU ``ParticleData`` input has ``n_boxes != 1``.

**Examples**

```py
knudsen_nums = strategy.diffusive_knudsen(particle, 298.15, 101325)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L716-L766)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy.friction_factor

*method*

```python
def friction_factor(particle: ParticleData, temperature: float, pressure: float) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

Compute the friction factor for each particle in the aerosol.

Considers dynamic viscosity, mean free path, and slip correction to
determine the friction factor [kg/s]. CPU ``ParticleData``
inputs are supported only for ``n_boxes == 1``.

**Parameters**

- `particle` (`ParticleData`) — The particle data for which to compute friction factor.
- `temperature` (`float`) — Gas temperature [K].
- `pressure` (`float`) — Gas pressure [Pa].

**Returns**

- (`NDArray[np.float64]`) — NDArray[np.float64]: Friction factor(s) [kg/s].

**Raises**

- `ValueError` — If a CPU ``ParticleData`` input has ``n_boxes != 1``.

**Examples**

```py
fr = strategy.friction_factor(particle, 298.15, 101325)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L805-L862)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy.gain_rate

*method*

```python
def gain_rate(particle: ParticleData, kernel: NDArray[np.float64]) -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

Calculate the coagulation gain rate.

Rates use 1/m^3/s for PMF and 1/m^4/s for radius PDF.
PDF births use physical material volumes and retain the declared
radius coordinate for integration, including after growth.

CPU ``ParticleData`` inputs are supported only for ``n_boxes == 1``.

**Parameters**

- `particle` (`ParticleData`) — The particle data used in the calculation.
- `kernel` (`NDArray[np.float64]`) — The coagulation kernel [m^3/s].

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The gain rate in 1/m^3/s for PMF or 1/m^4/s for radius PDF.

**Raises**

- `ValueError` — If a nonempty PDF lacks positive, strictly
increasing material volumes.
- `ValueError` — If the distribution type is invalid.
- `ValueError` — If a CPU ``ParticleData`` input has ``n_boxes != 1``.

**Examples**

```py
gain = strategy.gain_rate(particle, k_val)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L528-L607)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy.loss_rate

*method*

```python
def loss_rate(particle: ParticleData, kernel: NDArray[np.float64], *, algorithm_mode: str = 'optimized') -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

Calculate the coagulation loss rate.

Rates use 1/m^3/s for PMF and 1/m^4/s for radius PDF.

CPU ``ParticleData`` inputs are supported only for ``n_boxes == 1``.

**Parameters**

- `particle` (`ParticleData`) — The particle data for which the loss rate is calculated.
- `kernel` (`NDArray[np.float64]`) — The coagulation kernel [m^3/s].
- `algorithm_mode` (`str`) (default: `'optimized'`) — Implementation mode: ``"optimized"`` (default) or ``"reference"``.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — The loss rate in 1/m^3/s for PMF or 1/m^4/s for radius PDF.

**Raises**

- `ValueError` — If the distribution type is invalid.
- `ValueError` — If a CPU ``ParticleData`` input has ``n_boxes != 1``.

**Examples**

```py
loss = strategy.loss_rate(particle, k_val)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L442-L526)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy.net_rate

*method*

```python
def net_rate(particle: ParticleData, temperature: float, pressure: float, *, algorithm_mode: str = 'optimized') -> Union[float, NDArray[np.float64]]
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

Compute the net coagulation rate as gain minus loss.

Rates use 1/m^3/s for PMF and 1/m^4/s for radius PDF.

CPU ``ParticleData`` inputs are supported only for ``n_boxes == 1``.

**Parameters**

- `particle` (`ParticleData`) — The particle data.
- `temperature` (`float`) — The gas-phase temperature [K].
- `pressure` (`float`) — The gas-phase pressure [Pa].
- `algorithm_mode` (`str`) (default: `'optimized'`) — Implementation mode: ``"optimized"`` (default) or ``"reference"``.

**Returns**

- (`Union[float, NDArray[np.float64]]`) — float or NDArray[np.float64] : The net coagulation rate
- (`Union[float, NDArray[np.float64]]`) — in 1/m^3/s for PMF or 1/m^4/s for radius PDF.
- (`Union[float, NDArray[np.float64]]`) — Positive values mean net gain; negative values mean net loss.

**Raises**

- `ValueError` — If a CPU ``ParticleData`` input has ``n_boxes != 1``.

**Examples**

```py
net = strategy.net_rate(particle, 298.15, 101325)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L609-L650)

### particula.dynamics.coagulation.coagulation_strategy.sedimentation_coagulation_strategy.SedimentationCoagulationStrategy.step

*method*

```python
def step(particle: ParticleData, temperature: float, pressure: float, time_step: float, *, algorithm_mode: str = 'optimized') -> ParticleData
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

Perform a single coagulation step over a specified time interval.

Update density populations from their net rate or merge selected
resolved collisions. Explicit distribution metadata and a single box
are required, including on zero-duration calls.

**Parameters**

- `particle` (`ParticleData`) — The particle data to update.
- `temperature` (`float`) — The gas-phase temperature [K].
- `pressure` (`float`) — The gas-phase pressure [Pa].
- `time_step` (`float`) — The timestep over which to integrate [s].
- `algorithm_mode` (`str`) (default: `'optimized'`) — Implementation mode: ``"optimized"`` (default) or ``"reference"``.

**Returns**

- `ParticleData` (`ParticleData`) — The identical updated native container.

**Raises**

- `TypeError` — If particle is not ParticleData.
- `ValueError` — If distribution metadata is absent or unsupported,
or if a CPU ParticleData input has ``n_boxes != 1``.

**Examples**

```py
updated_particle = strategy.step(particle, 298.15, 101325, 1.0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L652-L702)
