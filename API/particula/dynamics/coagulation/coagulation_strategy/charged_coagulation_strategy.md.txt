# particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy

*module*

Charged particle coagulation strategy.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/charged_coagulation_strategy.py#L1-L1)

## particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy._CHARGED_MODELS

*attribute* · *module attribute*

```python
_CHARGED_MODELS: dict[type[ChargedKernelStrategyABC], tuple[int, _SystemKernel]] = {HardSphereKernelStrategy: (MODEL_HARD_SPHERE, laws.get_hard_sphere_kernel_via_system_state), CoulombDyachkov2007KernelStrategy: (MODEL_DYACHKOV_2007, laws.get_coulomb_kernel_dyachkov2007_via_system_state), CoulombGatti2008KernelStrategy: (MODEL_GATTI_2008, laws.get_coulomb_kernel_gatti2008_via_system_state), CoulombGopalakrishnan2012KernelStrategy: (MODEL_GOPALAKRISHNAN_2012, laws.get_coulomb_kernel_gopalakrishnan2012_via_system_state), CoulumbChahl2019KernelStrategy: (MODEL_CHAHL_2019, laws.get_coulomb_kernel_chahl2019_via_system_state)}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/charged_coagulation_strategy.py#L46-L69)

## particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy._CHARGED_MODEL_IDS

*attribute* · *module attribute*

```python
_CHARGED_MODEL_IDS = {cls: model_id for (cls, (model_id, _)) in _CHARGED_MODELS.items()}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/charged_coagulation_strategy.py#L70-L72)

## particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy._NATIVE_DIMENSIONLESS_KERNEL

*attribute* · *module attribute*

```python
_NATIVE_DIMENSIONLESS_KERNEL = ChargedCoagulationStrategy.dimensionless_kernel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/charged_coagulation_strategy.py#L350-L350)

## particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy._NATIVE_KERNEL

*attribute* · *module attribute*

```python
_NATIVE_KERNEL = ChargedCoagulationStrategy.kernel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/charged_coagulation_strategy.py#L349-L349)

## particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy._NATIVE_LAW

*attribute* · *module attribute*

```python
_NATIVE_LAW = vars(_NATIVE_KERNEL)['_coagulation_material_kernel']
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/charged_coagulation_strategy.py#L351-L351)

## particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy._NATIVE_MODEL_DIMENSIONLESS

*attribute* · *module attribute*

```python
_NATIVE_MODEL_DIMENSIONLESS = {cls: cls.dimensionless for cls in _CHARGED_MODEL_IDS}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/charged_coagulation_strategy.py#L346-L348)

## particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy._REFERENCE_HOOKS

*attribute* · *module attribute*

```python
_REFERENCE_HOOKS = tuple(((vars(module), name, vars(module)[name]) for (module, names) in ((gas, ('get_dynamic_viscosity', 'get_molecule_mean_free_path')), (particles, ('get_knudsen_number', 'get_cunningham_slip_correction', 'get_friction_factor', 'get_coulomb_enhancement_ratio', 'get_diffusive_knudsen_number')), (charged_dimensionless_kernel, ('get_coulomb_kernel_gopalakrishnan2012', 'get_dimensional_kernel'))) for name in names))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/charged_coagulation_strategy.py#L355-L378)

## particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy._SystemKernel

*attribute* · *module attribute*

```python
_SystemKernel = Callable[..., NDArray[np.float64]]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/charged_coagulation_strategy.py#L45-L45)

## particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy.logger

*attribute* · *module attribute*

```python
logger = logging.getLogger('particula')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/charged_coagulation_strategy.py#L42-L42)

## particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy.ChargedCoagulationStrategy

*class*

```python
class ChargedCoagulationStrategy(CoagulationStrategyABC)
```

Bases: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

Charged Brownian coagulation strategy using a dimensionless kernel.

This class implements the methods defined in the CoagulationStrategyABC
abstract class. A ChargedKernelStrategyABC instance is passed to define
how the dimensionless kernel is calculated. This approach allows flexible
handling of Coulomb interactions under various regimes.

**Attributes**

- `kernel_strategy` — Instance of ChargedKernelStrategyABC used to calculate dimensionless and dimensioned kernels.

- dimensionless_kernel : Compute dimensionless kernel values for
  charged coagulation.
- kernel : Convert dimensionless kernel values into a dimensioned
  coagulation kernel.
- loss_rate : Calculate the coagulation loss rate.
- gain_rate : Calculate the coagulation gain rate.
- net_rate : Get the net coagulation rate (gain - loss).
- step : Perform a single step of coagulation.
- diffusive_knudsen : Calculate the diffusive Knudsen number.
- coulomb_potential_ratio : Compute Coulomb potential ratio.
- friction_factor : Compute the effective friction factor.

**Examples**

```py title="Example Usage"
import numpy as np
import particula as par
kernel_strategy = par.dynamics.HardSphereKernelStrategy()
charged_coag = par.dynamics.ChargedCoagulationStrategy(
    distribution_type="discrete", kernel_strategy=kernel_strategy
)
particle_data = par.particles.create_lognormal_binned_particle_data(
    distribution_type="discrete"
)
kernel_values = charged_coag.kernel(particle_data, 298.15, 101325)
```

> **References**
>
> - Seinfeld, J. H., & Pandis, S. N. "Atmospheric Chemistry and
>   Physics: From Air Pollution to Climate Change." Wiley, 2016.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/charged_coagulation_strategy.py#L130-L341)

### particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy.ChargedCoagulationStrategy.kernel_strategy

*attribute* · *instance attribute*

```python
kernel_strategy = kernel_strategy
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/charged_coagulation_strategy.py#L199-L199)

### particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy.ChargedCoagulationStrategy.distribution_type

*attribute* · *instance attribute*

```python
distribution_type = distribution_type
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L373-L373)

### particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy.ChargedCoagulationStrategy.particle_resolved_bins_number

*attribute* · *instance attribute*

```python
particle_resolved_bins_number = particle_resolved_kernel_bins_number
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L377-L379)

### particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy.ChargedCoagulationStrategy.particle_resolved_bins_per_decade

*attribute* · *instance attribute*

```python
particle_resolved_bins_per_decade = particle_resolved_kernel_bins_per_decade
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L380-L382)

### particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy.ChargedCoagulationStrategy.particle_resolved_radius

*attribute* · *instance attribute*

```python
particle_resolved_radius = particle_resolved_kernel_radius
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L376-L376)

### particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy.ChargedCoagulationStrategy.random_generator

*attribute* · *instance attribute*

```python
random_generator = np.random.default_rng()
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L374-L374)

### particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy.ChargedCoagulationStrategy.use_direct_kernel

*attribute* · *instance attribute*

```python
use_direct_kernel = use_direct_kernel
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L383-L383)

### particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy.ChargedCoagulationStrategy.__init__

*method*

```python
def __init__(distribution_type: str, kernel_strategy: ChargedKernelStrategyABC, use_direct_kernel: bool = False)
```

Initialize the ChargedCoagulationStrategy.

**Parameters**

- `distribution_type` (`str`) — The distribution type representing how particles are tracked (e.g., "discrete", "continuous_pdf", or "particle_resolved").
- `kernel_strategy` (`ChargedKernelStrategyABC`) — A ChargedKernelStrategyABC instance used to calculate dimensionless/dimensioned kernels for charged coagulation.
- `use_direct_kernel` (`bool`) (default: `False`) — Whether to compute kernel values directly for particle-resolved coagulation instead of using interpolation.

**Returns**

- `result` (`None`) — No return value.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/charged_coagulation_strategy.py#L174-L199)

### particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy.ChargedCoagulationStrategy.dimensionless_kernel

*method*

```python
def dimensionless_kernel(diffusive_knudsen: NDArray[np.float64], coulomb_potential_ratio: NDArray[np.float64]) -> NDArray[np.float64]
```

Compute the dimensionless kernel for charged coagulation.

This method delegates computation to the provided kernel strategy. It
returns the dimensionless kernel (H) as a function of the diffusive
Knudsen number and the Coulomb potential ratio.

**Parameters**

- `diffusive_knudsen` (`NDArray[np.float64]`) — Dimensionless Knudsen number(s) describing particle diffusive behavior.
- `coulomb_potential_ratio` (`NDArray[np.float64]`) — Dimensionless ratio(s) incorporating electrostatic interactions.

**Returns**

- (`NDArray[np.float64]`) — NDArray[np.float64]: Array of dimensionless kernel values.

**Examples**

```py title="Dimensionless Kernel Example"
kn = np.array([0.1, 0.2])
phi = np.array([1.0, 2.0])
dim_kernel = charged_coag.dimensionless_kernel(kn, phi)
# dim_kernel -> array of dimensionless kernel values
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/charged_coagulation_strategy.py#L201-L232)

### particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy.ChargedCoagulationStrategy.kernel

*method*

```python
def kernel(particle: ParticleData, temperature: float, pressure: float, *, algorithm_mode: str = 'optimized') -> Union[float, NDArray[np.float64]]
```

Compute the dimensioned coagulation kernel for charged particles.

This method converts the dimensionless kernel into a dimensioned
coagulation kernel by combining Coulomb parameters, the pairwise
radii of particles, reduced mass, and friction factors.

**Parameters**

- `particle` (`ParticleData`) — Particle data containing distribution, density, and concentration data.
- `temperature` (`float`) — Float specifying the system temperature (K).
- `pressure` (`float`) — Float specifying the system pressure (Pa).
- `algorithm_mode` (`str`) (default: `'optimized'`) — Implementation mode: ``"optimized"`` (default, algebraically equivalent fast path with per-particle transport reuse, exact zero-charge-product limits, and tiled symmetric evaluation) or ``"reference"`` (textbook step-by-step path).

**Returns**

- (`Union[float, NDArray[np.float64]]`) — float or NDArray[np.float64]: The dimensioned coagulation kernel value(s).

**Examples**

```py title="Dimensioned Kernel Example"
kernel_matrix = charged_coag.kernel(
    particle=my_particle, temperature=300, pressure=101325
)
# kernel_matrix -> 2D array of size (n_particles, n_particles)
```

References:
- For the Gopalakrishnan and Hogan model, see Coulomb-influenced
  collisions in aerosols and dusty plasmas (2012), Eqs. (5), (8),
  (17) and (18). https://doi.org/10.1103/PhysRevE.85.026410

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/charged_coagulation_strategy.py#L234-L341)

### particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy.ChargedCoagulationStrategy._diffusive_potential_ratio

*method*

```python
def _diffusive_potential_ratio(particle: ParticleData, temperature: float) -> float | NDArray[np.float64]
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

Return the potential ratio for the selected contact model.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L708-L714)

### particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy.ChargedCoagulationStrategy._transport_radius

*method*

```python
def _transport_radius(particle: ParticleData) -> NDArray[np.float64]
```

Inherited from: `particula.dynamics.coagulation.coagulation_strategy.coagulation_strategy_abc.CoagulationStrategyABC`

Return radii [m] for friction and diffusive contact diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/coagulation_strategy_abc.py#L704-L706)

### particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy.ChargedCoagulationStrategy.coulomb_potential_ratio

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

### particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy.ChargedCoagulationStrategy.diffusive_knudsen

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

### particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy.ChargedCoagulationStrategy.friction_factor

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

### particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy.ChargedCoagulationStrategy.gain_rate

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

### particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy.ChargedCoagulationStrategy.loss_rate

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

### particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy.ChargedCoagulationStrategy.net_rate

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

### particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy.ChargedCoagulationStrategy.step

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

## particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy._direct_charged_model

*function*

```python
def _direct_charged_model(kernel_type: type) -> tuple[int | None, _SystemKernel] | None
```

Resolve the current pair law, reserving optimized IDs for built-ins.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/charged_coagulation_strategy.py#L75-L88)

## particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy._unmodified_charged_model_id

*function*

```python
def _unmodified_charged_model_id(strategy: ChargedCoagulationStrategy) -> int | None
```

Return built-in charged model ID only when no physics hook is overridden.

Checks both class-level method identity (for subclasses) and instance
attributes (for monkeypatches) on ``strategy`` and its ``kernel_strategy``.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/coagulation_strategy/charged_coagulation_strategy.py#L91-L127)
