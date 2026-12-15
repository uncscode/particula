# Particula Design

To check how particle size affects collisions, start with the kernel for
two radii. You can then use the same calculation in a simulation by choosing
a strategy that supplies the radii from the current population.

## Choosing a paradigm

| Preference | Use case | Recommendation |
|------------|----------|----------------|
| Procedural / notebooks | Quick calculations, teaching demos | Stick to `get_` functions. |
| OO / large experiments | Multiple interacting processes, validation, swapping kernels | Use Builders + Strategies. |

## 1. Procedural: Functional core – “verb‑phrased” helpers

For the Saffman–Turner shear kernel, supply radii in metres. The
`via_system_state` helper uses the air temperature and density to calculate
kinematic viscosity. No particle counts or timestep enter this calculation.

Run this in a Python session with [Particula installed](../../guide/getting-started/installation/index.md).
The two radii are 100 and 200 nm. Compare the two diagonal entries to see
what happens when both particles in a pair double in size.

```python
import numpy as np
import particula as par

particle_radius = np.array([100e-9, 200e-9])
eddy_dissipation = 0.01  # m²/s³
temperature = 298.15  # K
fluid_density = 1.225  # kg/m³

kernel = par.dynamics.get_turbulent_shear_kernel_st1956_via_system_state(
    particle_radius=particle_radius,
    turbulent_dissipation=eddy_dissipation,
    temperature=temperature,
    fluid_density=fluid_density,
)
print(kernel)
```

Each row selects the first radius and each column selects the second, in
input order. Read the entries as collision kernels in m³/s.

| First radius | 100 nm partner | 200 nm partner |
| --- | ---: | ---: |
| 100 nm | 2.674 × 10⁻¹⁹ | 9.025 × 10⁻¹⁹ |
| 200 nm | 9.025 × 10⁻¹⁹ | 2.139 × 10⁻¹⁸ |

The mixed pair appears twice because exchanging partners leaves the kernel
unchanged. At fixed dissipation and viscosity, the kernel scales with the
cube of the radius sum. Going from 100 + 100 nm to 200 + 200 nm doubles
that sum, so `kernel[1, 1] / kernel[0, 0]` is eight.

A diagonal entry describes two particles of the same size. To predict how
often they collide, you also need the
[number of distinct pairs and the air volume](../../theory/dynamics/brownian-coagulation.md#counting-encounters-between-two-size-bins).

## 2. Object‑oriented: – “noun‑phrased” abstractions

To include both Brownian motion and turbulent shear in a discrete
population, build one strategy for each mechanism. Set both distribution
types to `"discrete"` so the two strategies interpret the same bins.
The [builder and strategy overview](object-oriented-patterns.md) explains
which checks happen during construction.

```python
import particula as par

# Step 1: Build your individual strategies
brownian_strategy = (  # using a builder for the Brownian kernel
    par.dynamics.BrownianCoagulationBuilder()
    .set_distribution_type("discrete")
    .build()
)

turbulent_strategy = (  # directly creating the strategy
    par.dynamics.TurbulentShearCoagulationStrategy(
        distribution_type="discrete",
        turbulent_dissipation=0.01,    # example value [m^2/s^3]
        fluid_density=1.225            # air at sea level [kg/m^3]
    )
)

# Step 2: Combine strategies with the builder
builder = par.dynamics.CombineCoagulationStrategyBuilder()
builder.set_strategies([brownian_strategy, turbulent_strategy])
combined_strategy = builder.build()

# Step 3: Use the combined strategy in a coagulation process
coagulation_process = par.dynamics.Coagulation(
    coagulation_strategy=combined_strategy
)
```

The combined strategy adds the two kernels entry by entry. Its diagonal
ratio can differ from eight because the Brownian term has its own size
dependence. The code above only configures the process. To advance a
population, use this `coagulation_process` with a discrete aerosol as in
the [CPU coagulation guide](../../guide/processes/coagulation.md#runnable-entry-point-coagulation).

## Naming conventions

- **Functions** → `get_<quantity>[_via_system_state]`  
- **Classes** → `<Descriptor><PatternName>` (`TurbulentShearCoagulationStrategy`, `ParticleDataBuilder`)

For example, search for `turbulent_shear` to find the function, then
`TurbulentShear` to find the classes that configure and call it.

## Algorithm modes (`algorithm_mode`)

When a native NumPy CPU or GPU process provides alternative numerical
implementations, expose them through a consistent `algorithm_mode` keyword on
public process runnables (such as `Coagulation(..., algorithm_mode="optimized")`),
standalone CPU kernel/rate helpers, and concrete GPU configurations (such as
`CoagulationMechanismConfig`):

- **`"optimized"` (default)**: an algebraically equivalent fast implementation
  of the same physical model and sampling law (agreeing within fp64 rounding
  tolerance), with explicit fallback to the reference formula outside its
  qualified normal range.
- **`"reference"`**: the direct, textbook implementation kept intact for
  scientific readability, equation-by-equation auditing, exact pre-optimization
  reproduction, and A/B benchmarking.
- **Approximate or regime-restricted implementations**: methods that change the
  physical model, trade numerical accuracy for speed, or apply only within a
  specific concentration, size, or charge regime must be added as **explicitly
  named opt-in modes** with preflight domain-of-validity checks rather than
  folded into `"optimized"`.

Keep `algorithm_mode` independent of execution backend (native NumPy CPU, Warp
CPU, or CUDA), physical model, distribution type, and statistical sampling
algorithm. Both CPU (`CPUSimulation`) and GPU prepared plans/checkpoints record
`algorithm_mode` selections so saved states cannot silently resume under a
different numerical path.

## Future evolution

Performance work (Warp/Numba/C++) follows the "retain the reference, keep the
interface" rule—strategies and processes automatically inherit algebraically
equivalent speed-ups under `algorithm_mode="optimized"` while keeping
`algorithm_mode="reference"` callable for verification.

---
