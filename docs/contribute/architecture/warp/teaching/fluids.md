# Aerosol Dynamics with NVIDIA Warp

These are standalone Warp teaching patterns, not Particula native container or
process APIs. Snippets share surrounding definitions and may require a CUDA
device where explicitly selected. They do not validate coupled aerosol physics,
conservation, performance or public-step autodiff. For the supported native path,
use [GPU foundations](../../../../guide/data-model/index.md)
and its executed direct/resident examples.


## Overview

This guide demonstrates how to implement aerosol dynamics simulations using NVIDIA Warp. We cover the core processes: coagulation (particle collisions), condensation/evaporation (mass transfer), and Brownian diffusion.

## Coagulation

Coagulation is the process where particles collide and merge. For aerosols, Brownian motion drives most collisions.

### Brownian Coagulation Kernel

Slip increases each particle's diffusivity. With particle diameter `d`
and mean free path λ, the [Davies fit](../../../../theory/properties/drag-inertia-settling.md#theory-3.3.1-eq1)
uses `Kn = 2λ/d`. Its exponential is `exp(-1.10/Kn)`, or equivalently
`exp(-0.55 d/λ)`. For a 100 nm particle and a 68 nm mean free path,
`Kn = 1.36` and the slip factor is `Cc = 2.95181`.

```python
import warp as wp
import numpy as np

from particula.util.constants import BOLTZMANN_CONSTANT, GAS_CONSTANT

PI = wp.constant(3.141592653589793)
K_B = wp.constant(float(BOLTZMANN_CONSTANT))


@wp.func
def cunningham_correction(diameter: float, mean_free_path: float) -> float:
    """Cunningham slip correction factor for small particles."""
    kn = 2.0 * mean_free_path / diameter
    A1, A2, A3 = 1.257, 0.400, 1.10
    return 1.0 + kn * (A1 + A2 * wp.exp(-A3 / kn))

@wp.func
def diffusion_coefficient(
    diameter: float,
    temperature: float,
    viscosity: float,
    mean_free_path: float,
) -> float:
    """Stokes-Einstein diffusion coefficient with slip correction."""
    Cc = cunningham_correction(diameter, mean_free_path)
    return (K_B * temperature * Cc) / (3.0 * PI * viscosity * diameter)

@wp.func
def brownian_coagulation_kernel(
    d_i: float,
    d_j: float,
    temperature: float,
    viscosity: float,
    mean_free_path: float,
) -> float:
    """Compute Brownian coagulation kernel K(d_i, d_j).
    
    This is the rate coefficient for collision between particles
    of diameters d_i and d_j due to Brownian motion.
    """
    # Diffusion coefficients
    D_i = diffusion_coefficient(d_i, temperature, viscosity, mean_free_path)
    D_j = diffusion_coefficient(d_j, temperature, viscosity, mean_free_path)
    
    # Collision kernel: K = 2*pi*(D_i + D_j)*(d_i + d_j)
    return 2.0 * PI * (D_i + D_j) * (d_i + d_j)
```

### Coagulation Rate Computation

```python
@wp.kernel
def compute_coagulation_rates(
    diameters: wp.array(dtype=float),
    concentrations: wp.array(dtype=float),
    coag_rates: wp.array(dtype=float),
    temperature: float,
    viscosity: float,
    mean_free_path: float,
    n_bins: int,
):
    """Compute coagulation loss rate for each size bin."""
    i = wp.tid()
    d_i = diameters[i]
    n_i = concentrations[i]
    
    rate = float(0.0)
    
    # Sum over all collision partners
    for j in range(n_bins):
        d_j = diameters[j]
        n_j = concentrations[j]
        
        K_ij = brownian_coagulation_kernel(
            d_i, d_j, temperature, viscosity, mean_free_path
        )
        
        # Loss rate: dn_i/dt = -sum_j(K_ij * n_i * n_j)
        rate -= K_ij * n_i * n_j
    
    coag_rates[i] = rate

@wp.kernel
def build_coagulation_matrix(
    diameters: wp.array(dtype=float),
    kernel_matrix: wp.array2d(dtype=float),
    temperature: float,
    viscosity: float,
    mean_free_path: float,
):
    """Build full coagulation kernel matrix K[i,j]."""
    i, j = wp.tid()
    
    kernel_matrix[i, j] = brownian_coagulation_kernel(
        diameters[i], diameters[j],
        temperature, viscosity, mean_free_path
    )
```

### Particle-Resolved Coagulation

A pair kernel `K` has units of m³/s. Multiplying by the step duration
gives a volume, so comparing `K dt` directly with a uniform random
number gives the wrong probability. For one isolated pair of
unit-count particles in a well-mixed volume `V`, the constant collision
rate is `K / V`. With `K = 1e-15` m³/s, `dt = 1` s and `V = 1e-14` m³,
the probability of a collision is `1 - exp(-0.1)`, about 9.52%.

With more particles, two threads may nominate the same partner. Only
apply disjoint pairs in a parallel merge pass, otherwise both threads
could count the same mass. See [direct coagulation](../../../../guide/gpu/direct/coagulation.md)
for Particula's sampler and its population requirements.

## Condensation and Evaporation

Mass transfer between gas phase and particles due to vapor pressure differences.

### Saturation and Kelvin Effect

```python
@wp.func
def saturation_vapor_pressure_water(temperature: float) -> float:
    """Saturation vapor pressure of water (Clausius-Clapeyron).
    
    Returns pressure in Pa.
    """
    T0 = 273.15  # Reference temperature (K)
    P0 = 611.2   # Reference pressure (Pa)
    L_v = 2.5e6  # Latent heat of vaporization (J/kg)
    R_v = 461.5  # Gas constant for water vapor (J/kg/K)
    
    return P0 * wp.exp((L_v / R_v) * (1.0/T0 - 1.0/temperature))

@wp.func
def kelvin_factor(
    diameter: float,
    surface_tension: float,
    molar_mass: float,
    density: float,
    temperature: float,
    gas_constant: float,  # from particula.util.constants.GAS_CONSTANT
) -> float:
    """Kelvin effect: increased vapor pressure over curved surface.
    
    Important for particles < 100 nm.
    gas_constant passed from particula.util.constants.GAS_CONSTANT.
    """
    exponent = (4.0 * surface_tension * molar_mass) / \
               (gas_constant * temperature * density * diameter)
    return wp.exp(exponent)

@wp.func
def equilibrium_saturation(
    diameter: float,
    dry_diameter: float,
    kappa: float,
    surface_tension: float,
    molar_mass: float,
    density: float,
    temperature: float,
    gas_constant: float,
) -> float:
    """Equilibrium saturation ratio including Raoult and Kelvin effects.
    
    Kappa-Kohler theory for hygroscopic growth.
    """
    # Kelvin term
    kelvin = kelvin_factor(diameter, surface_tension, molar_mass, 
                           density, temperature, gas_constant)
    
    # Raoult term (water activity from kappa)
    d_dry3 = dry_diameter * dry_diameter * dry_diameter
    d_wet3 = diameter * diameter * diameter
    a_w = (d_wet3 - d_dry3) / (d_wet3 - d_dry3 * (1.0 - kappa))
    
    return a_w * kelvin
```

### Condensation Growth Rate

For a spherical particle with a fixed dry core, growth adds a shell of
water. Multiplying the transfer coefficient (m³/s) by the vapor mass
concentration difference (kg/m³) gives a mass rate. Divide by the change
in water mass per metre of diameter, `ρ_w π d² / 2`, to obtain m/s.
The surrounding vapor concentration is prescribed in this illustration.

```python
@wp.func
def mass_transfer_coefficient(
    diameter: float,
    diffusivity: float,
    mean_free_path: float,
    accommodation: float,
) -> float:
    """Fuchs-Sutugin correction for transition regime mass transfer."""
    kn = 2.0 * mean_free_path / diameter
    
    # Fuchs-Sutugin factor
    beta = (1.0 + kn) / \
           (1.0 + (4.0/(3.0*accommodation) + 0.377) * kn + \
            4.0/(3.0*accommodation) * kn * kn)
    
    return 2.0 * PI * diameter * diffusivity * beta

@wp.kernel
def compute_condensation_rates(
    diameters: wp.array(dtype=float),
    dry_diameters: wp.array(dtype=float),
    growth_rates: wp.array(dtype=float),
    temperature: float,
    saturation_ratio: float,
    vapor_diffusivity: float,
    mean_free_path: float,
    surface_tension: float,
    molar_mass: float,
    water_density: float,
    kappa: float,
    accommodation: float,
    gas_constant: float,  # from particula.util.constants.GAS_CONSTANT
):
    """Compute diameter growth rate dd/dt for each particle."""
    tid = wp.tid()
    
    d = diameters[tid]
    d_dry = dry_diameters[tid]
    
    # Equilibrium saturation for this particle
    S_eq = equilibrium_saturation(
        d, d_dry, kappa, surface_tension, molar_mass,
        water_density, temperature, gas_constant
    )
    
    # Supersaturation driving force
    delta_S = saturation_ratio - S_eq
    
    # Mass transfer coefficient
    k_m = mass_transfer_coefficient(
        d, vapor_diffusivity, mean_free_path, accommodation
    )
    
    # Saturation vapor pressure
    p_sat = saturation_vapor_pressure_water(temperature)
    
    # Divide the water mass rate by dm/dd = rho_w * pi * d^2 / 2.
    mass_rate = k_m * molar_mass * p_sat * delta_S / (gas_constant * temperature)
    growth_rates[tid] = 2.0 * mass_rate / (PI * water_density * d * d)

@wp.kernel
def integrate_condensation(
    diameters: wp.array(dtype=float),
    growth_rates: wp.array(dtype=float),
    dt: float,
    dry_diameters: wp.array(dtype=float),
):
    """Update particle diameters based on growth rates."""
    tid = wp.tid()
    
    d_new = diameters[tid] + growth_rates[tid] * dt
    
    # Evaporation can remove water, but the dry core remains.
    if d_new < dry_diameters[tid]:
        d_new = dry_diameters[tid]

    diameters[tid] = d_new
```

## Brownian Diffusion

Supply three independent standard normal draws per particle and refresh
them each step. The kernel scales each draw by `sqrt(2 D dt)`, where `D`
is the diffusion coefficient in m²/s and `dt` is the step in seconds.

### Brownian Displacement

Put the [Brownian coefficient definitions](#brownian-coagulation-kernel)
and this block in one Python file. The function `brownian_step` also
accepts fixed inputs, so you can check the scale and sign before
drawing random vectors.

Use the 1 ns step to test position storage. For a 100 nm particle in the
air below (298.15 K, viscosity 1.81 × 10⁻⁵ Pa·s and mean free path 68 nm),
the Davies correction gives $D \approx 7.12 \times 10^{-10}$ m²/s. The
kernel prescribes an overdamped Gaussian step with a standard deviation
of **1.2 nm per axis**. Near 0.3 m, adjacent float32 positions are about
30 nm apart, so a typical step would round away. Store positions in
`wp.vec3d` and convert the displacement to double precision before
adding it. The random draws can stay in `wp.vec3`.

How far would a free particle spread in 1 ns? Hold the diameter at
100 nm (no growth) and assume a sphere of density 1000 kg/m³ in still
air. With linear drag and the same slip correction, its
[velocity relaxation time](../../../../theory/properties/drag-inertia-settling.md#theory-3.3.2-eq1)
is $\tau \approx 90.6$ ns. With a stationary thermal velocity distribution,
velocities along one axis just 1 ns apart are still strongly correlated.
The [one-axis displacement variance](../../../../theory/properties/brownian-motion.md#theory-3.5.2-eq1)
at lag $t$ is $2D[t-\tau(1-e^{-t/\tau})]$
([Li and Raizen, Eq. 5](https://arxiv.org/pdf/1211.1458v1#page=3)).
Its square root gives **0.089 nm** at 1 ns. Independent diffusive steps
approximate free motion over lags much longer than $\tau$, when velocity
memory has largely decayed.

```python
@wp.func
def brownian_step(
    diffusion_coeff: float,
    dt: float,
    random_x: float,
    random_y: float,
    random_z: float,
) -> wp.vec3:
    """Scale independent standard normal draws to a displacement in metres."""
    # Standard deviation of displacement
    sigma = wp.sqrt(2.0 * diffusion_coeff * dt)
    
    return wp.vec3(
        sigma * random_x,
        sigma * random_y,
        sigma * random_z
    )

@wp.kernel
def apply_brownian_motion(
    positions: wp.array(dtype=wp.vec3d),
    diameters: wp.array(dtype=float),
    random_vectors: wp.array(dtype=wp.vec3),
    temperature: float,
    viscosity: float,
    mean_free_path: float,
    dt: float,
):
    """Apply Brownian diffusion to all particles."""
    tid = wp.tid()
    
    d = diameters[tid]
    D = diffusion_coefficient(d, temperature, viscosity, mean_free_path)
    
    # Random displacement
    rand = random_vectors[tid]
    displacement = brownian_step(D, dt, rand[0], rand[1], rand[2])
    
    positions[tid] = positions[tid] + wp.vec3d(displacement)
```

For `D = 5e-10` m²/s and `dt = 0.001` s, inputs `(1, 0, -2)` should
produce a displacement of `(1, 0, -2)` µm. For an ensemble with the same
`D`, subtract each starting position before measuring the spread. Each
coordinate should have mean near zero and standard deviation near 1 µm.
The root mean square distance is larger, about 1.73 µm, because the
squared distance sums three squared components and has mean `6 D dt`.

<span id="complete-aerosol-simulation-loop"></span>

## Which quantities change during a step?

Save the Brownian kernel and rate, saturation, growth and displacement
blocks above in order, followed by this loop. On CUDA, call
`simulate_aerosol()` for two 1 ns steps. To check how sensitive growth
is to the time step, reset the NumPy random seed to the same value
before each run and
compare the final diameters with `simulate_aerosol(n_steps=4, dt=5e-10)`.
Both runs cover 2 ns. The dry core sets a lower bound on diameter, but
that bound alone cannot establish accuracy.

To check the stored displacements, also run
`simulate_aerosol(n_steps=0)` with the same seed. Subtract those starting
positions from each run's final positions in double precision, then
multiply by `1e9` to read the displacements in nanometres. Reducing the
step changes the number of random draws, so individual paths need not
agree. At fixed $D$, two independent half steps each have half the
variance, so their sum has the same variance as one full step. The loop
updates $D$ as particles grow, but it never carries velocity from one
step to the next. Halving the step cannot recover velocity memory.
The loop defaults to CUDA. Use `device="cpu"` for a Warp CPU check and
keep the device the same across runs.

The CUDA loop below updates diameter and position. It computes a
coagulation loss rate but never applies it to `concentrations`, so the
returned concentrations retain their initial values. The fixed humidity
also supplies an external water reservoir. For a calculation that tracks
both gas and particle inventories, see the
[prepared simulation example](../../../../studies/tutorials/working-with-gpu/gpu_prepared_quick_start.py).

```python
def simulate_aerosol(
    n_particles: int = 4,
    n_steps: int = 2,
    dt: float = 1e-9,
    device: str = "cuda",
):
    """Illustrate growth and diffusion with prescribed humidity."""
    wp.init()
    
    # Environmental conditions
    temperature = 298.15  # K
    pressure = 101325.0   # Pa
    relative_humidity = 0.80
    
    # Air properties
    viscosity = 1.81e-5  # Pa·s
    mean_free_path = 6.8e-8  # m
    
    # Water properties
    surface_tension = 0.072  # N/m
    molar_mass = 0.018  # kg/mol
    water_density = 1000.0  # kg/m³
    vapor_diffusivity = 2.5e-5  # m²/s
    
    # Initialize particle population (log-normal distribution)
    geometric_mean = 100e-9  # 100 nm
    geometric_std = 1.8
    log_diameters = np.random.normal(
        np.log(geometric_mean),
        np.log(geometric_std),
        n_particles
    )
    initial_diameters = np.exp(log_diameters)
    
    # Warp arrays
    diameters = wp.array(initial_diameters, dtype=float, device=device)
    dry_diameters = wp.array(initial_diameters, dtype=float, device=device)
    positions = wp.array(
        np.random.uniform(-0.5, 0.5, (n_particles, 3)),
        dtype=wp.vec3d, device=device
    )
    concentrations = wp.array(
        np.ones(n_particles) * 1e6,  # #/m³
        dtype=float, device=device
    )
    growth_rates = wp.zeros(n_particles, dtype=float, device=device)
    coag_rates = wp.zeros(n_particles, dtype=float, device=device)
    
    # Saturation ratio from relative humidity
    saturation_ratio = relative_humidity
    
    # Simulation loop
    for step in range(n_steps):
        # 1. Compute condensation growth
        wp.launch(
            compute_condensation_rates,
            dim=n_particles,
            device=diameters.device,
            inputs=[
                diameters, dry_diameters, growth_rates,
                temperature, saturation_ratio, vapor_diffusivity,
                mean_free_path, surface_tension, molar_mass,
                water_density, 0.3,  # kappa for ammonium sulfate
                1.0,  # accommodation coefficient
                float(GAS_CONSTANT),
            ]
        )
        
        wp.launch(
            integrate_condensation,
            dim=n_particles,
            device=diameters.device,
            inputs=[diameters, growth_rates, dt, dry_diameters]
        )
        
        # 2. Compute coagulation rates
        wp.launch(
            compute_coagulation_rates,
            dim=n_particles,
            device=diameters.device,
            inputs=[
                diameters, concentrations, coag_rates,
                temperature, viscosity, mean_free_path, n_particles
            ]
        )
        
        # 3. Apply Brownian diffusion
        random_vecs = wp.array(
            np.random.randn(n_particles, 3),
            dtype=wp.vec3, device=device
        )
        wp.launch(
            apply_brownian_motion,
            dim=n_particles,
            device=diameters.device,
            inputs=[
                positions, diameters, random_vecs,
                temperature, viscosity, mean_free_path, dt
            ]
        )
        
        wp.synchronize()
        
        if step % 100 == 0:
            d_mean = np.mean(diameters.numpy())
            print(f"Step {step}: mean diameter = {d_mean*1e9:.1f} nm")
    
    return {
        "diameters": diameters.numpy(),
        "positions": positions.numpy(),
        "concentrations": concentrations.numpy(),
    }
```

## Size Distribution Moment Calculations

```python
@wp.kernel
def compute_distribution_moments(
    diameters: wp.array(dtype=float),
    concentrations: wp.array(dtype=float),
    moments: wp.array(dtype=float),  # [M0, M1, M2, M3, M6]
):
    """Compute moments of the size distribution.
    
    M0 = total number concentration
    M1 / M0 = number-weighted mean diameter for M0 > 0
    M2 = proportional to surface area
    M3 = proportional to volume/mass
    M6 = needed for optical properties
    """
    tid = wp.tid()
    
    d = diameters[tid]
    n = concentrations[tid]
    
    d2 = d * d
    d3 = d2 * d
    d6 = d3 * d3
    
    wp.atomic_add(moments, 0, n)           # M0
    wp.atomic_add(moments, 1, n * d)       # M1
    wp.atomic_add(moments, 2, n * d2)      # M2
    wp.atomic_add(moments, 3, n * d3)      # M3
    wp.atomic_add(moments, 4, n * d6)      # M6
```

## Performance Optimization

### Use Spatial Hashing for O(n) Coagulation

```python
def create_particle_grid(positions, cell_size):
    """Create spatial hash grid for efficient neighbor queries."""
    grid = wp.HashGrid(dim_x=64, dim_y=64, dim_z=64)
    
    wp.launch(
        build_particle_grid,
        dim=positions.shape[0],
        inputs=[positions, grid.id, cell_size]
    )
    
    return grid

@wp.kernel
def build_particle_grid(
    positions: wp.array(dtype=wp.vec3),
    grid: wp.uint64,
    cell_size: float,
):
    tid = wp.tid()
    wp.hash_grid_point_id(grid, tid, positions[tid])
```

## See Also

- [Kernels and Function Inlining](../kernels.md) - Kernel optimization
- [Data Structures](../datastructures.md) - Particle data types
- [Particle Interactions](geometry.md) - Wall loss, collisions
