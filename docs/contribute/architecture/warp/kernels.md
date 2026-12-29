# Kernels and Function Inlining for Particle Simulation

These are standalone Warp teaching patterns, not Particula native container or
process APIs. Snippets share surrounding definitions and may require a CUDA
device where explicitly selected. They do not validate coupled aerosol physics,
conservation, performance or public-step autodiff. For the supported native path,
use [GPU foundations](../../../guide/data-model/index.md)
and its executed direct/resident examples.


## Introduction

Kernels are the fundamental building blocks of parallel computation in Warp. For particula, kernels enable massively parallel computation of aerosol dynamics where each particle can be processed independently.

## Kernel Basics

### Defining a Kernel

Save this definition and the [launch below](#launching-kernels) in one
Python file. Use the [Warp installation](index.md#installation) from the
primer. For a sphere of diameter `d` in metres and density `ρ` in kg/m³,
the mass is `ρ π d³ / 6` in kg. A radius passed as the diameter makes
the result eight times too small.

```python
import numpy as np
import warp as wp

PI = wp.constant(3.141592653589793)


@wp.kernel
def compute_particle_masses(
    diameters: wp.array(dtype=float),
    densities: wp.array(dtype=float),
    masses: wp.array(dtype=float),
):
    """Compute particle mass from diameter and density."""
    tid = wp.tid()
    
    # Volume of sphere: (4/3) * pi * r^3
    radius = diameters[tid] * 0.5
    volume = (4.0 / 3.0) * PI * radius * radius * radius
    
    masses[tid] = densities[tid] * volume
```

### Key Characteristics

1. **Thread Index**: Use `wp.tid()` to get the current particle's index
2. **Type Annotations**: All parameters must have Warp type annotations
3. **Parallel Execution**: Each particle is processed independently
4. **No Return Values**: Kernels write results to output arrays

### Launching Kernels

Run the file on Warp CPU with two spheres of equal density. Doubling
the diameter should multiply the mass by eight. Check the absolute
masses too, since a shared radius error preserves that ratio.

```python
device = "cpu"
diameters = wp.array([1e-6, 2e-6], dtype=float, device=device)
densities = wp.array([1000.0, 1000.0], dtype=float, device=device)
n_particles = diameters.size
masses = wp.zeros_like(diameters)
wp.launch(
    compute_particle_masses,
    dim=n_particles,
    inputs=[diameters, densities],
    outputs=[masses],
    device=device,
)
expected_kg = np.array([5.23598776e-16, 4.18879020e-15])
np.testing.assert_allclose(masses.numpy(), expected_kg, rtol=1e-6, atol=0.0)
```

Warp uses single precision for `float` here. Set the absolute tolerance
to zero because even a zero mass would pass a check with an absolute
tolerance of 10⁻⁸ kg.

## Function Inlining

### Warp Functions

Functions decorated with `@wp.func` can be called from kernels and are automatically inlined during compilation for optimal performance.

The [Davies slip correction](../../../theory/properties/drag-inertia-settling.md#theory-3.3.1-eq1)
uses the mean free path λ divided by the particle radius. For diameter
`d`, this gives `Kn = 2λ/d`, so `exp(-1.10/Kn)` equals `exp(-0.55 d/λ)`.
At `d = 100 nm` and `λ = 68 nm`, expect `Kn = 1.36` and `Cc = 2.95181`.

```python
import warp as wp


@wp.func
def knudsen_number(diameter: float, mean_free_path: float) -> float:
    """Calculate Knudsen number for a particle."""
    return 2.0 * mean_free_path / diameter

@wp.func
def cunningham_correction(knudsen: float) -> float:
    """Cunningham slip correction factor."""
    # Cc = 1 + Kn * (A1 + A2 * exp(-A3/Kn))
    A1 = 1.257
    A2 = 0.400
    A3 = 1.10
    return 1.0 + knudsen * (A1 + A2 * wp.exp(-A3 / knudsen))

@wp.kernel
def compute_slip_corrections(
    diameters: wp.array(dtype=float),
    mean_free_path: float,
    corrections: wp.array(dtype=float),
):
    """Compute Cunningham slip correction for each particle."""
    tid = wp.tid()
    kn = knudsen_number(diameters[tid], mean_free_path)
    corrections[tid] = cunningham_correction(kn)
```

### Benefits of Inlining

1. **Zero Overhead**: Function calls are eliminated at compile time
2. **Optimization**: Compiler can optimize across function boundaries
3. **Code Reuse**: Write modular physics functions without performance penalty
4. **Type Safety**: Full type checking at compile time

## Advanced Kernel Patterns

### Multi-Dimensional Kernels

For particle-particle interactions like coagulation:

```python
@wp.kernel
def compute_coagulation_kernel_matrix(
    diameters: wp.array(dtype=float),
    kernel_matrix: wp.array2d(dtype=float),
    temperature: float,
    viscosity: float,
    k_boltzmann: float,  # from particula.util.constants.BOLTZMANN_CONSTANT
):
    """Compute coagulation kernel K(i,j) for all particle pairs."""
    i, j = wp.tid()
    
    d_i = diameters[i]
    d_j = diameters[j]
    
    # Brownian coagulation kernel
    coag_kernel = (2.0 * k_boltzmann * temperature / (3.0 * viscosity)) * \
                  (d_i + d_j) * (1.0/d_i + 1.0/d_j)
    
    kernel_matrix[i, j] = coag_kernel

# Launch with constants from particula.util.constants
from particula.util.constants import BOLTZMANN_CONSTANT
wp.launch(compute_coagulation_kernel_matrix, 
          dim=(n_particles, n_particles), 
          inputs=[diameters, kernel_matrix, temperature, viscosity,
                  float(BOLTZMANN_CONSTANT)])
```

### Conditional Logic

```python
@wp.kernel
def classify_particles(
    diameters: wp.array(dtype=float),
    classifications: wp.array(dtype=int),
):
    """Classify particles by size regime."""
    tid = wp.tid()
    d = diameters[tid]
    
    # PM2.5: < 2.5 microns, PM10: < 10 microns
    if d < 2.5e-6:
        classifications[tid] = 0  # PM2.5 (fine)
    elif d < 10.0e-6:
        classifications[tid] = 1  # PM10 (coarse)
    else:
        classifications[tid] = 2  # Large particles
```

### Atomic Operations

For operations that need synchronization across particles (e.g., total mass):

```python
@wp.kernel
def compute_total_mass(
    masses: wp.array(dtype=float),
    concentrations: wp.array(dtype=float),
    total_mass: wp.array(dtype=float),
):
    """Compute total aerosol mass concentration."""
    tid = wp.tid()
    mass_conc = masses[tid] * concentrations[tid]
    wp.atomic_add(total_mass, 0, mass_conc)
```

## Performance Considerations

### Best Practices

1. **Minimize Memory Access**: Reuse loaded particle properties
2. **Avoid Divergence**: Keep conditional branches minimal
3. **Use Local Variables**: Store frequently accessed data in registers
4. **Coalesce Memory Access**: Access particle arrays in contiguous patterns

### Example: Optimized Condensation Kernel

Physical constants are passed as kernel parameters from
`particula.util.constants` — never hardcoded in kernel code. This ensures
exact parity with the Python/NumPy implementations and a single source of
truth for all constants.

```python
@wp.func
def saturation_vapor_pressure(
    temperature: float,
    latent_heat: float,      # passed from Python side
    gas_constant_vapor: float,  # passed from Python side
    ref_temperature: float,  # passed from Python side
    ref_pressure: float,     # passed from Python side
) -> float:
    """Clausius-Clapeyron equation for water vapor.
    
    Must match the Python equivalent exactly — no approximations.
    """
    return ref_pressure * wp.exp(
        (latent_heat / gas_constant_vapor)
        * (1.0 / ref_temperature - 1.0 / temperature)
    )

@wp.func
def kelvin_effect(
    diameter: float,
    surface_tension: float, 
    molar_mass: float,
    density: float, 
    temperature: float,
    gas_constant: float,  # from particula.util.constants.GAS_CONSTANT
) -> float:
    """Kelvin effect correction for small droplets."""
    exponent = (4.0 * surface_tension * molar_mass) / \
               (gas_constant * temperature * density * diameter)
    return wp.exp(exponent)

@wp.kernel
def compute_condensation_rates(
    diameters: wp.array(dtype=float),
    temperatures: wp.array(dtype=float),
    vapor_pressures: wp.array(dtype=float),
    growth_rates: wp.array(dtype=float),
    surface_tension: float,
    molar_mass: float,
    density: float,
    diffusion_coeff: float,
    gas_constant: float,  # from particula.util.constants.GAS_CONSTANT
    latent_heat: float,
    gas_constant_vapor: float,
    ref_temperature: float,
    ref_pressure: float,
):
    """Compute condensation growth rate for each particle.
    
    All physical constants passed as parameters — see launch call below.
    """
    tid = wp.tid()
    
    # Load particle properties once
    d = diameters[tid]
    T = temperatures[tid]
    p_vapor = vapor_pressures[tid]
    
    # Compute equilibrium vapor pressure with Kelvin effect
    p_sat = saturation_vapor_pressure(
        T, latent_heat, gas_constant_vapor, ref_temperature, ref_pressure
    )
    kelvin = kelvin_effect(d, surface_tension, molar_mass, density, T,
                           gas_constant)
    p_eq = p_sat * kelvin
    
    # Supersaturation
    S = p_vapor / p_eq - 1.0
    
    # Growth rate (Maxwell equation)
    growth_rates[tid] = (2.0 * diffusion_coeff * molar_mass * p_eq * S) / \
                        (density * gas_constant * T * d)

# Launch with constants from particula.util.constants
from particula.util.constants import GAS_CONSTANT
wp.launch(
    compute_condensation_rates,
    dim=n_particles,
    inputs=[diameters, temperatures, vapor_pressures, growth_rates,
            surface_tension, molar_mass, density, diffusion_coeff,
            float(GAS_CONSTANT), latent_heat, gas_constant_vapor,
            ref_temperature, ref_pressure],
)
```

## Debugging Kernels

### Print Statements

```python
@wp.kernel
def debug_particle_kernel(
    diameters: wp.array(dtype=float),
    masses: wp.array(dtype=float),
):
    tid = wp.tid()
    
    if tid == 0:  # Print only from first thread
        wp.printf("First particle: d=%e m, m=%e kg\n", 
                  diameters[0], masses[0])
```

### Bounds Checking

Warp automatically checks array bounds in debug mode:

```python
wp.config.verify_cuda = True  # Enable bounds checking
```

## Common Patterns for Aerosol Physics

### Particle Size Distribution Moments

```python
@wp.kernel
def compute_moments(
    diameters: wp.array(dtype=float),
    concentrations: wp.array(dtype=float),
    moments: wp.array(dtype=float),  # [M0, M1, M2, M3]
):
    """Compute size distribution moments."""
    tid = wp.tid()
    
    d = diameters[tid]
    n = concentrations[tid]
    
    # M_k = sum(n_i * d_i^k)
    wp.atomic_add(moments, 0, n)              # M0 (number)
    wp.atomic_add(moments, 1, n * d)          # M1 (divide by M0 for the mean diameter)
    wp.atomic_add(moments, 2, n * d * d)      # M2 (surface area)
    wp.atomic_add(moments, 3, n * d * d * d)  # M3 (volume/mass)
```

### Diffusion Coefficient Calculation

Check whether a Warp function gives the same diffusivity in m²/s as
Particula for three particle diameters. Save this block and the test
below as `test_diffusion.py`. Use double precision throughout so the
comparison can resolve relative differences of 10⁻¹⁰.

```python
import numpy as np
import pytest

from particula.particles import get_diffusion_coefficient
from particula.util.constants import BOLTZMANN_CONSTANT

wp = pytest.importorskip("warp")
THREE_PI = wp.constant(wp.float64(3 * np.pi))


@wp.func
def stokes_einstein_diffusion(
    diameter: wp.float64,
    temperature: wp.float64,
    viscosity: wp.float64,
    slip_correction: wp.float64,
    k_boltzmann: wp.float64,
) -> wp.float64:
    drag = THREE_PI * viscosity * diameter
    return k_boltzmann * temperature * slip_correction / drag
```

## Testing Warp Kernels

<span id="principle-exact-parity-with-python-numpy"></span>

### Compare with Python and NumPy

The Warp function takes diameter and slip correction separately.
Particula's `get_diffusion_coefficient` takes temperature and aerodynamic
mobility. Compute mobility on the host as slip correction divided by
Stokes drag, `3 π η d`, where `η` is dynamic viscosity in Pa s. Use
the same prescribed slip corrections on both sides so the test isolates
the conversion to diffusivity.

### Pattern: Lightweight Wrapper Kernels

Call `@wp.func` from a small kernel and write one result per diameter.
Append this block to the file, then run `python -m pytest -q test_diffusion.py`
in an environment with pytest and Warp.

```python
@wp.kernel
def diffusion_kernel(
    diameters: wp.array(dtype=wp.float64),
    slips: wp.array(dtype=wp.float64),
    temperature: wp.float64,
    viscosity: wp.float64,
    k_boltzmann: wp.float64,
    results: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    results[i] = stokes_einstein_diffusion(
        diameters[i], temperature, viscosity, slips[i], k_boltzmann
    )


def test_diffusion_matches_numpy():
    device = "cpu"
    diameters = np.array([1e-7, 1e-6, 1e-5])  # m
    slips = np.array([1.15, 1.02, 1.001])
    temperature, viscosity = 298.15, 1.81e-5
    mobility = slips / (3 * np.pi * viscosity * diameters)
    expected = get_diffusion_coefficient(temperature, mobility)

    results = wp.zeros(3, dtype=wp.float64, device=device)
    wp.launch(
        diffusion_kernel,
        dim=diameters.size,
        inputs=[
            wp.array(diameters, dtype=wp.float64, device=device),
            wp.array(slips, dtype=wp.float64, device=device),
            temperature, viscosity, float(BOLTZMANN_CONSTANT),
        ],
        outputs=[results],
        device=device,
    )
    wp.synchronize_device(device)
    np.testing.assert_allclose(results.numpy(), expected, rtol=1e-10, atol=0)
```

### Checklist

- Look for one passing test. A skip means the interpreter could not
  import Warp.
- The smallest particle should diffuse fastest. At 100 nm diameter,
  expect about 2.78 × 10⁻¹⁰ m²/s. If every value differs by a factor of
  two, check whether the input sizes are radii.
- For a separate CUDA comparison, set `device = "cuda:0"` in the test
  after [checking the device](../../../guide/gpu/index.md#identify-the-device-before-choosing-a-workflow).

## See Also

- [Data Structures](datastructures.md) - Particle and aerosol data types
- [Aerosol Dynamics Example](teaching/fluids.md) - Coagulation, condensation
- [Particle Interactions Example](teaching/geometry.md) - Collisions, wall loss
