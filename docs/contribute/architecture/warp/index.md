# NVIDIA Warp for Particle Simulation

## Overview

Move 10,000 particles for one millisecond on Warp CPU. Each particle
travels 1 µm along x and 2 µm downward, with no change along y. Checking
all three coordinates catches a launch that leaves the arrays unchanged
as well as a velocity with the wrong sign.

## Key Features

Warp compiles a kernel for the device you select. In this example each
thread updates one position, so the launch size counts particles and each
array element holds three coordinates. For a native Particula aerosol, start
with [prepared simulations](../../../guide/gpu/prepared.md).

## Core Concepts

### 1. Kernels

Warp kernels are Python functions decorated with `@wp.kernel` that execute in parallel across particles. They are compiled to native code and can run on CPU or GPU.

```python
import numpy as np
import warp as wp


@wp.kernel
def update_particle_positions(
    positions: wp.array(dtype=wp.vec3),
    velocities: wp.array(dtype=wp.vec3),
    dt: float,
):
    tid = wp.tid()
    positions[tid] = positions[tid] + velocities[tid] * dt
```

### 2. Functions

A kernel can call a function decorated with `@wp.func`. This optional
helper scales three independent standard normal draws for
[Brownian motion](teaching/fluids.md#brownian-displacement). Leave it out
of the constant-velocity check below.

```python
@wp.func
def brownian_displacement(
    diffusion_coeff: float,
    dt: float,
    random_val: wp.vec3,
) -> wp.vec3:
    """Compute Brownian motion displacement for a particle."""
    sigma = wp.sqrt(2.0 * diffusion_coeff * dt)
    return random_val * sigma
```

### 3. Data Structures

Warp provides efficient data structures optimized for parallel computation:
- **Arrays**: 1D, 2D, 3D typed arrays for particle properties
- **Vectors**: `wp.vec3` for positions, velocities
- **Matrices**: `wp.mat33` for rotation, coagulation kernels
- **Custom Structs**: Define `Particle`, `Aerosol` types

## Getting Started

### Installation

Install the GPU extra from the Particula development checkout to match
the supported Warp version.

```bash
python -m pip install -e ".[gpu]"
```

### Basic Usage

Save the [kernel definition and imports](#1-kernels) followed by this
block in `move_particles.py`. Run `python move_particles.py` from the
environment where you installed Warp. Warp reads the kernel source from
the file when it compiles the first launch.

```python
wp.init()
device = "cpu"
n_particles = 10_000
positions = wp.zeros(n_particles, dtype=wp.vec3, device=device)
velocities = wp.full(
    n_particles, value=wp.vec3(1e-3, 0.0, -2e-3), device=device
)  # m/s
dt = 0.001  # s
wp.launch(
    update_particle_positions,
    dim=n_particles,
    inputs=[positions, velocities, dt],
    device=device,
)
wp.synchronize_device(device)
result = positions.numpy().copy()
expected = np.broadcast_to([1e-6, 0.0, -2e-6], (n_particles, 3))
np.testing.assert_allclose(result, expected, rtol=1e-6, atol=0.0)
print(np.round(result[0] * 1e6, 3))  # micrometres
```

The first row should read `[ 1.  0. -2.]` in micrometres. Each displacement
equals velocity times elapsed time. To check a second step, repeat the
launch before reading the positions and double the expected displacement.
The kernel updates the same array in place. Save a
[copy of the first result](datastructures.md#array-properties) if you
want to compare both steps.

## Resources

- [NVIDIA Warp GitHub](https://github.com/NVIDIA/warp)
- [NVIDIA Warp Documentation](https://nvidia.github.io/warp/)
- [particula Documentation](https://particula.science/)

## Table of Contents

- [Kernels and Function Inlining](kernels.md) - Writing parallel particle computations
- [Data Structures](datastructures.md) - Particle and aerosol data types
- Examples
  - [Aerosol Dynamics](teaching/fluids.md) - Coagulation, condensation, diffusion
  - [Particle Interactions](teaching/geometry.md) - Collisions, wall losses
  - [GPU Benchmarks](../../../studies/benchmarks/historical-coagulation/gpu_benchmarks.py) - Condensation & coagulation scaling results
