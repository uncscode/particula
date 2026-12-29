---
description: Calculate sphere cross sections, angular scattering and Mueller matrices from radius, wavelength and refractive index.
---

# Mie scattering, absorption and polarization

Start with the optical response of one sphere. For a spectrum, calculate how much light the sphere removes from the incident beam at each wavelength. For an angular measurement, calculate how it redistributes that light with angle and polarization. Import numerical CPU functions from `particula.optics` and Warp device workspaces from `particula.optics.gpu`. Neither path requires PyMieScatt.

## Physical scope and units

For a worked example of how a lossless sphere dims a beam, see
[optical constants, efficiencies and cross sections](../../theory/optics/cross-sections.md).
To decide when a simpler formula works or when a sphere can stand in for
another shape, see [sphere scattering and its limits](../../theory/optics/sphere-limits.md).

The model is Lorenz–Mie scattering by homogeneous, nonmagnetic spheres in a
nonabsorbing medium. Population properties assume independent, incoherent
scattering. This sphere model describes individual scattering events. The [CPU shortwave solver](solar-flux.md) uses layer extinction, scattering, and phase moments
to propagate light through multiple events. Users can also supply bulk
optical properties from external measurements or particle models.

Which refractive index you pass depends on what you want to calculate:

| Requested result | Inputs |
| --- | --- |
| Efficiencies for extinction, scattering and absorption | Pass the physical radius and vacuum wavelength in metres, the **absolute** particle index, and the medium index to `get_mie_efficiencies`. The function accounts for the medium internally. |
| Coefficients for angular scattering or polarization | Pass the **relative** index (particle index divided by medium index) and the size parameter `x = 2*pi*radius*medium_index/wavelength` to `get_mie_coefficients`. Use the vacuum wavelength here too. |

For example, take a 100 nm radius, a 550 nm vacuum wavelength, an absolute
particle index of 1.50 + 0.02j and a medium index of 1.33. The efficiency
call takes those four physical inputs. For the coefficient call, the same
sphere has relative index about 1.128 + 0.015j and size parameter 1.519.
Calculate those two quantities at full precision when passing them to the solver.

Use the convention `n + 1j*k` with `n > 0` and `k >= 0` for the particle
and a positive real index for the medium. Angles are in radians.
Efficiencies, optical depth and direct transmission are dimensionless.
Cross sections are in m², differential cross sections in m²/sr and bulk
coefficients in m⁻¹.

The supported size-parameter domain is `0 <= x <= 10000`. Finite input
validation and bounded numerical convergence are separate: a numerically
unresolved calculation raises an error or sets a device failure status.
The [validation record](../../studies/validation/material-properties/sphere-optics/index.md)
identifies tested cases, reference discrepancies and acceptance criteria.

## Particle spectra and retained absorption

To find the absorption area of a single sphere across the visible and near-infrared, hold its radius and optical index fixed and vary the vacuum wavelength.

```python
import numpy as np
from particula.optics import get_mie_efficiencies, get_cross_sections

wavelength = np.linspace(400e-9, 1000e-9, 121)
radius = 200e-9
# Illustrative constant index, not measured material spectral data.
q = get_mie_efficiencies(radius, wavelength, 1.5 + 0.02j)
cross = get_cross_sections(q, radius)
particle_absorption_m2 = cross.absorption
```

At 550 nm (element 30), the sphere absorbs light over an effective area
of 2.329 × 10⁻¹⁴ m². To check `particle_absorption_m2[30]`, multiply
the dimensionless absorption efficiency of 0.1853 by the projected area
$\pi r^2$ of 1.257 × 10⁻¹³ m². Using the full surface area would make
the absorbed power four times too large.

Scattering accounts for most of the light removed from the beam here.
Its cross section is 2.525 × 10⁻¹³ m². Adding absorption gives the
extinction cross section of 2.758 × 10⁻¹³ m². Use this sum for
[direct beam attenuation](population-extinction.md) and only the
absorption term for [particle heating](optical-heating.md).

The efficiency result also contains asymmetry `g`, radar backscatter,
radiation pressure and a scattering-validity mask. Multiplying
`q.backscatter` by the projected area $\pi r^2$ gives the radar cross
section `cross.backscatter` in m². This is $4\pi$ times the differential
scattering cross section at 180° for unpolarized light. To get the value
per steradian straight back toward the source, divide `cross.backscatter`
by $4\pi$ or use the differential cross sections below.

Inputs follow NumPy broadcasting. For a spectrum for each particle, use
`radius[:, None]` and `wavelength[None, :]`. Coefficients append an order axis;
angular amplitudes append an angle axis; Mueller matrices append `(4, 4)`.
Zero radius and index matching give zero scattering. Undefined normalized
quantities return zero with an explicit validity mask.

## Angular scattering and polarization

`get_mie_coefficients(relative_index, x)` returns reusable coefficients.
`get_scattering_amplitudes(coefficients, angles)` returns perpendicular `S1`
and parallel `S2`. The scalar-angle case retains a length-one angle axis.

`get_differential_cross_sections(S1, S2, wavelength, medium_index)` returns
perpendicular, parallel and unpolarized differential cross sections.
`get_mueller_matrix(S1, S2)` gives the raw sphere matrix;
`get_differential_mueller_matrix` converts it to m²/sr, and `get_phase_matrix`
divides by total scattering so element 11 integrates to one over solid angle.
Always use the wavelength, medium and scattering cross section of the same
particle calculation.

### How much scattered light enters a collection cone?

A detector with finite angular acceptance collects a range of scattering
directions. For an unpolarized beam incident on a sphere and uniform
acceptance around the beam axis, integrate the differential cross section
over the cone. An angular ring has solid angle
$2\pi\sin(\theta)\,d\theta$, with $\theta=0$ along the forward beam.

The [worked angular comparison](../../studies/validation/material-properties/sphere-optics/sphere_optics.py)
uses a sphere of radius 500 nm (diameter 1000 nm) and refractive index
`1.33 + 1e-8j` in a medium of index 1 at 550 nm.
A cone spanning 0–30° collects a scattering cross section of about
2.47 × 10⁻¹² m². Integration over 0–180° gives 3.08 × 10⁻¹² m², so about
80% of the scattered power enters the forward cone. To reproduce the
fraction, sample the unpolarized differential cross section on a grid that
includes the cone edge, weight it by the ring solid angle and divide by
the full-sphere integral. Integrate over the instrument's actual azimuthal
coverage and sensitivity when its acceptance varies across the cone.

[Section 8.4](../../theory/optics/phase-functions.md) uses a different
refractive index for the same 1000 nm diameter to match the total power
scattered by a smaller sphere. Widen the cone in that example to see
how the power collected from each sphere changes.

The scattering-plane Stokes convention is:

- `I = |E_parallel|² + |E_perpendicular|²`.
- `Q = |E_parallel|² - |E_perpendicular|²`.
- `U = 2 Re(E_parallel E_perpendicular*)`.
- `V = -2 Im(E_parallel E_perpendicular*)`.

`rotate_stokes(S, angle)` rotates the reference axes, with
`Q' = Q*cos(2*angle) + U*sin(2*angle)` and
`U' = -Q*sin(2*angle) + U*cos(2*angle)`.
`apply_mueller_matrix(M, S, rotation_in, rotation_out)` computes
`R(rotation_out) M R(rotation_in) S`. Supply rotations explicitly when
incident/output reference frames differ from the scattering plane. These
linear helpers accept signed Stokes combinations; they do not certify that an
arbitrary supplied vector represents physically realizable light.

## Device calculations

Run the [CUDA optics example](../../studies/validation/material-properties/cuda-optics/cuda_optics.py) for explicit
transfers, timed particle batches and a streamed cloud spectrum. It requires
native CUDA and verifies results against CPU calculations.

Upload inputs explicitly to the chosen Warp device. `prepare_mie` accepts
contiguous 1D `wp.vec2d` relative indices (real, imaginary) and `wp.float64`
size parameters. Optional shared angles are a 1D float64 array. It retains
output buffers and precompiled commands; preparation does not advance the
calculation. Call `enqueue()` to calculate and `check()` to synchronize and
reject failed results. Reading `.numpy()` is an explicit host download.

`prepare_population_mie` accepts `(groups, particles)` device arrays of relative
index, size parameter, radius and number-density weights. Groups may represent
box/wavelength pairs. It streams particle chunks and retains only bulk optical
coefficients and optional bulk differential Mueller matrices. Scratch depends
on particle-tile size, coefficient capacity and requested angle count, rather
than total population size. Per-particle Mie workspaces retain requested
particle outputs; use them when individual absorption is needed.

The direct kernels in `particula.optics.gpu.mie`, `angular`, `cross_sections`,
`population` and `column` expose caller-owned arrays. In particular,
`cross_sections_kernel` converts particle efficiencies and radii to retained
extinction/scattering/absorption/backscatter/radiation-pressure areas.
Follow each kernel's shapes, dtypes, status codes and launch dimensions.
Direct launches do not perform Python metadata admission. Failed outputs must
not be consumed, and a failed kernel can leave partial output values.

Input/output storage and stream ordering remain the caller's responsibility.
Update inputs in place on the prepared stream, then enqueue again. Rebuild
workspaces for changed shapes, devices or capacities. Do not concurrently
launch the same workspace on different streams: its scratch is shared.
There is no hidden transfer, synchronization in enqueue, or CPU fallback.

## Scientific basis

The coefficient, angular and polarization conventions follow Bohren and
Huffman, *Absorption and Scattering of Light by Small Particles* (1983),
[chapter 4](https://doi.org/10.1002/9783527618156). Reference validation combines
stored PyMieScatt observations with independent Bessel/polynomial calculations,
energy identities and CPU/CUDA comparisons. Known reference discrepancies are
preserved and documented rather than reproduced as physical behavior.

Use these cross sections with [particle number densities](population-extinction.md) to predict extinction for a sample. The [sphere optics example](../../studies/validation/material-properties/sphere-optics/sphere_optics.py) works through spectra, polarization and cloud optics.
