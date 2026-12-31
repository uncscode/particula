# What does a ground observer receive from the whole sky?

Even a uniform diffuse intensity of 1 sr⁻¹ gives two different numbers.
The scalar integral counts every incoming direction equally and gives 2π.
Horizontal irradiance weights grazing rays less and gives π. A single
zenith radiance cannot establish either integral for a general sky.

[The calculation](sky.py) checks this distinction for a prescribed 450 nm
problem. Run the manufactured controls from the repository root with
`python -m pytest -Werror scripts/tests/sunlight_sky_test.py`.
They test integration and changes of polarization basis. They provide
no atmospheric solution, reference radiances, physical photolysis rates
or validation of a sunlight history.

## Direction and normalization

Call `sky_grid(n_mu, n_phi)` to obtain arrays of shape (n_mu, n_phi).
In a right-handed frame with z up, take x toward the solar azimuth.
The observer looks along (√(1−μ²) cos φ, √(1−μ²) sin φ, μ). Photons arrive
along the opposite direction with vertical cosine −μ. Use an arbitrary
fixed x at solar zenith. The first axis samples ascending Gauss–Legendre
cosines on (0, 1). The second samples φ = 2πj/n_phi starting at zero,
without duplicating 2π. The solid angles are the mapped cosine weights
times 2π/n_phi, since dΩ = dμ dφ over the hemisphere.

Supply diffuse intensity divided by incident normal irradiance in sr⁻¹
to `integrate_sky(I, zenith_deg=z, albedo=A)`. The function infers orders
from shape. Verify grid and axis order before calling. Use a complete field
computed with the same ground feedback, excluding the unpolarized point
beam. Do not extend a principal plane by symmetry or fill missing angles.
Check angular refinement separately for each field.

## Beam and ground

Take a uniform shell of height H = 120 km over radius R = 6371 km with
vertical optical depth 0.1 and straight rays. At solar zenith angle z ≤ 90°,
the line to the shell top has length s satisfying
s² + 2R cos(z) s = H(2R + H). Normal beam transmission is B = exp(−0.1s/H).
At tangency B remains finite while its horizontal contribution vanishes.
For z > 90° the planet blocks the beam, so B = 0. Diffuse twilight can
persist. The separate source-off control requires zero sky and `lit=False`.

With μ₀ = max(cos z, 0), the dimensionless budget contains

- direct normal B and direct horizontal μ₀B,
- diffuse scalar D = Σ I ΔΩ and diffuse horizontal E = Σ μ I ΔΩ,
- upward scalar 2A(E + μ₀B) from uniform Lambertian radiance A(E + μ₀B)/π,
- full scalar B + D + 2A(E + μ₀B).

The upward term counts radiation leaving the surface. The helper does
not solve for subsequent scattering back into the sky.

## Polarized samples

Use `rotate_stokes(field, angle_rad)` with trailing components (I, Q, U, V)
in the same units. A zero angle checks each ray for finite values and
√(Q² + U² + V²) ≤ I with a relative allowance of 16 float64 epsilons.
No clipping or statistical noise correction is applied.

Choose transverse axes e₁, e₂ with e₁ × e₂ along propagation. Positive Q
favors e₁ and positive U favors the +45° diagonal. Rotating the axes by
χ from e₁ toward e₂ gives Q′ = Q cos(2χ) + U sin(2χ) and
U′ = U cos(2χ) − Q sin(2χ). I and signed circular V are unchanged.
Check handedness and the V convention independently when comparing sources.

For scalar integration pass only the validated I component. For a signed
Q or U sum, first specify how each ray's axes map to a common detector
frame and supply those rotations per ray. Local meridian axes vary across
the sky. The helper assumes no such mapping and computes no net polarization.
A rotated field checks basis conventions alone. The effect of polarized
transport on I requires independently calculated intensity fields.
