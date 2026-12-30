# Original synthetic optics v1

Frozen 2026-12-29 before evaluation, for [case v1](case-v1.json) only.
All optical functions and control values below are original invented
test inputs under the repository license. They have no external tables,
calibration, retrieval, physical validity range or uncertainty model.
Use the case coordinates, UTC endpoints and pressure and temperature at
the ground (box minus ground equals zero for both). No atmospheric state
profile is inferred. There is no ozone, Rayleigh, cloud or box feedback
term. Only geometry has a site and date interpretation.

* On each of the three vacuum intervals use n equal subintervals,
  midpoint nodes and widths in metres. For x = (λ in nm − 350)/6,
  direct normal spectral density at 1 au is 10⁸ (1 + x²) W m⁻² m⁻¹.
  Divide once by the squared solar distance in au. No incoming sky.
  No definition or inference outside 350–356 nm.
* Use L equal layers from 120000 down to 2000 m ASL. Let z increase
  linearly from 0 at ground to 1 at top. Integrate gas absorption
  (0.18 + 0.06 x)(1.5 − z) and isotropic scattering
  (0.12 − 0.04 x)(0.5 + z) over dz in each layer for vertical depths.
  In the aerosol control only, add extinction 0.16 (1 − x/2) uniformly
  over the lowest quarter of the column (2–31.5 km ASL), scattering
  fraction 0.75 and isotropic phase. Use no delta scaling. Lambertian
  albedo 0.1. Use both hemispheres and the beam just above ground.
* Use the geometric solar center without refraction. Both incoming
  terms and the entire field vanish at and below the horizon. Insert
  both crossings and meridian transit into the regular clock, plus
  10 s steps to 300 s on both sides of each crossing. Compare independent
  1° cutoff and 5° terrain masks (remove illumination at and below
  threshold, sample 1 s inside). No twilight source is defined.
* Test pure gas attenuation over black ground, conservative scattering,
  reflection, diffuse illumination and equal horizontal irradiance
  (beam at cosine 0.5 versus isotropic sky in vacuum). Check the top
  interface and a one-hour clock shift as incorrect alternatives.
* Profile cosines 0.01, 0.5 and 0.97 at 1 au first. Vary one setting
  at a time over 300/150/75 s, 2/4/8 streams per hemisphere, L = 2/4/8
  and n = 1/2/4. Hold others at their finest listed values. Halve
  spacing or double resolution again for ambiguous trends. Apply the
  [frozen gates](README.md#acceptance-criteria-fixed-before-evaluation)
  against the finer result. Examine absolute low-light differences,
  separate band doses and peak times. Trace comparisons require the
  subsequent chemistry study. Keep the synthetic and physical gates
  separate.
