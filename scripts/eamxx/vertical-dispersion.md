# Vertical turbulent spreading of aerosol particles in EAMxx

Enabling SHOC-driven vertical motion brought the four-seed particle ensemble within **1.83%** of the native tracer’s vertical number profile after 50 minutes in the CASS case. The same particle release driven only by resolved winds differed by **18.14%**. Full three-dimensional cell inventories differed by **25.74%** with turbulence, so the layer-profile result sets a stronger constraint on vertical exchange than on individual cloud-cell exposures.

![Final number profile and profile difference over 50 minutes in the CASS run](dispersion-validation.png)

## Exchange and boundary conditions

EAMxx transports vapor as a native scalar. Particula owns the aerosol positions, represented number and per-particle material. A nonnegative `--vertical-mixing-seed` requests SHOC’s scalar eddy diffusivity `eddy_diff_heat` (m²/s) and the geometric thickness used in SHOC preprocessing, `shoc_mix_dz` (m). The option defaults to resolved-only particle motion. The CPU qualification uses E3SM companion revision `133ed82653f5505db0f6ccccddecbb2e52f25278`. SHOC interpolates the scalar diffusivity and density to layer faces for its native implicit tracer solve. [E3SM tracer solve](https://github.com/E3SM-Project/E3SM/blob/d5d5a0d7438a95c67a43e58121d4def7d328b1e4/components/eamxx/src/physics/shoc/impl/shoc_update_prognostics_implicit_impl.hpp)

At each 100 s exchange, integrate resolved east, north and pressure velocities, then apply vertical diffusion using the just-completed SHOC frame in the particle’s destination column. Reassign each particle to its new pressure layer before computing local uptake, CCN and optical properties. A vertical move changes the winds a particle samples during the next interval. Only the resolved flow moves particles horizontally.

For layer pressure thickness Δp and geometric thickness Δz, use pressure diffusivity **D = K (Δp/Δz)²** (Pa²/s). Air mass per unit area in a hydrostatic layer is Δp/g. Consequently a well-mixed population has constant represented number per Pa. The Itô increment in pressure is

```text
Δp_particle = (∂D/∂p) h + sqrt(2 D h) ξ,     ξ ~ N(0, 1).
```

The drift gives the ensemble flux −D ∂q/∂p for concentration q per kg of air. Omitting it lets particles accumulate where diffusivity is small. Interpolate D linearly in pressure between midpoints, holding it constant in the outer half layers. Reflect at the local surface and model top. The substep is at most 5 s and is reduced further to bound RMS motion to half the adjacent midpoint spacing. Each fixed release row selects its own Philox draw using the seed, absolute exchange time and substep. The same two-rank restart can therefore resume partway through the simulation without storing a noise history. [Well-mixed random walks in variable diffusivity, Visser (1997)](https://orbit.dtu.dk/en/publications/using-random-walk-models-to-simulate-the-vertical-distribution-of/)

## Independent checks

| Experiment | Measured result |
| --- | --- |
| Still-air puff, K = 4 m²/s, 32,768 particles | After 100 s, variance was 801.47 m² versus 800 m² from 2Kt. Mean vertical displacement was 0.039 m. |
| Initially uniform number/kg, changing air density and K, reflecting boundaries | After 600 s, 82.3% of 32,768 particles occupied a different layer. Across 12 layers the largest departure from the expected number was 1.31 binomial standard errors. |
| Localized release in stratified air with increasing K | After 200 s the largest cumulative population difference from an independent conservative pressure diffusion solver was 0.306 percentage points. Refining that solver from 240 to 480 cells changed the reference by 0.00354 percentage points. |
| Passive CASS, 5,632 weighted particles per seed | Four individual final vertical profile differences were 3.03%, 2.96%, 3.96%, and 2.94%. The four-seed mean gave 1.83%. Full cell relative L1 fell from 37.98% to 25.74% for the ensemble. |

The largest visible change is on the high-pressure side of the release. With turbulent spreading, particles populate the lower layers around 940–970 hPa, where the native tracer also spreads. Horizontal mismatch and finite particle sampling still contribute to the full-cell difference.

**Two-way feedback and restart.** The active case used 1,408 particles, local surface-area uptake and seed 11. Vapor supplied 84.036 kg of particle growth. The gas-plus-particle budget closed to 5.46 × 10⁻¹² kg after accounting for the measured native vapor transport. The first uptake removed 2.636895 kg, and the next incoming EAMxx frame carried a 2.636893 kg vapor deficit. Compared with the same seed and uptake with CCN and optical feedback disabled, the next callback’s temperature differed by up to 0.0000716 K. The peak downward shortwave flux difference over the run was 3.39 W/m². Restarting the active case after 14 calls on the same two ranks reproduced every saved particle and atmosphere exchange field over the remaining 17 intervals.

L1 sums absolute extensive number differences and divides by native domain number. For vertical profiles the number is summed over all columns first. The ensemble statistic averages inventories before computing L1. The shaded band spans the four realizations. The native tracer is a model comparison. It includes the host’s transport discretization and forcing. These experiments cover a single 50 km square periodic release, with no deposition, settling or horizontal subgrid mixing. Independent vertical displacements model single-particle dispersion and do not represent correlated eddy motion between nearby particles.

The [particle-density sweep](density-convergence.md) measures convergence of individual cell concentrations and liquid-cloud exposure on the same flow.

## Reproduce

Build the updated CPU executable with the [existing local setup](README.md) and run the qualification in a fresh directory. It runs the four seeds, matched controls, uptake with feedback enabled and disabled, and the active restart. The runner saves all exchange records under the supplied directory. Compact figure values and budgets are in [dispersion-results.json](dispersion-results.json).

```bash
scripts/eamxx/container.sh cpu cmake --build \
  /work/build-cpu/tests/multi-process/dynamics_physics/homme_shoc_cld_spa_p3_rrtmgp_pg2_dp --parallel 6
scripts/eamxx/container.sh cpu bash /src/particula/scripts/eamxx/qualify-dispersion.sh /work/results/my-dispersion
python scripts/eamxx/plot_dispersion.py scripts/eamxx/dispersion-results.json /tmp/dispersion.png
```
