# Particle trajectories in EAMxx winds, with native vapor transport

The `split` process gives Particula ownership of aerosol motion and EAMxx ownership of non-water vapor transport. The CASS case exercises the full sequence from fluid velocity to particle position, local vapor uptake, cloud and radiation feedback, and the next atmosphere call. The companion E3SM commit is `9229e1a545c2727ee8b2020026083ed41eb4225f`. The [source patch](e3sm.patch) includes the baseline EAMxx integration.

The [vertical turbulence validation](vertical-dispersion.md) tests the optional SHOC-driven aerosol walk against analytic columns and a live native tracer.

## What crosses the interface

- **EAMxx → Particula.** Every 100 s, gather horizontal winds in m/s, pressure velocity `omega` in Pa/s, midpoint and interface pressures, moist and dry layer pressure thickness, temperature and the transported vapor mixing ratio. Assemble columns in physical order across the atmosphere communicator. Positive omega means movement toward higher pressure.
- **Particle motion.** Each weighted particle retains its unwrapped east and north position (m), absolute pressure (Pa), represented number and material per physical seed (kg). Its array row is its persistent identity for this fixed population. Interpolate velocity vertically in each neighboring pressure column, bilinearly in the horizontal plane, and linearly between forcing times. Advance all three coordinates with midpoint steps of at most 25 s. Horizontal positions wrap for lookup. The local interface pressures determine the host layer for exchange at each endpoint. The release stays within the vertical domain throughout these runs.
- **Phase transfer.** Vapor is well mixed within a host layer in this experiment. The reference uptake rate is 0.0002 s⁻¹ at the surface area of 10⁸ dry 100 nm-radius seeds per kg of moist air. Multiply that rate by the ratio of current to reference area per kg, hold area fixed during the interval, and integrate exponential vapor depletion. Share the resulting kg among the particles in that layer in proportion to represented surface area. This is a controlled uptake model for testing the exchange. The alternative occupied-cell control consumes the same fraction in any cell containing particles.
- **Particula → EAMxx.** Return the depleted vapor ratio before the next host transport. Publish particle number and material as diagnostic fields. Only vapor is registered as an additional native transport tracer. Sum CCN over activated particles per kg dry air. Sum per-particle extinction, scattering, the scattering-weighted asymmetry moment and longwave absorption over the host footprint before forming band properties. P3 and RRTMGP consume those fields.

The plane is 50 × 50 km with 5 km columns and 72 pressure layers. The initial aerosol occupies a patch spanning the east periodic boundary around 850 hPa. The release assigns eight weighted particles to each occupied layer cell (2 × 2 horizontal locations and two pressures). The denser case uses 32. The total represented number, initial cell material and vapor are held fixed. The first callback releases particles. Subsequent callbacks each move and react them through one elapsed interval.

## Validation

![Particle tracks on the periodic plane and sensitivity of vapor uptake to particle sampling](split-validation.png)

The active run covers 3,000 s after release. Passive and uptake-only controls disable aerosol forcing to keep the flow fixed. Two native tracer runs start from the same host-cell release and enable HOMME transport with and without SHOC tracer mixing. The split runs use resolved winds and pressure velocity for the particles. SHOC and the fixture's large-scale forcing act on the native vapor. The particle model in these runs omits subgrid dispersion, gravitational settling, and deposition. The comparison to native aerosol tracers measures the combined effects of those transport choices, discretization and particle sampling.

| Check | Measured result |
| --- | --- |
| Motion in the passive run | The number-weighted plume travelled 11.20 km east and 6.60 km north. 66.66% of represented particles crossed the east periodic boundary and 2.67% ended in another pressure layer. The largest individual pressure displacement was 479 Pa. |
| Trajectory integration | Halving the particle step from 25 to 12.5 s on identical saved wind frames changed final positions by at most 2.21 cm horizontally and 0.039 Pa vertically. The analytic tests also recover a one-cell translation without broadening and a known trajectory in vertical shear. |
| Sampling and uptake | Increasing from 1,408 to 5,632 weighted particles changed surface-area uptake from 83.528 to 83.619 kg (0.11%). The occupied-cell control changed from 223.645 to 250.466 kg (12.0%). Final cell-by-cell particle number differed by 12.13% relative L1 between the two sample densities. |
| Phase and host budgets | In the active run, aerosol material rose from 132.484 to 216.012 kg. Vapor supplied the 83.528 kg gain, with fixed represented number. The largest sum of absolute local phase discrepancies was 1.18 × 10⁻¹⁴ of that step’s gain. Domain closure includes the measured 0.000997 kg net native vapor change between callbacks. Published number, material and vapor were checked against independently aggregated particle and gas records at every timestamp to the precision of the host history. |
| Next atmosphere step | Uptake first removed 2.636923 kg. The next incoming EAMxx vapor inventory was 2.636920 kg below the no-uptake control, including 0.173424 kg of positive deficit in cells with zero prior uptake. Active CCN and optics changed the next callback’s temperature by up to 0.0000716 K. The maximum change in downward shortwave flux over the run was 3.07 W/m². |

**Independent tracer comparison.** Both native controls received the same initial cell totals and produced identical recorded horizontal winds to the passive particle run. At the baseline sampling density, the particle plume’s circular x centroid was 96 m behind the native dynamics-only tracer and its circular x width was 886 m narrower after 50 min. Cell-number L1 was 29.6% of native domain number, falling to 24.5% at the higher density. With SHOC mixing on the native tracer, these differences were 42.5% and 38.0%. The baseline vertical-profile L1 rose from 1.63% to 18.12%. Agreement in plume movement is stronger than agreement in local concentration. These are model-to-model differences. The exact translation test isolates numerical spreading under uniform wind. A compact release also exposed tiny signed undershoots in the dynamics-only native field (minimum −3.49 × 10⁻⁹ particles/kg against a peak over 8 × 10⁷ particles/kg). The comparison retains them. L1 sums absolute differences over cell inventories and divides by the reference domain inventory.

**Restart.** Restoring the active case after 14 calls on the same two ranks reproduced all 17 subsequent particle positions, masses, cell IDs and host vapor inventories exactly. With one rank after restart, the restored state still matched, but incoming horizontal wind components later differed by up to 0.139 m/s. The largest trajectory component difference was 122 m and up to 19 particle rows occupied different host cells. Replay from the checkpoint reproduced the particle updates exactly on the winds actually received in both layouts. Coupled reproducibility across MPI layouts remains open. Use the same layout for repeatability comparisons.

These CPU runs used grid-mean cloud optics, 100 s host exchange, and native CASS forcing. The host logged its built-in moisture and tracer lower-bound repairs. The split phase budgets use the vapor actually received after host transport and forcing. None of the experiments provides independent measurements of the true atmospheric plume.

The 1,408 and 5,632 particle runs test sampling of one release. A larger domain needs its own sampling study. In particular, domain-integrated uptake and individual cell concentrations have different convergence rates. The prototype replicates particle state across MPI ranks for this small case. Distributed particle migration and validation against an independent turbulent-trajectory reference are future work.

## Reproduce

From the worktree, with the [development image and pinned input data](README.md) in place, build the updated companion source and choose a fresh results directory.

```bash
scripts/eamxx/container.sh cpu cmake --build \
  /work/build-cpu/tests/multi-process/dynamics_physics/homme_shoc_cld_spa_p3_rrtmgp_pg2_dp --parallel 6
scripts/eamxx/container.sh cpu bash /src/particula/scripts/eamxx/qualify-split.sh /work/results/split-new
python scripts/eamxx/plot_split.py scripts/eamxx/split-results.json split-validation.png
```

The [qualification results](split-results.json) include particle trajectories for the figure, integration-step and particle-density comparisons, local phase and domain budgets, native-tracer comparisons, next-step atmospheric effects, and separate same-layout and repartitioned restart metrics. The restart comparison uses thresholds of 10⁻⁶ m per horizontal component, 10⁻⁶ Pa, and 10⁻¹⁰ relative for per-particle material and cell vapor, with identical particle host-cell IDs. Replay on the recorded velocity frames independently checks the particle update. The runner retains raw states and native NetCDF histories in its output directory.
