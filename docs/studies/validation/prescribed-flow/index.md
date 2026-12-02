# Prescribed flow and CFD replay

Use the cavity replay to compare Particula with a passive tracer transported by
OpenFOAM on the same geometry and at matched times. The periodic
stratocumulus case adds a complementary check using an analytical
dry-air mass streamfunction.

| Case and forcing | Reference and result | Tested path and limits |
| --- | --- | --- |
| [Marine stratocumulus](../../examples/gas-transport/stratocumulus_eddy.py), steady wind and dry-air face transfers | Ascent from 500 to 750 m at initial east coordinate 250 m took 280.5223 s by parcel integration and streamline quadrature. Maximum tracer mass residual was below 3 × 10⁻¹⁶ over 600 s on 32 × 32 and 64 × 64 meshes. | Host parcel tracing and CUDA grid transport on RTX 5060. After 600 s the freely advected patch had RMS width 79.4 m. The 64 × 64 field had width 107.5 m. This passive transport comparison excludes turbulent mixing and cloud microphysics. |
| [Transient warm ascent and cirrus cycling](../../examples/thermodynamics/parcel-experiments/transient_parcel.py) | Equal 763 m ascents activated 70% of particles under pulsed lift and 100% under steady lift. A dry 600 s sinusoidal cycle matched its exact displacement to 10⁻⁹ m. | Closed, single-water-species warm parcel with CPU Radau. The dry cirrus control tests motion and pressure work. |
| [Linear mountain wave](../../examples/thermodynamics/parcel-experiments/mountain_wave.py) | A parcel initially at 1 km and 97% RH spent 625 s above water saturation across a 12 km ridge wavelength. The 3 km ridge and flat control gave zero exposure. | Boussinesq wind, dry adiabatic crossing with conserved vapor. Exposure excludes phase change and precipitation. |
| [Particle settling and dispersion](../../examples/gas-transport/cloud_particle_settling.py) | The two radii have terminal slips of 0.0121 and 0.2493 m/s. Only the larger spheres reach the floor within 600 s under resolved circulation alone. | A separate uniform-wind variance control checks the random walk against 2Kt. Dry-mass scalar and Cartesian particle well-mixed tests use different equilibrium measures. |
| [KiD-A warm cloud sections](../../examples/thermodynamics/prescribed-clouds/kid_cloud_sections.py) | The Hawaiian core reaches 1, 8, then 2 kg/m²/s. Source corner discrepancies stay below 10⁻¹² kg/m/s in the Hawaiian and marine cases. | Initialized source profiles, one-second column schedule, and NumPy, Warp CPU and CUDA spatial wind. |
| [GATE squall line](../../examples/thermodynamics/prescribed-clouds/kid_squall_line.py) | Convective and stratiform vertical winds are 9.06, −1.27 and +1.46 m/s at the selected source sections. Combined imported and released material closes to 6 × 10⁻¹⁸ kg. | Storm-relative open faces, prescribed inlet mixing ratios and three resolved release fates. |
| [Frontal warm conveyor belt](../../examples/thermodynamics/prescribed-clouds/frontal_trajectory.py) | All 69 hourly source records round-trip through the parcel trace. Reconstructed specific humidity agrees to floating-point precision after accounting for five condensate species. | Offline replay of one ICON archive trajectory with zero aerosol count. Hail is prognostic in ICON and missing from the archive, so the dry-air conversion assumes zero hail. |

## Two-way EAMxx aerosol coupling

In a local CASS-forced, doubly periodic EAMxx experiment, Particula evolved a soluble aerosol class and a non-water vapor on a 20 × 20 × 72 grid. EAMxx supplied winds and pressure changes on its 10 × 10 × 72 physics grid every 100 s. Particula returned cloud condensation nuclei to P3 and band optical properties to RRTMGP. Initial thermodynamics matched the empty-aerosol control. At the next Particula call, the maximum temperature difference was 0.000104 K. After seven steps the maximum saved temperature difference was 0.0173 K, and direct downward shortwave flux differed by up to 56.2 W/m². These are local sensitivity measurements for the specified material, dry optics and fixed daylight.

The refined-grid pulse crossed the 50 km periodic seam. After 31 steps its centre was at 3.245 km, compared with 3.943 km for the native host tracers. Its coarsened east–west width was 9.85 km versus 8.98 km. Including diagnosed boundary air exchange, both total number and combined vapor-plus-particle mass closed to better than 10⁻¹⁵ relative. The excess-number field differed by 21% in air-mass-weighted L1 norm. This supports retaining native host tracers as the transport reference while developing the independent grid.

On the RTX 5060, fixed-input CUDA field tests preserved padding and matched the CPU calculation. With stochastic cloud subcolumn sampling enabled, the host-staged and direct GPU runs differed locally by up to 119 W/m² in final direct shortwave flux. With grid-mean clouds, the same comparison gave 0.000061 W/m². Each repeated GPU run reproduced its own result. EAMxx seeds its shortwave cloud-mask sampler from the fractional part of near-surface pressure, making this diagnostic sensitive to small state differences. The small local experiment leaves ensemble radiative response and global-grid transport open. [Pinned radiation sampling implementation](https://github.com/E3SM-Project/E3SM/blob/d5d5a0d7438a95c67a43e58121d4def7d328b1e4/components/eamxx/src/physics/rrtmgp/eamxx_rrtmgp_interface.hpp#L1430)

<!-- STUDY_LIST_START -->
- [Can Particula reproduce the cavity’s tracer circulation?](cavity_replay.py)
<!-- STUDY_LIST_END -->
