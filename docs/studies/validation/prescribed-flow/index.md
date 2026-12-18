# Prescribed flow and CFD replay

Choose a check by what looks wrong in the transport calculation.

- If a puff travels the right distance but spreads too far, start with
  the [uniform wind control](../../examples/gas-transport/turbulent_puff.py).
  At zero diffusivity the particles stay together while the 1 m grid
  adds 1.68 m² of variance in 4 s. In the eddy below, even the air
  markers spread as they follow different streamlines.
- If a track misses a change in wind direction, use the
  [turning soundings](../../examples/gas-transport/turning_sounding.py).
  Compare the parcel and grid centroid at the turn, 10 m east and 10 m
  north of release, before checking the endpoint 20 m north.
- If two solvers conserve mass but put it in different cells, compare
  the [OpenFOAM cavity fields](cavity_replay.py) at matching times.
  The largest integrated absolute difference was 3.91% of the initial
  tracer mass. Positive and negative differences cancel in a total
  mass check. The field comparison counts both.

## Reference results and their limits

| Case and forcing | Reference and result | Tested path and limits |
| --- | --- | --- |
| [Marine stratocumulus](../../examples/gas-transport/stratocumulus_eddy.py), steady wind and dry-air face transfers | Ascent from 500 to 750 m at initial east coordinate 250 m took 280.5223 s by parcel integration and streamline quadrature. Maximum tracer mass residual was below 3 × 10⁻¹⁶ over 600 s on 32 × 32 and 64 × 64 meshes. | Host parcel tracing and CUDA grid transport on RTX 5060. After 600 s the freely advected patch had RMS width 79.4 m. The 64 × 64 field had width 107.5 m. This passive transport comparison excludes turbulent mixing and cloud microphysics. |
| [Transient warm ascent and cirrus cycling](../../examples/thermodynamics/parcel-experiments/transient_parcel.py) | Equal 763 m ascents activated 70% of particles under pulsed lift and 100% under steady lift. A dry 600 s sinusoidal cycle matched its exact displacement to 10⁻⁹ m. | Closed, single-water-species warm parcel with CPU Radau. The dry cirrus control tests motion and pressure work. |
| [Linear mountain wave](../../examples/thermodynamics/parcel-experiments/mountain_wave.py) | A parcel initially at 1 km and 97% RH spent 625 s above water saturation across a 12 km ridge wavelength. The 3 km ridge and flat control gave zero exposure. | Boussinesq wind, dry adiabatic crossing with conserved vapor. Exposure excludes phase change and precipitation. |
| [Particle settling and dispersion](../../examples/gas-transport/cloud_particle_settling.py) | The two radii have terminal slips of 0.0121 and 0.2493 m/s. Only the larger spheres reach the floor within 600 s under resolved circulation alone. | A separate uniform-wind variance control checks the random walk against 2Kt. Dry-mass scalar and Cartesian particle well-mixed tests use different equilibrium measures. |
| [KiD-A warm cloud sections](../../examples/thermodynamics/prescribed-clouds/kid_cloud_sections.py) | The Hawaiian core reaches 1, 8, then 2 kg/m²/s. Source corner discrepancies stay below 10⁻¹² kg/m/s in the Hawaiian and marine cases. | Initialized source profiles, one-second column schedule, and NumPy, Warp CPU and CUDA spatial wind. |
| [GATE squall line](../../examples/thermodynamics/prescribed-clouds/kid_squall_line.py) | Convective and stratiform vertical winds are 9.06, −1.27 and +1.46 m/s at the selected source sections. Combined imported and released material closes to 6 × 10⁻¹⁸ kg. | Storm-relative open faces, prescribed inlet mixing ratios and three resolved release fates. |
| [Frontal warm conveyor belt](../../examples/thermodynamics/prescribed-clouds/frontal_trajectory.py) | All 69 hourly source records round-trip through the parcel trace. Reconstructed specific humidity agrees to floating-point precision after accounting for five condensate species. | Offline replay of one ICON archive trajectory with zero aerosol count. Hail is prognostic in ICON and missing from the archive, so the dry-air conversion assumes zero hail. |

<!-- STUDY_LIST_START -->
- [Can Particula reproduce the cavity’s tracer circulation?](cavity_replay.py)
<!-- STUDY_LIST_END -->
