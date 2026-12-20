# Thermodynamics

<a id="thermodynamics-examples"></a>

## Start with the quantities you know

- **Component masses in one liquid.** Use the
  [activity examples](activity/index.md) to relate composition to
  equilibrium pressure over a flat surface. For a small droplet, use
  [surface properties](particle-properties/particle_surface_tutorial.py)
  to check how radius changes that pressure.
- **Total organic mass in gas and particles.** Use
  [liquid–vapor partitioning](equilibria/equilibria_example.py) to
  estimate the condensed fraction of each species at a specified water
  activity. Count water separately when comparing with a dry mass measurement.
- **Alcohol and salt retained during drying.** Use the
  [humidity sweep](equilibria/aiomfac_humidity_sweep.py) to see when a
  second liquid appears. To ask how long drying takes, switch to the
  [finite water reservoir](equilibria/aiomfac_evaporating_droplet.py)
  and specify how much water starts in the gas and droplets.

## Compare parcel histories

For a rising cloud parcel, choose what to hold fixed.

| Comparison | What to read from the result | Device to rerun |
| --- | --- | --- |
| [Same ascent distance and duration](parcel-experiments/transient_parcel.py) | Compare the fraction of particles that activate under pulsed and steady lift. | CPU |
| [Same duration, different speeds](moist_parcel.py) | Compare liquid water per kg of dry air after 100 s. The faster parcel finishes higher. | CUDA |
| [Same ascent, different solvers](adaptive_moist_parcel.py) | Check wet radii throughout the climb before comparing runtimes at the required accuracy. | CUDA |

If you have a record of temperature, pressure, parcel volume and water
vapor mixing ratio, use [parcel replay](parcel-experiments/parcel_replay.py)
on CUDA to test how the time between records affects predicted growth.

<!-- STUDY_LIST_START -->
- [How does a faster updraft change cloud water at a fixed time?](moist_parcel.py)
- [Mixture and surface properties](particle-properties/index.md)
- [Parcel replay and exchange](parcel-experiments/index.md)
- [Phase equilibria](equilibria/index.md)
- [Prescribed cloud circulations](prescribed-clouds/index.md)
- [Water activity](activity/index.md)
- [Which parcel solver reaches the same accuracy targets faster?](adaptive_moist_parcel.py)
<!-- STUDY_LIST_END -->
