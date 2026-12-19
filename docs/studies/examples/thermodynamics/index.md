# Thermodynamics

<a id="thermodynamics-examples"></a>

What controls the equilibrium pressure above a particle, and how does that
pressure affect its composition? Start with activity for mixing, add curvature
for a small particle's surface, then follow partitioning to predict condensed
mass. These are complementary pieces of a model, with different assumptions.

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
