# Parcel replay and exchange

How many particles become droplets? In the [transient ascent](transient_parcel.py),
two parcels climb the same 763 m in ten minutes. With steady lift, all the
particles grow past their critical wet radii. With a pulse, only 70% do.
Here the droplets consume vapor and release heat as they grow.

For a parcel crossing a [mountain ridge](mountain_wave.py), the result is
an exposure time. The air spends about 625 s above water saturation over
the wide ridge. The calculation holds the vapor loading fixed and omits
condensation, so the duration alone cannot tell you how many droplets form.
Both studies run on a CPU.

## Replay a history or follow material between parcels

Use [ascent replay](parcel_replay.py) to test how often to record a
trajectory for droplet growth. To follow organic vapor across a shared
face, compare the [two parcels](parcel_cluster.py) before and after uptake.

The lofting study releases the same 1,024 individual particles into three layouts
under a steady wind and updraft. Follow four sizes of salt, organic, and mixed
particles through a vertical stack, around a periodic horizontal row, and across
a grid traveling with the air. The saved histories show how many particles and
how much of each species reach each parcel group or leave the domain.

For the model assumptions, start with [parcel theory](../../../../theory/thermodynamics/parcel-dynamics.md). To build a trace or choose a transport mode, follow [Run a parcel experiment](../../../../guide/processes/parcels.md). The ascent replay and two-cell exchange studies also measure sensitivities on CUDA.

<!-- STUDY_LIST_START -->
- [Can a recorded ascent reproduce droplet growth and close two gas budgets?](parcel_replay.py)
- [Can the timing of ascent change cloud activation at the same final height?](transient_parcel.py)
- [How long can a ridge crossing lift a parcel above water saturation?](mountain_wave.py)
- [Water and organic uptake in a rising parcel](aiomfac_multivapor_parcel.py)
- [What crosses a shared parcel face?](parcel_cluster.py)
- [Where does a particle group travel in wind and updraft?](cluster_lofting.py)
<!-- STUDY_LIST_END -->
