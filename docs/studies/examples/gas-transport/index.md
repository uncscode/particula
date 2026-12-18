# Gas transport properties

Choose the calculation by what you measured. Temperature and pressure
determine gas properties for a specified gas. To predict where particles
go, you also need the wind and a model for motion relative to the air.

| Reader question | Where to start | What to compare |
| --- | --- | --- |
| How does warmer air change drag? | [Dynamic viscosity](dynamic-viscosity.py) | Check the reference value at 0 °C before using the value at 25 °C. |
| Will lowering pressure change particle mobility? | [Mean free path](mean-free-path.py) | Divide the molecular path by particle radius, then [check the slip correction](../../../guide/processes/psl-mobility.md). |
| Does a puff follow a turning wind? | [Changing soundings](turning_sounding.py) | Compare the horizontal track with the displacement from integrating both wind components. |
| Why does the puff widen? | [Uniform wind](turbulent_puff.py) or [a circulating eddy](stratocumulus_eddy.py) | Use uniform wind to isolate numerical spreading. In the eddy, even a patch of air markers deforms. |
| Does descent mean removal? | [Particle settling](cloud_particle_settling.py) | Compare mean height with the fraction that has touched the surface. |

The two gas property scripts run on CPU with the base installation. For
the flow examples, check the device used for the saved result before
comparing your own trajectories.

## All gas transport examples

<!-- STUDY_LIST_START -->
- [Dynamic Viscosity](dynamic-viscosity.py)
- [How does a tracer patch follow a stratocumulus eddy?](stratocumulus_eddy.py)
- [How wide is the same puff on a grid and as individual particles?](turbulent_puff.py)
- [Mean Free Path](mean-free-path.py)
- [Where does a dust puff go when the wind turns?](turning_sounding.py)
- [Which particles reach the surface beneath a cloud eddy?](cloud_particle_settling.py)
<!-- STUDY_LIST_END -->
