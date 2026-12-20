# Mixture and surface properties

A dissolved solute can lower the equilibrium vapor pressure of water,
while curvature raises it. To decide which effect to calculate, start
with what you know about the particle.

| Question | Inputs to bring | What to read |
| --- | --- | --- |
| How much does the activity model change the pressure? | Component masses, molar masses and pure vapor pressures. For κ, add densities and solute hygroscopicity. | The [strategy tutorial](activity_tutorial.py) prints pressures in Pa and plots activity against water mass fraction. |
| What happens as the mixture changes? | Component masses along a path, molar masses, densities and solute κ values. | The [composition sweep](activity_functions.py) compares four rules against water mole fraction. In the three-component case the dry mixture changes too. |
| How much does curvature raise the pressure? | Wet radius, temperature, surface tensions, molar masses, densities and the materials sharing a phase. | The [surface tutorial](particle_surface_tutorial.py) plots the Kelvin factor against radius. Multiply the flat-surface pressure for the same species and composition by that factor. |

All three examples run on the CPU with `particula[data]`. When combining
the effects, use [the surface pressure equation](../../../../theory/thermodynamics/activity-theory.md)
with properties for a single mixture. The tutorials use different materials.

<!-- STUDY_LIST_START -->
- [Compare activity rules along a composition path](activity_functions.py)
- [How strongly does curvature raise equilibrium vapor pressure?](particle_surface_tutorial.py)
- [Which composition rule controls equilibrium pressure?](activity_tutorial.py)
<!-- STUDY_LIST_END -->
