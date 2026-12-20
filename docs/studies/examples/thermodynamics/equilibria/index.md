# Phase equilibria

<a id="from-phase-properties-to-equilibrium-aerosol-mass"></a>

## Choose what the surroundings control

If you know the relative humidity, start with the
[alcohol and salt sweep](aiomfac_humidity_sweep.py). The air supplies or
removes water while the droplet retains its alcohol and salt. Each point
is a separate equilibrium. Two adjacent humidities bracket the appearance
of the second liquid, but they give no elapsed time.

If you know the total water in a sealed chamber, use the
[evaporating droplet](aiomfac_evaporating_droplet.py). In its first run,
the same dry ingredients stay in the particle and evaporated water raises
the gas humidity. Compare the final particle water with an equilibrium
calculation that uses the same finite supply. For a population exposed
to stepwise reductions in humidity, use the
[mixing-state ramp](aiomfac_mixing_state_ramp.py) on an NVIDIA GPU.
It tracks which droplets separate first as water moves between the
particles and the gas.

## Check a partitioning result

For organic vapors that can move between gas and liquid, begin with the
[phase properties](activity_part1.py). Then use the
[three-species calculation](equilibria_example.py) to recover the
condensed organic mass from both liquids. The
[five-species calculation](equilibria_part1.py) shows why an organic
balance can pass even when the predicted water mass is implausible.
The [equilibrium equations](../../../../theory/thermodynamics/equilibria-theory.md)
show how the water fraction enters that calculation.

<!-- STUDY_LIST_START -->
- [Follow water–organic mixing from composition to water activity](activity_part1.py)
- [How does water uptake change organic aerosol partitioning?](equilibria_part1.py)
- [How long does an evaporating droplet take to reach two-liquid equilibrium?](aiomfac_evaporating_droplet.py)
- [Separate water uptake from organic partitioning](equilibria_example.py)
- [When does drying split an alcohol–salt droplet into two liquids?](aiomfac_humidity_sweep.py)
- [Which of 1,000 drying droplets first separate into two liquids?](aiomfac_mixing_state_ramp.py)
<!-- STUDY_LIST_END -->
