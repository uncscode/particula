# Water activity

<a id="activity-and-partitioning-examples"></a>

## Which vapor pressure do you need?

For a flat liquid at equilibrium, multiply the activity of the component
of interest by its pure-component vapor pressure at the same temperature.
Choose the example that returns that component.

| Question | Calculation | What to read |
| --- | --- | --- |
| How much does each vapor pressure fall under ideal mixing? | [Ideal activity](ideal_activity_example.py) | Use the water and organic mole fractions, even when the input masses are equal. |
| How does nonideal mixing affect the organic vapor? | [BAT comparison](bat_activity_example.py) | Compare the returned organic activity with the ideal organic mole fraction. Subtracting that activity from one would give the wrong water activity. |
| How does a soluble particle take up water? | [κ example](kappa_activity_example.py) | Read water activity at a specified water content. To infer uptake at a given humidity, solve for the water content instead. |

The [model comparison](activity_tutorial.py) runs on the CPU. To follow
two vapors exchanging with a particle, use the
[closed box](aiomfac_closed_box.py). Water can enter while the organic
leaves because each vapor has its own pressure difference. The full
solver comparison there requires an NVIDIA GPU.

## From water content to a particle count

If you know the water mass fraction, the [κ example](kappa_activity_example.py)
shows how to calculate water activity. To estimate how many particles can
activate at a given supersaturation, you also need their dry sizes and
abundances. In the [chamber example](equilibrium_ccn_spectrum.py), water
doubles each particle's volume. A 90 nm dry seed is then about 113 nm
across. Comparing that wet diameter with the 104.54 nm dry cutoff at
0.2% supersaturation would incorrectly include the entire class.

For a measured count, check how long particles had to grow and what size
the instrument detects. The [CCN experiment guide](../../../../guide/processes/ccn-retrieval.md)
connects those choices to the inferred κ. For comparisons with measured
composition, see [Particle water uptake and activation](../../../literature/particle-water-uptake/index.md).

<!-- STUDY_LIST_START -->
- [Choose an activity model by the comparison it enables](activity_tutorial.py)
- [Compare ideal and nonideal organic activity](bat_activity_example.py)
- [Connect water content to hygroscopicity](kappa_activity_example.py)
- [Equal mass does not mean equal activity](ideal_activity_example.py)
- [How many particles remain eligible to activate as a chamber is diluted?](equilibrium_ccn_spectrum.py)
- [Water and organic exchange in a closed box](aiomfac_closed_box.py)
<!-- STUDY_LIST_END -->
