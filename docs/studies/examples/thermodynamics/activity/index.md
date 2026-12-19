# Water activity

<a id="activity-and-partitioning-examples"></a>

Activity connects mixture composition to equilibrium vapor pressure. A useful
first question is whether changing a mixing assumption materially changes the
pressure reduction for the component you care about. The examples below build
from that comparison to water uptake and condensed organic mass.

Start with [ideal activity](ideal_activity_example.py) to connect composition
and partial pressure. Use [BAT](bat_activity_example.py) to explore how
nonideal mixing changes organic activity.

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
