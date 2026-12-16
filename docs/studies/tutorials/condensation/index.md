# Condensation

## Choose a reservoir for the calculation

Start with the [glycerol calculation](condensation_1_bin.py) if you need
the direction of transfer. Its mean rate is negative, so the particles
are losing mass overall. The plotted spectrum is the initial population.
No time has elapsed, so the plot cannot tell you how far the radii shrink.

For a growth history, decide where the water comes from.

| Source of water | What to check after uptake |
| --- | --- |
| An external supply maintains the vapor concentration | In the [maintained reservoir](condensation_2_massbin.py), `update_gases=False` leaves gas concentrations unchanged. The increase in particle water measures the net supply from outside the box. |
| The particles share a finite amount of vapor | In the [closed box](condensation_3_massresolved.py), `update_gases=True` lets the reservoir respond. Multiply each gas concentration by the box volume and add the corresponding particle inventory. Each material total should stay fixed. |

The two water tutorials also use different initial populations. To isolate
the effect of replenishing vapor, use the fixed and closed rows of the
[matched growth calculation](../../validation/material-properties/process-references.md#compare-dilution-before-and-after-growth).

<!-- STUDY_LIST_START -->
- [Condensation in radius bins](condensation_1_bin.py)
- [Water uptake from a maintained vapor reservoir](condensation_2_massbin.py)
- [Competition for a finite water-vapor reservoir](condensation_3_massresolved.py)
<!-- STUDY_LIST_END -->
