# Condensation

<a id="growth-and-evaporation"></a>

## Which update order changed?

The [staggered example](staggered_condensation_example.py) changes how
particles take turns drawing from shared vapor. Compare the final particle
masses for `half` and `batch`. They differ even though both relative
mass balance errors are below 2 × 10⁻¹⁵. To test when clean air enters
the box instead, compare [dilution before and after growth](../../../validation/material-properties/process-references.md#compare-dilution-before-and-after-growth).

## Check the heat released by uptake

The [latent heat example](condensation_latent_heat.py) reports energy
per volume for each of five calls. Check their sum using the total
particle mass gain per volume. Multiplying 1.549116 × 10⁻⁸ kg/m³ by
2.26 × 10⁶ J/kg gives about 0.03501 J/m³. This positive value measures
energy released by condensation. The example keeps the temperature fixed.

The [fed pentane drop study](../../../literature/evaporation-and-uptake/pendant-drop/index.md) compares the reported evaporation and temperature with independent heat and mass constraints.

<!-- STUDY_LIST_START -->
- [Does update ordering change a condensation calculation?](staggered_condensation_example.py)
- [How much energy accompanies a condensation step?](condensation_latent_heat.py)
<!-- STUDY_LIST_END -->
