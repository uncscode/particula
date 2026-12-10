# Sources and dilution

<a id="nucleation-connect-formation-rates-to-material-and-particle-counts"></a>

<a id="sources-and-losses"></a>

## Choose the example by the material budget

Follow the material across the boundary of your modeled volume. That tells you which quantities to compare before and after a step.

| What happens in the chamber? | What should the calculation show? |
| --- | --- |
| Clean air flushes a chamber at fixed volume. | In the [dilution run](cpu_dilution.py), compare the surviving fractions of gas concentration and represented particle count. Individual particles retain their mass. |
| A pulse introduces particles made outside the chamber. | The [external addition](adding_particles_during_simulation.py) puts the incoming number and material in free slots. Compare the inventory increase with the injected material and check that the original particles retain their properties. |
| Vapor already in the chamber forms new particles. | The [bounded precursor example](cpu_nucleation.py) pairs gas depletion with particle material gained. Sum the mapped gas and particle inventories over the same volume before and after formation. |
| A supplied vapor and a particle source act alongside growth and collisions. | In the [coupled source example](custom_nucleation_single_species.py), track the external vapor supply separately when interpreting the number and material histories. |

<!-- STUDY_LIST_START -->
- [Add an external population without changing existing particles](adding_particles_during_simulation.py)
- [Couple an illustrative particle source to growth and collisions](custom_nucleation_single_species.py)
- [Create particles by transferring a bounded precursor source](cpu_nucleation.py)
- [Dilution changes abundance without shrinking particles](cpu_dilution.py)
<!-- STUDY_LIST_END -->
