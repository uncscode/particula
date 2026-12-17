# Charged particles

Choose what to hold fixed. All three examples run on CPU with
`particula[plot]` and return collision coefficients in m³/s.

- For a range of particle sizes, use the [factory](coagulation_with_charge_functional.py)
  if your configuration comes from a dictionary or the
  [builder](coagulation_with_charge_objects.py) if you set each option in
  Python. Both apply the Gatti fit to the same 250 radii and prescribed
  charges. You should recover the same matrix whichever route you take.
- To isolate the effect of changing charge at fixed radii, use the
  [ion comparison](ionparticle-coagulation.py). It pairs a negative ion
  with a 3 nm radius particle and compares five fits at each charge.

To predict how often a pair meets, supply the
[concentrations of both partners](../../../../../theory/dynamics/ion-particle-encounters.md#from-a-pair-coefficient-to-encounters-in-a-sample).
None of these examples evolves a population.

<!-- STUDY_LIST_START -->
- [Ion–particle collision kernels](ionparticle-coagulation.py)
- [Map charged collision rates with a builder](coagulation_with_charge_objects.py)
- [Map charged collision rates with a factory](coagulation_with_charge_functional.py)
<!-- STUDY_LIST_END -->
