# Estimate water activity from hygroscopicity

How does adding water to an ammonium sulfate particle change its equilibrium
water vapor pressure? The κ model describes the dissolved material with a
dimensionless hygroscopicity parameter. From the water and dry-material
volumes, it estimates the water activity, the fraction of pure water’s
equilibrium vapor pressure over a flat surface at the same temperature.

## Compare two water contents at the same salt loading

Use κ = 0.61 for ammonium sulfate in this example. Supply the component
densities so the strategy can convert mass to volume. Keep the species in
the same order in every array. Here water comes first, so `water_index=0`
selects the water activity in the output. The builder accepts densities in
g/cm³ and molar masses in g/mol and converts them to SI internally.

```python
import numpy as np
from particula.particles import ActivityKappaParameterBuilder

water_index = 0
model = (
    ActivityKappaParameterBuilder()
    .set_kappa(np.array([0.0, 0.61]))
    .set_density(np.array([1.0, 1.77]), "g/cm^3")
    .set_molar_mass(np.array([18.015, 132.14]), "g/mol")
    .set_water_index(water_index)
    .build()
)

for water_mass in (0.7e-9, 1.4e-9):
    mass = np.array([water_mass, 0.3e-9])  # kg/m³, water and salt
    print(f"{model.activity(mass)[water_index]:.3f}")
```

Doubling the water mass raises water activity from 0.871 to 0.931. The salt
occupies a smaller fraction of the total volume in the wetter particle, so
its equilibrium water vapor pressure is closer to that of pure water. To use
your own composition, supply the dry materials’ κ values and densities in
their corresponding positions. The factory selector for this strategy is
`"kappa"`.

## Connect the calculation to growth or activation

These two values describe prescribed compositions. To predict cloud droplet
activation, combine the water activity with the Kelvin curvature term for a
spherical droplet and find the peak of the resulting equilibrium curve. The
volume calculation assumes additive material volumes. The full composition
sweep and the activation derivation show how to use each calculation.
[Water activity example](../../../studies/examples/thermodynamics/activity/kappa_activity_example.py)
· [κ-Köhler activation theory](../../../theory/thermodynamics/kappa-kohler-activation.md)
· [Choose an activity model](../activity.md)
