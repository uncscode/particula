# Estimate water activity from hygroscopicity

Will a salt particle take up water at a given relative humidity? If you know
the dry material’s hygroscopicity, κ, and how much water it already contains,
use `ActivityKappaParameter` to estimate its water activity. For a flat
solution surface, that activity equals the relative humidity (as a fraction)
at which the particle and vapor are in equilibrium. Comparing it with the
ambient humidity tells you which way water will move.

## Compare two water contents at the same salt loading

Consider two particles with the same ammonium sulfate loading and different
amounts of water. Give the salt a κ of 0.61 and keep its mass fixed. The
model assumes additive volumes, so it needs the density of each component
to convert the input masses to volumes. Water is first in every array:
`water_index=0` tells the model which entry represents water. The builder
converts the supplied g/cm³ and g/mol values to SI units.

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

Adding water dilutes the salt and raises water activity. Doubling the water
mass brings the equilibrium humidity from 87.1% to 93.1%. At 90% ambient
relative humidity, vapor pressure would exceed the equilibrium value for
the drier composition and water would condense. For the wetter composition,
the same air would favor evaporation. This comparison holds temperature
fixed and neglects curvature.

To repeat the comparison for a different dry mixture, enter each material’s
κ and density in the same species order as its mass. To configure the model
by name, use the factory selector `"kappa"`.

## Connect the calculation to growth or activation

On a small spherical droplet, curvature raises the equilibrium vapor pressure.
For a seed of known dry size, vary its water content and multiply the activity
at each composition by the Kelvin factor for that wet size. The peak of this
equilibrium curve gives the critical saturation ratio for activation.
[Water activity example](../../../studies/examples/thermodynamics/activity/kappa_activity_example.py)
· [κ-Köhler activation theory](../../../theory/thermodynamics/kappa-kohler-activation.md)
· [Choose an activity model](../activity.md)
