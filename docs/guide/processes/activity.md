# Choose an activity model

How much water vapor can coexist with a particle of known composition?
For a flat liquid surface at a given temperature, multiply the vapor pressure
of pure water by the water activity of the mixture. The model you need depends
on what you know about the solute and whether you also need the activity of
an exchanging organic compound.

<div aria-hidden="true">
  <span id="overview"></span>
  <span id="binary-bat-in-a-kinetic-simulation"></span>
  <span id="aiomfac-in-native-isothermal-condensation"></span>
  <span id="stable-liquids-and-gasparticle-equilibrium"></span>
  <span id="select-the-carbonate-reference"></span>
  <span id="follow-salt-mass-into-dissolved-ions-and-back-into-crystals"></span>
  <span id="key-benefits"></span>
  <span id="who-its-for"></span>
  <span id="capabilities"></span>
  <span id="unified-activity-api-in-particulaparticles"></span>
  <span id="available-strategies"></span>
  <span id="kappa-parameter-activity"></span>
  <span id="non-ideal-activity-bat-model"></span>
  <span id="integration-with-equilibria"></span>
  <span id="typical-workflows"></span>
  <span id="1-choose-an-activity-model"></span>
  <span id="4-integrate-with-equilibria"></span>
  <span id="use-cases"></span>
  <span id="use-case-1-hygroscopic-growth-calculation"></span>
  <span id="use-case-2-organic-aerosol-partitioning"></span>
  <span id="use-case-3-comparing-activity-models"></span>
  <span id="configuration"></span>
  <span id="best-practices"></span>
  <span id="limitations"></span>
  <span id="faq"></span>
  <span id="which-activity-model-should-i-use"></span>
  <span id="how-does-activity-connect-to-equilibria"></span>
</div>

## Which activity do you need?

| Your calculation | What to use |
| --- | --- |
| Vapor pressure over an ideal liquid mixture | Use `ActivityIdealMolar` for Raoult’s law. |
| Activity defined on the mass-fraction scale | Use `ActivityIdealMass`. The example below compares both scales for the same mixture. |
| Water activity at a known water content and dry-material hygroscopicity | [Calculate water activity with κ](activity/kappa.md) using the water and dry-material volumes. |
| Water and one organic compound with known molecular properties | [Model a water–organic mixture with BAT](activity/bat.md). Choose organic activity alone or both activities for exchange with the gas. |
| Dissolved ions, several organics, or phase separation | [Model electrolyte mixtures with AIOMFAC](activity/aiomfac.md). Map the components and choose the phase calculation that matches the experiment. |

<div aria-hidden="true">
  <span id="getting-started"></span>
  <span id="quick-start-ideal-activity-calculation"></span>
  <span id="prerequisites"></span>
  <span id="3-compute-activity-or-partial-pressure"></span>
  <span id="how-do-i-get-activity-coefficients"></span>
</div>

## Ideal activity strategies

Suppose your instrument reports equal mass concentrations of water and an
organic compound. Would Raoult’s law then give half the vapor pressure of
pure water? Run the two strategies on the same composition. The first entry
in each array is water, and both input mass concentrations are in kg/m³.

```python
import numpy as np
import particula as par

mass = np.array([0.5e-9, 0.5e-9])
molar_mass = np.array([0.018015, 0.200])  # kg/mol
molar = par.particles.ActivityIdealMolar(molar_mass=molar_mass)
molar_activity = molar.activity(mass_concentration=mass)
mass_activity = par.particles.ActivityIdealMass().activity(mass_concentration=mass)
print(molar_activity, mass_activity)
```

The predicted water vapor pressure stays close to its pure-water value.
A water molecule has about one-eleventh the mass of the organic molecule,
so water supplies 91.7% of the molecules even though it supplies only 50% of
the mass. Raoult’s law uses that molecular share. For a pure-water pressure of
3169 Pa, the mixture gives about 2907 Pa:

```python
pure_pressure = np.array([3169.0, 0.001])  # Pa
partial_pressure = molar.partial_pressure(pure_pressure, mass_concentration=mass)
print(partial_pressure[0])  # water, about 2907 Pa
```

For a real solution, interactions between molecules can shift the pressure
away from the ideal prediction. On the mole-fraction scale, the activity
coefficient measures this departure: divide the activity by the species’ mole
fraction when that fraction is positive. Ideal mixing gives a coefficient of one.

To choose between nonideal models, compare their predictions with observations
at the same composition and temperature. In aqueous citric acid at 293.15 K,
BAT and AIOMFAC gave nearly the same water activities, yet both exceeded all
12 values measured by Marsh and colleagues. For that solution, switching
between the models did little to improve agreement with the droplets.
[Citric acid measurements and model comparison](../../studies/literature/particle-water-uptake/citric-acid/index.md)

<div aria-hidden="true">
  <span id="builder-usage-patterns"></span>
  <span id="factory-usage-for-dynamic-selection"></span>
  <span id="2-configure-with-a-builder"></span>
  <span id="strategy-parameters"></span>
  <span id="factory-strategy-types"></span>
  <span id="related-documentation"></span>
  <span id="can-i-use-custom-activity-models"></span>
  <span id="see-also"></span>
</div>

For equations and phase assumptions, see [particle-phase activity theory](../../theory/thermodynamics/activity-theory.md).
To compare model outputs, run the [water activity examples](../../studies/examples/thermodynamics/activity/index.md).
The [construction tutorial](../../studies/examples/thermodynamics/particle-properties/activity_tutorial.py)
shows how to configure a strategy through a builder or select it by factory name.
