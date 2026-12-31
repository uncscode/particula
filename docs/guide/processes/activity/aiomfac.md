# Model activities and phase equilibrium with AIOMFAC

How much water will a particle take up when it contains both an organic
compound and a salt? Dissolved ions and organics change the activity of water,
and the mixture may separate into liquids of different composition. AIOMFAC
calculates the activity of each exchanging species in the liquid. To predict water uptake, you
also need to specify how much water is available or what humidity the
surrounding air maintains.

The [water–alcohol–salt example](#stable-liquids-and-gasparticle-equilibrium)
shows how to distinguish those calculations. If your question is how much salt
dissolves, go to [the crystal and ion mass balance](#follow-salt-mass-into-dissolved-ions-and-back-into-crystals).
For mixtures that can use a simpler activity model, see the
[activity guide](../activity.md).

## AIOMFAC in native isothermal condensation

The [standard and full profiles](../../getting-started/installation/index.md#choose-a-profile)
include the separate GPL-3.0-or-later `particula-aiomfac` backend.
For just the model and Particula core, use
`python -m pip install "particula[aiomfac]>=0.4.1"`.
[Add Warp](../../gpu/index.md#install-warp-for-your-project) for accelerated
workflows that require it. The backend source distribution
also includes instructions for installing the paired development wheels and an
executable example for a closed water inventory.

Configure `ActivityFactory().get_strategy("aiomfac", parameters)` with a
`MixtureSpec` describing all dissolved organics and fully dissociated salts.
Use `material_mapping` to associate each participating material index with its
component name, and `inert_indices` for inert materials. Include dissolved
components that stay in the particle because they affect the activity of the
exchanging species. The gas species map selects which neutral material can
exchange. Each CPU rate evaluation uses the particle’s current liquid
composition and its temperature in kelvin.

The standalone calculator reports neutral activities on the mole-fraction
scale and ion activity coefficients on the molality scale. Mixtures with
bisulfate or closed carbonate equilibria require a speciation solver.

## Stable liquids and gas–particle equilibrium

Native simulations default to one homogeneous liquid (`phase_mode="single_liquid"`).
Choose `"stable"` when the liquid may separate during condensation or a parcel
calculation. The model evaluates the activities directly at the current
composition and temperature, assuming that the liquids equilibrate instantly.
The particle still stores one total mass per material. Coexisting liquids share
the same neutral chemical potential at each gas exchange step, and the transport
model applies its own curvature correction.

Consider water, 2-propanol and ammonium sulfate at 303.15 K. First hold all
three masses fixed at 0.40, 0.42 and 0.18 in a common mass unit.
`phase_equilibrium` finds how the materials divide between liquids, and
`activities_at_temperature` gives their equilibrium water activity. Both calls
take masses in native material order.

Now keep the same temperature and alcohol-to-salt mass ratio, but let water
exchange with air at 77% relative humidity. In `strategy.solve`, supply
the alcohol and salt inventories as 7 and 3 µg/m³. Only water has a
pure-vapor saturation concentration (also in µg/m³), so both dry materials
remain condensed. The solver determines the water inventory needed to reach
the imposed humidity.

```python title="Requires particula-aiomfac"
from particula.equilibria import EquilibriaFactory
from particula.particles import ActivityFactory
from particula_aiomfac import MixtureSpec

groups = {
    "water": {16: 1},
    "2-propanol": {141: 2, 151: 1, 153: 1},
    "ammonium sulfate": {204: 2, 261: 1},
}
activity = ActivityFactory().get_strategy("aiomfac", {
    "mixture": MixtureSpec(groups),
    "material_mapping": dict(enumerate(groups)),
    "phase_mode": "stable",
})
liquids = activity.phase_equilibrium([0.40, 0.42, 0.18], 303.15)
water_activity = activity.activities_at_temperature(
    [0.40, 0.42, 0.18], 303.15, ["water"]
)
strategy = EquilibriaFactory().get_strategy(
    "liquid_vapor", {"activity_model": activity}
)
result = strategy.solve(
    inventories=[0.0, 7.0, 3.0], temperature=303.15,
    saturation_concentrations={"water": 3.03e7}, relative_humidity=0.77,
)
```

The fixed mixture forms two liquids with a common water activity of about
0.770. Inspect `liquids.alpha_masses` and `liquids.beta_masses` in the input
material order. Each liquid holds about half the water, but one holds about
95% of the alcohol and the other about 75% of the salt. Equal water activity
can therefore coexist with quite different compositions.

In the humidity-controlled calculation, the particle phases take up about
6.67 µg/m³ of water in total. Sum `result.water_content` to recover that
amount. To compare with the fixed mixture above, divide by the total
condensed mass. The water fraction is about 6.67 / (6.67 + 7 + 3) = 0.40.
Both calculations give nearly the same composition because the dry mass
ratio is the same and the imposed RH is close to the first mixture’s
water activity.

Why is `result.water_exchanged` so much larger? The system starts with
zero water. The reservoir supplies vapor as well as liquid water. Multiply
0.77 by the saturation concentration of 3.03 × 10⁷ µg/m³ to get the vapor
concentration alone, 23.331 g/m³. Add the condensed water in the same
units to check the total exchange.

For a sealed box, omit `relative_humidity` and supply the initial gas
and condensed water together in the water entry of `inventories`. List
every exchanging neutral, including water, in `saturation_concentrations`.

Inspect the convergence diagnostics before interpreting the phase amounts,
per-phase chemistry and gas inventories. If `result.liquids` is `None`,
check `result.solid_liquid` for crystals or dry ions. When no condensed
material remains, the gas contains all the mass.

Standalone equilibrium defaults to stable liquids. With `execution="cuda"`,
the standalone bulk solver controls the reservoir calculation on the host and
evaluates liquids on the device. Native resident condensation and parcel
calculations keep the phase search on the device. The search requires a
dissolved mixture and admits at most two liquids. Check solver failures for
states outside that range. [Liquid equilibrium assumptions](../../../theory/thermodynamics/equilibria-theory.md#from-aiomfac-activities-to-coexisting-liquids)

To see the effect of the water boundary condition, compare the
[humidity sweep](../../../studies/examples/thermodynamics/equilibria/aiomfac_humidity_sweep.py)
with the [closed evaporating droplet](../../../studies/examples/thermodynamics/equilibria/aiomfac_evaporating_droplet.py).
The [humidity ramp for 1,000 individual droplets](../../../studies/examples/thermodynamics/equilibria/aiomfac_mixing_state_ramp.py)
follows particles with different compositions.

## Follow salt mass into dissolved ions and back into crystals

Start with the form of the salt you measured. `SpeciesInventory` takes
physical mass concentrations in µg/m³ of air. For solid NaCl, enter its mass
in `solids`. For dissolved NaCl, enter the separate masses of Na⁺ and Cl⁻
in `liquid_ions` under AIOMFAC IDs 202 and 242. Assign each mass once across
the solid, liquid-neutral, liquid-ion, gas, surface-ion and dry-residual-ion
fields.

The example puts 1 µg/m³ of halite in 1,000 µg/m³ of liquid water at 298.15 K.
Read the solid and liquid-ion inventories together to see where the salt went.

```python title="Requires particula-aiomfac"
from particula.particles import ActivityFactory
from particula_aiomfac import MixtureSpec, SpeciesInventory

groups = {"water": {16: 1}, "NaCl": {202: 1, 242: 1}}
salt_model = ActivityFactory().get_strategy("aiomfac", {
    "mixture": MixtureSpec(groups),
    "material_mapping": dict(enumerate(groups)),
    "phase_mode": "stable",
    "solids": {"NaCl": "halite"},
})
state = salt_model.equilibrate_species(
    species_inventory=SpeciesInventory(
        liquid_neutrals={"water": 1000.0}, solids={"NaCl": 1.0},
    ),
    temperature=298.15,
)
print(state.inventory.solids, state.inventory.liquid_ions)
```

The amount of liquid water determines how much salt remains crystalline in
this example. With 1,000 µg/m³ of water, all the halite dissolves. The
0.393375 µg/m³ of sodium and 0.606625 µg/m³ of chloride account for the
original 1 µg/m³ of salt. Repeat the calculation with `"water": 1.0`, keeping
the salt loading and temperature fixed. About 0.639611 µg/m³ of halite now
remains crystalline.

Use `inventory.total_mass` to check conservation across phases. The analytical
feed and phase diagnostics describe the same mass. At complete dry-out, an
ion with insufficient counterion or no specified mineral remains in
`residual_ions`; include that field when tracing where the salt went.

### Include a finite gas inventory

Pass `gas_reactions` and declare the aqueous constituents in the mixture.
The supplied `HCL_298` and `NH3_298` reactions in
`particula_aiomfac.reservoirs` apply at 298.15 K. Each `GasReaction`
specifies stoichiometry, the natural logarithm of the equilibrium constant,
temperature, reference pressure and signed gas charge.

#### Check the installed backend

Particula 0.6.0 uses a separately installed backend. With the
[published 0.1.5 backend](https://github.com/uncscode/particula/tree/particula-aiomfac-v0.1.5/packages/particula-aiomfac),
a small residual can hide a large relative error in a trace component.
Check each component's inventory independently before using wet results.
Exclude dry NH₄Cl gas–solid exchange. The solver can leave both gases
unchanged and return a zero residual without evaluating that exchange.
Recheck earlier results if they depend on either case.

#### Development backend only

The [development source](https://github.com/uncscode/particula/tree/7f4c6e70e5f064cf0338a71c5b22c25184868181/packages/particula-aiomfac)
adds the initialization and safeguards below. It still reports 0.1.5.
Record the backend commit or wheel hash alongside the Particula version.

With liquid water present, the NH₃ and HCl reactions consume and release
H⁺, respectively. Their proton contributions can cancel even when both
gas amounts are appreciable. For this pair, the direct aqueous gas
exchange solver uses the smaller of the total ammonium and chloride
inventories (mol/m³) to initialize the fit. When other anions are present,
the initial chloride charge ratio uses the total chloride and ammonium
inventories, including gas and crystal. Mixtures with sulfate or carbonate
chemistry use a separate reactive solver.

Water can dominate the total mass even when a trace ion has a large
relative error. The direct wet solver checks each active component across
liquid, crystal, surface and gas, including the anion determined by charge
balance. It accepts a relative error of at most `1e-7` against each initial
molar inventory. For a component consumed by a gas dissolution reaction,
such as H⁺ with NH₃, the net inventory can be zero. The same limit applies
to the absolute natural log of the ratio of sources to sinks instead.
An unresolved balance raises `ConvergenceError`. For wet NH₄Cl, check
ammonium equivalents and chloride separately, including any remaining
crystals and both gases.

If a solid transfer runs out of iterations, `ConvergenceError` identifies
the salt and the trial interval in mol/m³. This interval belongs to one
step of the calculation. To check sensitivity to the initial gas and
crystal split, keep the water, component totals, temperature and allowed
phases fixed. Agreement across starts checks numerical consistency.
It does not establish that a concentrated brine is physically stable.

For example, with only HCl exchange and no nitrate solid or surface,
the liquid nitrate mass (ion 245) should stay constant. If you also
specify HNO₃ dissolution to H⁺ and NO₃⁻, compare the sum of liquid nitrate
and gaseous HNO₃ in **moles** before and after the solve. Each HNO₃
molecule contributes one nitrate equivalent.

The NH₃ and HCl reactions need a liquid reference. With both enabled and
NH₄Cl declared as a solid, `equilibrate_species` raises `ValueError` in a
completely dry parcel if both gases are present or if NH₄Cl is supplied
or forms from dry ions. The solver does not evaluate dry gas–solid exchange.
Chloride in halite alone does not count as HCl gas.

#### Interpret the result on either backend

Read `state.residual` as the largest absolute scaled residual reported
by the selected exchange solver. The solver checks bulk mass and charge
closure separately. The development backend’s direct wet solve includes
component balances in the residual, even for the anion determined by
charge balance. A zero value can also mean that the solver skipped
the exchange equations. For example, a dry salt inventory can close its
mass and charge balances without testing a gas pressure product.

Charged transfer also requires an `IonSurface` with measured or explicitly
assumed binding constants, site capacity in mol/m³ of air and capacitance in
F/m³ of air. The equilibrium gas-ion amount depends on these electrochemical
inputs. Include the returned interfacial and gas populations when checking
charge balance.

### Apply the closed solve to a native particle population

Pass `species_layout=SpeciesLayout(...)` and `species_options={...}` to
`Equilibria(strategy, ...)`. Map each physical material exactly once, with
separate materials for the solid and dissolved ions. Select one internally
mixed population per box and reserve two slots so the runnable can represent
a fractional mean charge using adjacent integer charge states.

For non-unit discrete box volumes, use the development backend from the
same checkout as Particula. For both `discrete` and `particle_resolved`,
store counts in `particles.population`. Multiply each slot’s number density
(m⁻³) by its box’s represented air volume (m³) once. The solver uses
densities and redistributes the represented counts among the reserved
charge states. To check a closed mass budget in kg/m³, add the participating
gas concentrations to the sum of `particles.species_mass_density` in each
box. Continuous radius PDFs are unsupported here.

Native kinetic condensation and parcel transport exchange the configured
neutral vapors. The species runnable handles ions, crystals and charged gases
in an instantaneous equilibrium step. After the step, inspect
`aerosol.equilibria_result` for each box’s report.

## Select the carbonate reference

For stable carbonate calculations, set `"carbonate_model": "gibbs_consistent"`
in the activity factory parameters. This extension uses a molal reference for
dissolved CO₂ and includes the corresponding ion and solvent chemical
potentials. If the gas species map includes CO₂, use its Henry-law pressure
at unit molal activity to convert activity to partial pressure. Supply gas
equilibrium constants on the same reference. Historical single-liquid
calculations use the default `"pinned"` carbonate model. Phase stability and
the carbonate extension both require direct evaluation.
[Carbonate derivation](../../../theory/thermodynamics/equilibria-theory.md#a-gibbs-consistent-carbonate-extension)
