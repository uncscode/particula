# Aerosol thermodynamics

Activity and phase equilibrium determine how water and organic vapors partition into particles. In a rising air parcel, cooling changes saturation while condensation releases heat. Follow the derivation for the quantity you want to predict.

## Match the equation to the observation

- **Gas concentration in a parcel.** To convert a dry-air mole fraction
  to mass per cubic metre of ambient air, account for water vapor,
  temperature and pressure in [§1.1](air-composition.md).
- **Decay after a source stops.** Divide the steady amount in the
  air by its removal rate to get a residence time. In one well-mixed
  volume with a constant loss coefficient and no incoming tracer, the
  amount falls to 1/e in that time. If surfaces store and return
  the tracer, the decay also depends on what they already hold.
  Compare the two cases in [§1.2](residence-times.md).
- **Element that changes molecule.** Convert each species to the mass
  of the element it carries before adding amounts. When SO₂ becomes
  airborne sulfate, its sulfur leaves the gas and stays in the air until
  it deposits. Check each reservoir as well as the total, because an
  error in a transfer between two reservoirs can cancel in the sum.
  Follow the sulfur in [§1.3](elemental-budgets.md).
- **Temperature of a rising parcel.** A balloon reports the surrounding
  air, while a parcel cools as it expands. Compare them at the same
  pressure, and state the temperature, pressure and humidity where the
  parcel starts. Once vapor condenses, say whether the liquid stays or
  falls out, because that choice changes the parcel’s later temperature
  and density. Follow the ascent in [§1.4](hydrostatic-balance.md).
- **Water vapor overhead.** Moist air near the surface does not guarantee
  more vapor above it. For each layer, multiply the mean specific humidity,
  in kg of vapor per kg of moist air and weighted by air mass, by the
  pressure difference across the layer. Divide by gravity, then add the
  layers. Compare columns between the same pressure levels, and say where
  they stop. Try it in [§1.5](atmospheric-structure.md).
- **Vapor pressure above a solution.** For a flat surface at equilibrium,
  divide the measured partial pressure by the pure-component vapor
  pressure at the same temperature to obtain
  [activity](activity-theory.md). To infer an activity coefficient you
  also need the component's liquid mole fraction.
- **Water exchange with a small drop.** Multiply the flat pure-water
  vapor pressure by the drop’s water activity and by the Kelvin factor
  for its wet radius. With air and drop at the same temperature, water
  initially condenses if its partial pressure in the air is higher than
  this product and evaporates if it is lower.
  Compare two drops in [§4.1](vapor-pressure.md).
- **One liquid or two.** At fixed temperature and pressure, compare the
  free energy of the uniform mixture with that of two liquids holding the
  same total amounts. A mixture can resist small changes in composition
  and still lower its free energy by splitting. A nucleation barrier
  or slow diffusion can delay the split.
  Compare three mixtures in [§4.2](nonideal-mixtures.md).
- **Fraction of an organic compound in particles.** Use the
  [gas and liquid balance](equilibria-theory.md). A vapor measurement
  alone gives no fraction until you know the total amount of that
  compound per volume of air. Exclude particle water from the organic total.
  Dilute one mixture with clean air in [§4.3](organic-partitioning.md).
- **Time to grow or evaporate.** Compare the vapor the air holds with the
  vapor the drop’s surface needs. The larger the gap, the faster a given
  drop gains or loses mass. When many drops share the vapor, they change
  the gap as they grow or shrink, so follow the air and the drops together.
  Time two drops in [§4.4](condensation-kinetics.md).
- **Number of particles that can activate.** At a specified
  supersaturation, [κ-Köhler theory](kappa-kohler-activation.md) gives
  a critical dry diameter for each assumed value of the hygroscopicity parameter κ. Count eligible dry
  particles within each composition class. To follow changing
  supersaturation during ascent, use the [parcel budget](parcel-dynamics.md).

## Topics

<div class="grid cards" markdown>

-   __[Water, aerosol, and motion in a parcel](parcel-dynamics.md)__

    ---

    Derive the water budget of a rising parcel and follow gas and particles
    across a shared face.

-   __[κ-Köhler activation](kappa-kohler-activation.md)__

    ---

    Find the critical dry diameter for a prescribed water supersaturation and
    derive the equilibrium CCN number concentration of a mixed population.

-   __[Activity Theory](activity-theory.md)__

    ---

    Raoult's Law, activity coefficients, and the BAT model for
    non-ideal organic-water mixtures. Learn how particula calculates
    thermodynamic activities using AIOMFAC-derived fits.

    [:octicons-arrow-right-24: Learn More](activity-theory.md)

-   __[Equilibria Theory](equilibria-theory.md)__

    ---

    Liquid-vapor partitioning, phase separation, and equilibrium
    solving in aerosol systems. Understand how particula solves
    for gas-particle equilibrium concentrations.

    [:octicons-arrow-right-24: Learn More](equilibria-theory.md)

</div>

## Related Resources

Try the [phase equilibrium examples](../../studies/examples/thermodynamics/equilibria/index.md)
to compare imposed humidity with a closed water inventory, or use the
[activity examples](../../studies/examples/thermodynamics/activity/index.md)
to choose a mixing model for a known composition.
