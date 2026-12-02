---
description: Compute optical heating and evaporation of illuminated solution droplets and check the water and energy budgets.
---

# Feed light absorption back into evaporation

Will illumination warm a droplet enough to change its water content? A
particle’s absorption cross section tells you how much power it draws from a
specified light field. Its temperature also depends on how quickly it exchanges
heat with the gas, emits infrared radiation and loses water. In Particula,
`OpticalHeating` advances those exchanges for a particle-resolved population
of warm liquid spheres containing water and a nonvolatile absorbing solute.

## Absorption and a particle energy balance

Start with the current radii, composition-dependent refractive indices and
population weights. Calculate each particle’s absorption cross section in m²
at each wavelength. Prescribe the incident light or obtain it from a transport
model. Multiplying each cross section by its band-integrated irradiance in
W m⁻² and summing over bands gives absorbed power in W per physical particle.
Weight the individual contributions by the represented number per air volume
when comparing them with a bulk energy budget.
[Optical calculations](index.md) · [Solar flux through a parcel or column](solar-flux.md)

The heating step evaluates absorption when its turn in the process sequence
begins. It solves the per-particle temperature balance with gas conduction,
grey infrared emission, sensible heat and latent cooling. Evaporated water
enters the mapped gas species according to the native particle counts and
represented volume. A custom feedback process must likewise refresh the optics
as particle size or composition changes and preserve the owning process’s
conservation, volume and array mutation contracts.

## Set up a heating step

1. Set up the water and solute materials in your resolved population. Construct
   `OpticalHeating` from `particula.dynamics.optical_heating` with an
   `OpticalConfig`, the band-integrated irradiances, the gas species name
   (for example, `gas_water="water"`) and the heating physics.
2. Call `heating.attach_fields(aerosol)` once before starting a new run. The
   registered fields retain temperature in K and absorbed power in W per
   physical particle for each slot, and cumulative energy transfers in J m⁻³
   of air.
3. For a resident run, register `OpticalHeating` and the `OpticalHeatingAdapter`
   from `particula.dynamics.optical_heating_gpu` on a `ProcessRegistry` and
   pass the registry to `prepare`. The staged resident operation supports exact
   checkpoints.

The model assumes prescribed, optically thin illumination, continuum transport,
a liquid water–solute surface activity and one-way evaporation. The gas and
longwave radiation temperatures are prescribed reservoirs. Geometry and
gas-water concentration stay fixed during each temperature solve. If particle
size or humidity changes substantially over a step, shorten the timestep and
compare the resulting temperature and vapor gain.

## Check the light and dark water budgets

In the [illuminated evaporation example](../../studies/validation/material-properties/optical-heating/illuminated_evaporation.py),
two wet droplet sizes begin in equilibrium at 88% relative humidity, with gas
and radiation baths at 298.15 K. The dark control keeps its initial radii.
Under the illustrative exposure of 110 kW/m², the droplets shrink and the gas
gains water. Check the vapor gain against the represented liquid-water loss
and compare absorbed energy with the sensible, conductive, radiative and
latent transfers.

When comparing optical records with the energy balance, align the times.
Stored absorbed power uses the cross sections at the start of the heating
step. An optical observer sampling after the accepted step sees the smaller
droplets at its end. Use the starting spectrum to reconstruct the power
that drove evaporation, and the ending spectrum to describe the particles
available for the next step.
