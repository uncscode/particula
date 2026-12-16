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

### Convert a lamp spectrum to particle power

A spectrometer may report irradiance per nanometre. For example, an
approximately flat 2 W m⁻² nm⁻¹ from 500 to 510 nm contributes 20 W m⁻²
to the band. Supply 20 for that band in the irradiance sequence, paired
with its representative wavelength in `OpticalConfig`. For a channel
already reported in W m⁻² over the band, use the reported value directly.
A varying spectrum requires integration over the channel.

For an illustrative absorption cross section of 0.5 µm² at the representative
wavelength, the absorbed power is 20 W m⁻² × 0.5 × 10⁻¹² m² = 10 pW per
droplet. At 10⁸ such droplets per m³, that band supplies 10⁻³ W m⁻³ of air.
Over a 0.2 s step with this power held fixed, the absorbed energy increment
is 2 × 10⁻⁴ J m⁻³. Compare the increment with the change between successive
cumulative energy records.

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

### Recover water loss from the two radii

After 24 ms the gas has gained 1.249 × 10⁻⁶ kg of water per m³ of air.
The initial 4 and 6 µm droplets end at about 3.8204555 and 5.8143559 µm.
Since the solute volume stays fixed, the decrease in volume comes from
water loss. For each size, multiply the decrease in sphere volume,
$4\pi(r_0^3-r_t^3)/3$, by the water density of 997 kg/m³. Use radii in
metres and keep the full precision of the saved values until the last step.

| Initial radius | Water lost per droplet (kg) | Droplets per m³ | Water lost per m³ of air (kg) |
| --- | ---: | ---: | ---: |
| 4 µm | 3.440 × 10⁻¹⁴ | 8 × 10⁶ | 2.752 × 10⁻⁷ |
| 6 µm | 8.117 × 10⁻¹⁴ | 1.2 × 10⁷ | 9.740 × 10⁻⁷ |

Add the last column to compare with the change in gas concentration.
Multiply that sum by 0.04 m³ only if comparing the total water transferred
in the box, about 5.00 × 10⁻⁸ kg.

### Reconstruct the first absorbed energy increment

In the illuminated run, the first energy increment comes from the spectrum
at time zero. Multiply the three initial bulk absorption coefficients in
m⁻¹ by their respective band irradiances of 35,000, 50,000 and 25,000 W/m²
and sum the products. The droplets absorb 187.866 W/m³ of air. Over the
first 0.25 ms this gives 0.046966 J/m³, matching the change in the
cumulative absorbed energy.

Using the spectrum at 0.25 ms would instead give 187.814 W/m³. If you see
that value in a reconstruction of the first step, shift the spectrum back
one observation. This pairing applies when you save every heating step.
For a longer output interval, subtract the two cumulative energy readings
to include all intervening steps.
