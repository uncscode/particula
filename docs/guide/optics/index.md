---
description: Choose a guide to Mie scattering, population extinction, solar flux, optical histories, inverse modeling or particle heating.
---

# Optical calculations

A particle’s radius, refractive index and the wavelength of light determine how
a homogeneous sphere scatters and absorbs light. To predict what an instrument
sees through a sample, you also need the particle size distribution and the
distance the light travels. Start with the guide that matches your observable.

## Match an extinction measurement to the model

An instrument may report an extinction coefficient in inverse megametres (Mm⁻¹), a path optical depth, or a transmitted fraction. Check the wavelength and the quantity in the instrument record before comparing values.

| Instrument result | Model quantity to compare |
| --- | --- |
| An extinction coefficient of 100 Mm⁻¹ | Compare with the [population extinction coefficient](population-extinction.md#population-coefficients-and-path-geometry) at the same wavelength. Convert the measurement to 0.0001 m⁻¹. |
| Optical depth along a 1 km path | Integrate extinction along the actual light path. A uniform 0.0001 m⁻¹ gives an optical depth of 0.10. For a layered path, sum each layer’s coefficient times the distance traveled in it. |
| The fraction of a direct beam transmitted along that path | Apply Beer’s law to the path optical depth. At 0.10 the fraction is exp(−0.10), about 0.905. If the detector also collects scattered light, account for its [angular acceptance](sphere-scattering.md#how-much-scattered-light-enters-a-collection-cone). |

For a time series, [read the wavelength from the optical history](optical-history.md#select-a-channel-from-the-saved-wavelengths). Keep the path length and wavelength with the measured values so the same comparison can be repeated for each sample.

## From one particle to a column

<span id="physical-scope-and-units"></span><span id="particle-spectra-and-retained-absorption"></span><span id="angular-scattering-and-polarization"></span><span id="scientific-basis"></span><span id="device-calculations"></span>

- [Mie scattering, absorption and polarization](sphere-scattering.md) — calculate a single sphere’s spectrum or angular response. Check [which refractive index to pass](sphere-scattering.md#physical-scope-and-units) or [how to prepare a device calculation](sphere-scattering.md#device-calculations).

<span id="population-coefficients-and-path-geometry"></span>

- [Population extinction and optical depth](population-extinction.md) — combine cross sections with bin densities, resolved counts or a radius distribution to predict attenuation of the direct beam.

<span id="solar-flux-through-a-parcel-or-column"></span><span id="compare-several-columns-on-a-warp-device"></span>

- [Solar flux through a parcel or column](solar-flux.md) — compare transmitted and reflected sunlight for different layers or surfaces, including multiple scattering.
- [Polarized radiance above a Rayleigh layer](polarized-rayleigh.md) — compare analyzer readings for an overhead beam and black ground.

## Work with observations or change particle state

<span id="record-an-optical-history-during-a-simulation"></span>

- [Record an optical history](optical-history.md) — sample wavelengths as particles evolve and read the resulting time series.

<span id="fit-bulk-optical-measurements"></span>

- [Fit bulk optical measurements](inverse-modeling.md) — estimate refractive index or mixing state from size distributions and optical observations, and check which parameters the measurements constrain.

<span id="absorption-and-a-particle-energy-balance"></span><span id="feed-light-absorption-back-into-evaporation"></span>

- [Optical heating and evaporation](optical-heating.md) — turn absorbed light into particle heating and water loss under prescribed illumination.
