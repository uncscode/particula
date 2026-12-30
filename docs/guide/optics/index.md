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

## Cite the optical calculation you ran

Wrap the CPU calculations you want to credit in the same collection. For
example, compute a homogeneous sphere’s efficiencies and convert them to
cross sections using the same radius in metres.

```python
from particula import citations, optics

with citations.collect() as run:
    q = optics.get_mie_efficiencies(100e-9, 550e-9, 1.5 + 0.02j)
    area = optics.get_cross_sections(q, 100e-9)

report = run.cite()
print(report.explain("BohrenHuffmanSmallParticles"))
```

The report separates the homogeneous coefficients, efficiency sums and area
conversion. A population with distinct core and shell indices also uses the
Aden–Kerker solution when both layers are present. A transparent medium with
a matching particle index or a zero radius skips the homogeneous series.

Include `earth_reference` in the collection to credit its spectral inputs.
A custom wavelength grid retains the full table’s band edges. Supplied
pressures and gas depths replace their respective reference fields. Below
sea level, reference gas absorption still uses the archived pressure slope.
At night, the solar spectrum still supplies weights for custom gas bands
with multiple nodes. A single node always has normalized weight one.
Calling `solve_shortwave` on prepared arrays records the transport method
without guessing where the arrays came from.

A converged `fit_optical` records the bounded optimizer and the CPU methods
that produced the returned predictions, even when the fit reuses its last
evaluation. A successful `profile_optical` credits the predictions selected
at each grid point and the optimizer only when a parameter remains free.
Retrievals exclude other trial points, and only occupied bins in groups
with nonzero detector response can contribute particle scattering.
For absorption-only measurements of lossless particles, the report omits
Mie citations because the solver sets their absorption to exactly zero.

`MixingStateModel` computes wet particle properties at construction,
before detector selection. Include construction in the collection to
credit growth on an occupied grid. Later predictions reuse those properties.
`EffectiveIndexModel` computes growth during prediction when given relative
humidity and kappa. In a fit it counts only occupied, observed groups.

Review mixing assumptions, surface models and device calculations
separately before preparing a bibliography.
