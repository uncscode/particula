---
description: Compare light measured beside a sampler with paths through the atmosphere and test what each observation represents.
---

# Part IV · Aerosol Observations and Remote Sensing

<a id="iv--aerosol-observations-and-remote-sensing"></a>

*From a Beam to a Column*

**[Index for this part](subject-index.md)** · [Keywords](#keywords) · [Symbols](#symbols)

Can a measurement beside the instrument tell us how much haze lies overhead?
A [nephelometer](../../measurements/nephelometers.md#theory-10.23-p1) collects light
scattered through a limited range of angles. Begin here because the same particles
can send light past one detector and into another. Review [size weighting](../../optics/population-extinction.md)
and [scattering angles](../../optics/phase-functions.md) in Part II if needed.

Local extinction gives the fractional loss from a direct beam per unit distance,
in inverse meters. Integrating it along a path gives a dimensionless optical depth.
Compare [a cavity measurement](../../measurements/cavity-extinction.md#theory-10.25.2)
with [a view of the Sun](../../measurements/sun-photometers.md#theory-10.26.1-p3).
What layer thickness would make the two consistent? Could a thinner, denser
layer give the same optical depth?

## Keywords

- **IV.1 · Where did the light go?** Compare [scattering by wet and dry particles](../../measurements/nephelometers.md#theory-10.23.2) with [absorption inferred from extinction and scattering](../../measurements/cavity-extinction.md#theory-10.25.2).
- **IV.2 · How much haze lies overhead, and at what height?** Compare [aerosol optical depth (AOD)](../../measurements/sun-photometers.md#theory-10.26.1-p3) with a [lidar profile](../../measurements/elastic-lidar.md#theory-10.27.1).
- **IV.3 · Which air does a measurement represent?** Match [surface, profile and column observations](../../measurements/column-representativeness.md#theory-10.4-p1) before testing [field closure](../../measurements/field-closure.md#theory-10.5-p1), the agreement between a prediction and an observation.

## Symbols

Read each symbol with its units and the local definition. A unit of 1 means the quantity is dimensionless.

| Symbol | Meaning | Unit | Context |
| --- | --- | --- | --- |
| $F$ | Collected fraction | 1 | Nephelometer [IV.1.1](../../measurements/nephelometers.md#theory-10.23.1-p3) |
| $m$ | Relative air mass | 1 | Sun photometer [IV.2.1](../../measurements/sun-photometers.md#theory-10.26.1-p2) |
| $S$ | Lidar ratio | sr | Elastic lidar [IV.2.2](../../measurements/elastic-lidar.md#theory-10.27.2-p1) |
| $T$ | Total delay | s | Aircraft [IV.3.1](../../measurements/mobile-profiles.md#theory-10.33.1-p22) |
| $\beta_\mathrm{ext}$ | Extinction coefficient | m⁻¹ | Sun photometer [IV.2.1](../../measurements/sun-photometers.md#theory-10.26.1-p4) |
| $\beta$ | Backscatter coefficient | km⁻¹ sr⁻¹ | Elastic lidar [IV.2.2](../../measurements/elastic-lidar.md#theory-10.27.1-p3) |
| $\beta(\theta)$ | Angular scattering coefficient | m⁻¹ sr⁻¹ | Nephelometer [IV.1.1](../../measurements/nephelometers.md#theory-10.23.1-p2) |
| $\tau$ | Instrument response time | s | Aircraft [IV.3.1](../../measurements/mobile-profiles.md#theory-10.33.1-p21) |
| $\tau$ | Total vertical optical depth | 1 | Sun photometer [IV.2.1](../../measurements/sun-photometers.md#theory-10.26.1-p2) |
| $\tau_\mathrm{aer}$ | Aerosol optical depth | 1 | Sun photometer [IV.2.1](../../measurements/sun-photometers.md#theory-10.26.1-p3) |
