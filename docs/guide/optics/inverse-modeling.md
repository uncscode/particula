---
description: Fit bulk optical measurements to estimate refractive index, hygroscopic growth or aerosol mixing state from size spectra.
---

# Infer aerosol properties from optical measurements

A size spectrum tells you how many particles contribute at each size.
Bulk optical measurements can then constrain the refractive index,
hygroscopic growth or mixing state assumed for those particles. Several
combinations can reproduce the same extinction. Choose the parameter you
need and a second observation that responds differently to it, such as
independently measured absorption or scattering at another humidity.

## Match the size and optical measurements

Start with a common sampling window. Normalize the two instruments to
consistent gas-volume conditions, keep their sampling relative humidities
(RH), and match the modeled wavelengths to the optical channels.
`OpticalGrid` expects the number density integrated over each bin in m⁻³.
For a spectrum reported as dN/dlog₁₀D, supply its diameter edges to
`OpticalGrid.from_diameter_bins`. For weighted particles, use the
[native spectrum functions](../data-model/index.md) to recover integrated
densities on those edges.

### Convert a measured size spectrum before fitting

Use [bin averages per decade](../../theory/properties/size-distributions.md#theory-3.1.3-eq1)
for this conversion. A value sampled at the bin center can bias the result.

Suppose two adjacent diameter bins span 100–125 and 125–250 nm, each with
a reported dN/dlog₁₀D of 1,000 cm⁻³ per decade. The wider bin contains
more particles even though both ordinates are equal. Convert the instrument
units to SI, then let the grid integrate over each logarithmic bin width.

```python
import numpy as np
from particula.optics.retrieval import OpticalGrid

grid = OpticalGrid.from_diameter_bins(
    np.array([100, 125, 250]) * 1e-9,
    np.array([1000, 1000]) * 1e6,
    [550e-9],
    measure="dN_dlog10D",
)
print(grid.number_density[0] / 1e6)  # particles/cm³ in each bin
```

The two concentrations are about 96.9 and 301.0 cm⁻³. Their sum checks
the particle inventory entering the optical calculation. If the instrument
already reports integrated concentration in each bin, convert it to m⁻³
and choose `measure="bin_density"` to preserve those counts.

Determine which part of the light field each channel measures.
`OpticalObservations` can combine bulk extinction, scattering and absorption
coefficients, average them over wavelength or time, and use a full
measurement covariance. Compare total modeled scattering with a
truncation-corrected total scattering observation. A detector sampling a
limited angular range needs a response based on
[differential scattering](sphere-scattering.md#angular-scattering-and-polarization).
Include covariance when using coefficients derived from shared measurements.

## Choose what the fit should recover

For particles sized at the optical RH, `EffectiveIndexModel(grid)` fits a
single complex refractive index shared across the specified wavelengths.
To recover a dry-material index from humidified optics, provide the optical
`relative_humidity` and either prescribe `kappa` or supply bounds for fitting
it. If the sizing instrument retains water, supply `sizing_relative_humidity`.
A prescribed diameter `growth_factor` can also supply the change in radius
and water volume. The [effective-index retrieval](../../studies/validation/material-properties/optical-retrieval/infer_refractive_index.py)
shows how adding humidified channels helps distinguish dry index from water uptake.

If the question is how species are distributed among particles, use
`MixingStateModel`. Each candidate assigns the same dry count and species
inventory to equally sized dry spheres within a bin, then evaluates growth
for each subpopulation. Specify dry species volume fractions, indices and
hygroscopicities. Fit one internal-mixing number fraction across sizes or
two fractions separated by a dry-diameter cutoff.

### Convert a chemical sample to dry volume fractions

In the [mixing-state retrieval](../../studies/validation/material-properties/optical-mixing-state/infer_mixing_state.py),
the absorbing material accounts for 25.9% of dry mass but only 22.8% of
dry volume. To reproduce the inputs to `MixingStateModel`, pair the two
mass concentrations with their material densities in the same order.

| Dry material | Mass per m³ of air (kg) | Material density (kg/m³) | Volume per m³ of air (m³) |
| --- | ---: | ---: | ---: |
| Absorbing | 2.2 × 10⁻⁹ | 1,740 | 1.264 × 10⁻¹² |
| Hygroscopic | 6.3 × 10⁻⁹ | 1,470 | 4.286 × 10⁻¹² |

`dry_volume_fractions` from `particula.optics.retrieval` divides each
mass concentration by its density and normalizes the resulting volumes
to give approximately `[0.228, 0.772]`. The example first assigns this
composition to every dry size bin. A bulk sample alone cannot tell you
whether smaller particles contain more of the absorber. Check how
[reassigning material by size](../../studies/validation/material-properties/optical-integration.md#which-mixing-fractions-can-the-measurements-resolve)
affects the fitted fractions.

## Check what the observations resolve

Run `fit_optical` with explicit bounds and multiple starting points. For
a Warp adjoint, select `device="cuda:0"` on the model. The adjoint computes
float64 gradients through both the optical and humidity calculations. For
a smooth closed-condensation time series, `condensation_optics` supplies
the optical trajectory adjoint. [Initial-radius retrieval from a time series](../../studies/validation/condensation/optical-trajectory/infer_optical_trajectory.py)

Inspect the local sensitivities and use `profile_optical` to see how far a
parameter can vary while the others adjust. The resulting interval depends
on the size distribution, bounds and assumed measurement errors. Test the
fitted model against a wavelength or humidity you held out. In the measured
Prague-Suchdol example, the model overpredicts held-out 700 nm scattering
in one sampling window and underpredicts it in another. A good fit at the
input wavelengths can therefore coexist with error at a new wavelength.
[Measured fits and their held-out comparisons](../../studies/validation/material-properties/optical-integration.md)

## Differentiate a fixed statistical quadrature

Use `get_observation_nodes` from
`particula.particles.statistical_observations` to obtain detached wet
spheres. For each fixed box and wavelength, pass radii, absolute complex
indices and `nodes.population / nodes.volume[:, None]` as the number density
weights to `BulkOpticsAdjoint`. Use contiguous Warp arrays of shape
(group, node), with float64 radii (m) and weights (m⁻³) and vec2d indices
(n, k). Provide one wavelength per group and repeat each box for each
wavelength. At fixed radii and indices the derivative
of extinction with respect to a node's number density equals its extinction
cross section.

This derivative covers the smooth homogeneous optical calculation. It
does not propagate through the CPU node conversion, initial fit, sorting,
regrouping, discrete particle events or CCN threshold decisions. Repeat
the forward calculation to evaluate changes that alter those choices.
