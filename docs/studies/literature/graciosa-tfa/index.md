# At the estimated spray loading, matching 202 ppt of TFA from unenriched outlet spray alone would require at least 37 mg/L in seawater

![Graciosa spray tank. Complete release from the estimated unenriched outlet spray would require 37.1 mg/L of TFA in seawater, compared with 306 ng/L measured elsewhere in the Atlantic.](../../../images/graciosa-tfa/toc.svg)

Drying sea spray can release trifluoroacetic acid (TFA) into the air. Could the droplets leaving the Graciosa tank account for all the gas that [Aggarwal and colleagues](https://doi.org/10.5194/acp-26-18325-2026) measured? We used Particula to estimate how much seawater the salt in those droplets represented. Suppose the droplets started with the same TFA-to-salt ratio as the seawater and released all their acid. At the estimated spray loading, matching the [archived mean](https://doi.org/10.17043/aggarwal-2026-pfas-1) of 202 parts per trillion (ppt) by mole would then require 37.1 mg/L of TFA in the seawater.

The tank water’s TFA concentration is unknown. At 306 ng/L, a concentration measured elsewhere in the Atlantic, the outlet spray could supply only 0.00167 ppt. Allowing drops that fell back into the tank to contribute raised one prediction to 0.063 ppt. The short gas records leave the source unresolved.

## Drying raised the modeled gas fraction from 7% to 44% at pH 5

[Aggarwal et al. (2026)](https://acp.copernicus.org/articles/26/18325/2026/) investigated whether sea spray could return fluorinated acids from the ocean to the atmosphere. On Graciosa in the Azores, they used a plunging jet to generate spray from Atlantic seawater. They combined 3 L/min of air from the tank with 3 L/min of dry air and measured gaseous acids by chemical ionization mass spectrometry.

We reproduced both published equilibrium gas fractions to within half a percentage point. As relative humidity (RH) fell, we held the salt mass fixed and calculated aerosol water with Particula. We checked the water calculation against the submicron particles alone. For the gas fractions, we applied the authors’ partitioning relation to their estimated water loading for particles up to 10 µm in dry diameter.

| Quantity | Published | Reconstructed |
| --- | ---: | ---: |
| Submicron water at 45% RH, starting at 105 µg/m³ at 90% RH | 9.6 ± 0.3 µg/m³ | 9.55 µg/m³ |
| Gas fraction at 90% RH, pH 5 | 7% | 6.75% |
| Gas fraction at 45% RH, pH 5 | 44% | 44.50% |

The uncertainty in water content describes replicate scatter. The gas fractions tell us how the available TFA would divide between air and droplets. How much TFA did the spray carry in the first place?

## The estimated salt flux represents just 0.152 µL of seawater per minute

We compared the TFA passing the sampling point each minute with the amount the outlet spray could carry. To estimate the gas flux, we used all 85 corrected tank readings in [the archive](https://doi.org/10.17043/aggarwal-2026-pfas-1). They cover seven of eight reported trials. July 2 is missing. The archived median agrees with our reading of Figure 1A within 1.2 ppt, but the [upper quartile is 10.3 ppt higher](data.md) for reasons we could not resolve.

If the sampled gas represents the full mixed flow, the mean of 202.01 ppt corresponds to 5.65 ng of TFA per minute. Resampling whole days gave a central 95% range of 4.84–6.42 ng/min. This range excludes systematic calibration errors.

To estimate the supply, we inferred 888 µg of salt per m³ of air from the authors’ estimate of 370 µg/m³ of aerosol water at 45% RH. Most of that salt comes from extrapolating the size distribution beyond the measured submicron range. We assigned that loading to all 6 L/min of mixed air, doubling the estimated supply compared with using the tank flow alone.

To check the lower bound on seawater TFA, follow the salt through one minute of sampling. The 6 L of mixed air carry an estimated 5.328 µg of salt. At an assumed salinity of 35 g/L, each microliter of seawater contains 35 µg of salt. The droplets therefore represent 0.1522 µL of seawater before drying. Supplying all 5.649 ng of gas from that volume requires 37.1 ng/µL, or 37.1 mg/L, even if every TFA molecule escapes. Drying can increase the fraction that escapes, but it cannot increase the mass the droplets started with.

At [306 ng/L in seawater](https://www.umweltbundesamt.de/system/files/medien/11850/publikationen/35_2024_texte_tfa_meerwasser.pdf), even complete release would require 121,000 times as much water as the outlet spray represents.

| At 306 ng/L, assuming complete release | Original seawater equivalent (mL/min) | TFA (ng/min) |
| --- | ---: | ---: |
| Needed to match the gas mean | 18.46 | 5.65 |
| Available in unenriched outlet spray | 0.000152 | 0.0000466 |

The comparison concentration sets no upper limit on local seawater TFA. At the estimated loading, partial release at pH 5 and 45% RH raises the required concentration from 37.1 to 83.4 mg/L. Selective enrichment or another gas source would lower it.

The 37.1 mg/L minimum applies to the nominal loading and gas mean. [Varying spray loading and background together](methods.md) gave complete-release requirements of 17.8–283 mg/L across the tested assumptions.

## Limited contact time sharply reduces transfer from returning drops

The jet recirculated 1.8 L/min, far more water than the outlet spray carried. Returning drops could release TFA into the air. Outgoing droplets could then collect that acid and release it again as they dried.

At 306 ng/L in seawater, unlimited exchange time let the gas and outgoing droplets together carry the equivalent of 320 ppt after dilution. Limiting collection to the nominal 270 s that air spends in the tank cut that total to 0.212 ppt. Some of that TFA could remain dissolved all the way to the detector.

To predict the gas alone, we simulated droplet flights through the tank and followed both phases through the sampling tube. At the same 306 ng/L, even the highest prediction shown falls far below the lowest daily mean.

![Predicted gas ranges from 0.00167 ppt for complete release from outlet spray to 0.590 ppt with enhanced transfer. The seven measured daily means range from 132 to 260 ppt.](../../../images/graciosa-tfa/supply.webp)

*Green points show predictions on a logarithmic scale. The orange point marks the pooled mean and the line spans the daily means. In the transfer simulations shown, returning drops start at pH 2. Outgoing droplets switch from pH 8.1 to 2 when the tank air mixes with dry air. Smaller accommodation coefficients α slow exchange. A smaller Henry coefficient H favors gas.*

The timing of acidification changed how much gas reached the detector. With unit accommodation, the abrupt pH change gave 0.063 ppt. Earlier, gradual acidification reduced that to 0.0305 ppt. In the abrupt case, scaling the prediction to 202 ppt would require 0.981 mg/L in the source water. This extrapolation assumes that chemistry and transport stay unchanged.

One [extreme transfer assumption](methods.md) could reverse the shortfall at 306 ng/L. If every TFA molecule reaching a drop’s surface escaped irreversibly, exposing 24 mL/min of water in 100 µm drops for 0.25 s could supply the gas. The experiment establishes neither that exposure nor irreversible release.

## Continuing input and slow release give nearly identical predictions

The gas persisted longer than expected for a well-mixed tank with no further input. Each burst lasted only 110–120 s. We fitted the early readings and predicted the mean of the last three. Initial gas alone underestimated that mean in all seven bursts. Adding either a continuing source or a slowly emptying reservoir brought the predictions close to the observations.

![Gas readings over seven bursts. Predictions for continuing input and slow release nearly overlap in each shaded interval. Initial gas alone falls below all seven final means.](../../../images/graciosa-tfa/bursts.webp)

*Dots mark readings 10 s apart. The triangles, circles and crosses predict the mean of the last three readings in each shaded interval. Across seven bursts, retrospective mean absolute errors were 33.04 ppt for initial gas alone, 2.39 ppt for continuing input and 2.36 ppt for slow release.*

Knowing when the jet started could rule out some release histories. In a [separate model](timing.md), an unrefreshed bath at 306 ng/L released a constant fraction of its remaining acid each minute. Even at the most favorable rate, the gas could reach 202 ppt only within the first 234 minutes. The authors describe roughly 12-hour experiments. The archive gives no jet start times to place the bursts within those experiments.

## A tracer could identify TFA from the water even if its route remains uncertain

In a repeat experiment, measure source-water TFA and the TFA and sodium fluxes in outgoing and returning drops. At the mean gas demand, outgoing spray would need to carry at least 5.65 ng/min of TFA before release to explain the entire signal. A smaller measured flux would set a minimum contribution from other routes.

To trace the water contribution, replace 10% of the water’s TFA with isotopically labeled TFA at unchanged total concentration. Detecting the label in gas would establish a contribution from water. To test for delayed release, stop the jet after an hour and keep sweeping air. Compare the label remaining after 15 minutes with the amount expected from the decay of a matched gas standard through the same tank and inlet.

Reversible gas sorption nearly halved the chance of detecting a delay in our simulations. We assumed a 2,105 s delay before TFA reached the gas, half the signal from water, 70% recovery, 5 ppt paired scatter and no drift.

| Gas response | Excess label at 15 min | Detection probability with 24 independent pairs |
| --- | ---: | ---: |
| No additional sorption | 4.18 ppt | 97% |
| Reversible uptake and return | 2.28 ppt | 52% |

We counted a detection when the lower limit of a two-sided 95% paired confidence interval exceeded zero. Calibrate the gas response and blanks before choosing the sample count. A positive excess would support a delay somewhere along the water pathway. Locating where the acid accumulated would require measurements along its path.

## Reproducibility

[Data and downloads](data.md) · [Mass balance and transfer](methods.md) · [Burst fits and label test](timing.md) · [Budget calculation](budget.py)
