# Cloud-base timing explains part of the late visibility change at Puijo

Matching the nearby cloud-base report to the passing air changed the inferred depth for only 13 of the 92 arrivals on 11 October. The biggest effect came in the final two minutes, when the choice of clock changed the inferred cloud depth from 9 to 39 m. The deeper cloud allowed longer droplet growth and brought the predicted visibility much closer to the tower record. How much dry air entered the cloud still depends on which path we assume.

[Main analysis](index.md) · [Optical discrepancy](visibility.md) · [Paired activation ranges](variability.md)

## The ceiling constrains cloud depth while ascent remains uncertain

The Puijo inlet sits at 306 m above sea level. The Savilahti ceilometer, about 2 km southwest, measured the first cloud base above its own ground at 87 m elevation. We subtracted the station elevation and reported cloud-base height from the inlet elevation to estimate the thickness of cloud below the sampler. Savilahti reported a rise in base height from 60 to 210 m. Kuopio Airport, about 13 km northeast of Puijo, reported a base near 61 m throughout the last hour. The stations sampled different columns of air. [FMI station descriptions](https://en.ilmatieteenlaitos.fi/kuopio-measurement-stations)

The hill can lift the air enough to activate additional particles. We used tower wind to trace the last 2.5 km of the approach backward in one-second steps and terrain to estimate vertical displacement. Our reference adds a background ascent of 0.15 m s⁻¹. The second history omits that addition over the local approach. At 975 hPa, hourly ERA5 vertical motion equivalent to 0.005–0.011 m s⁻¹ let us trace only 42 arrivals back to the prescribed starting humidity. The larger background speed is a scenario. [Romakkaniemi et al. on hill-induced activation](https://doi.org/10.5194/acp-17-7955-2017) · [ERA5 pressure levels](https://doi.org/10.24381/cds.bd0915c6)

Kuopio Doppler lidar 53 operated during the campaign. We could not retrieve velocity profiles with timing, beam pointing and quality flags for this event. The public Cloudnet search returned no Savilahti files for the event day and 12 processed records on the same date in 2020. Later Puijo work used autumn 2020 Doppler observations. The flight time and ascent speed of each 2014 parcel remain uncertain. [Manninen et al., Table 2](https://doi.org/10.5194/amt-9-817-2016) · [Virtanen et al. on droplet susceptibility](https://doi.org/10.1038/s41561-025-01662-y)

## Moving the clock reduced the largest late errors

We held the sulfate composition and depth-dependent mixing law fixed. First we used the ceiling report nearest tower arrival. Then we used the report nearest the air’s closest approach to Savilahti and reran growth from 99% relative humidity. Even at closest approach the median horizontal separation was 1.76 km. The two late predictions show the sensitivity to a single ten-minute reporting interval.

| Arrival, UTC | Tower range | Modeled range using arrival-time ceiling | Modeled range using closest-pass ceiling |
| --- | ---: | ---: | ---: |
| 19:55 | 107 m | 423 m | 159 m |
| 19:56 | 127 m | 422 m | 160 m |

The 19:55 UTC arrival falls halfway between the 19:50 and 20:00 ceiling reports. In the [study archive](replay.md), look up station minute `21:55` on the `reference` path in `ceiling-fit/lagged/histories.csv`. The air passed closest at 19:53:49 UTC, so the calculation used the 19:50 report. Its base was 180 m above the station, leaving 306 − 87 − 180 = 39 m of cloud below the inlet. For that same minute, `gap/forward/baseline.csv` records an arrival depth of 9 m. This corresponds to the later report, with a base 210 m above the station.

Across the 13 affected minutes, median absolute error fell from 21.2 to 18.2 m. The other 79 predictions were unchanged to the saved precision. These runs already include mixing. The larger late errors in the [original optical comparison](visibility.md) precede that adjustment.

## Flexible mixing made all seven chemical mixtures plausible by the individual criteria

Entrainment brings environmental air into a cloud. In the calculation we mixed at arrival, conserving total water and moist enthalpy at fixed pressure. Surviving droplets lost the same amount of squared radius as they evaporated. We assumed the incoming clear air carried the original dry particle abundance per kilogram of dry air, with those particles still unactivated. The fit represents accumulated mixing and omits repeated activation during that process.

We varied ammonium sulfate from 11.25% to 100% of soluble dry volume, with glycol supplying the balance. Each dry size and growth group had its own inert fraction to match the 90% humidity observation. For each mixture we first allowed entrainment to follow a common power law in cloud depth and time in cloud. We then allowed each minute’s entrainment to move toward the value inferred from its optical range. We evaluated activation directly across this grid because crossing the inlet size threshold changes the counted population abruptly.

A shared law could fit the event averages while missing almost half the individual ranges. With local adjustments all seven mixtures met the event criteria and at least 74 of 92 minute ranges within 10% on the reference path, allowing 90% or 92% relative humidity in the incoming air. The terrain-only path gave no such single-history fit. The middle panel shows how a modest mixing adjustment follows more of the measured fluctuations.

![Savilahti and airport cloud bases diverge late. The minute-adjusted sulfate fit follows tower range more closely than the shared law. The bottom panel compares four activated fractions.](../../../images/puijo-activation/joint_fit.webp)

*Top, cloud base above each station. Middle, the gray band spans ±10% of the measured range. Bottom, the sulfate example uses the smallest mixing adjustment meeting the minute criterion. It matches 74 minutes. The glycol-rich example combines two histories.*

The strongest optical match used almost the full adjustment derived separately from every measured minute. The first two rows below show how far the sulfate case had already gone with fewer adjustments. All rows use the reference ascent, closest-approach timing and 90% incoming relative humidity. The observed median was 119.5 m and the inlet estimate was 135 cm⁻³.

| Sulfate mixing model | Minutes within 10% | Median range | Activated number |
| --- | ---: | ---: | ---: |
| Shared depth and time law | 51/92 | 123.8 m | 133.1 cm⁻³ |
| Smallest adjustment meeting the minute criterion | 74/92 | 122.0 m | 133.5 cm⁻³ |
| Most minute matches under the event criteria | 92/92 | 120.8 m | 133.7 cm⁻³ |

The last row required a median entrained fraction of 31.3% of final dry-air mass. These are fitted ranges. As a transfer check with the original arrival clock, we calibrated on alternating ceiling intervals and one diameter. Only 24 of 42 omitted minutes met the optical tolerance, with a worst omitted-size error of 17.5 percentage points. Reversing the intervals and sizes gave 15 of 50 and 5.2 points.

## Combining histories recovered more of the size contrast at a cost in droplet number

We also allowed the sampler to receive air from both modeled ascents. We combined extinction and counts per unit dry-air mass before converting to a range and concentration. Across seven mixtures we minimized the largest error among four group fractions under the optical and count constraints. The glycol-rich example assigned 87.5% of the exposure to the reference and 12.5% to terrain alone. Its fitted median entrained fraction was 27.6%. These weights describe a possible mixture of air at the inlet.

The rise in high-growth activation reached 5.5 percentage points while the count fell to 114.78 cm⁻³, just above the 114.75 cutoff. With a tighter 10% count allowance, the best achievable worst fraction error rose from 2.1 to 4.0 points. The two-history sulfate example at 90% humidity still gave equal activation at both sizes. The result depends jointly on composition, ascent, mixing and how tightly we constrain droplet number. [Comparison of the fitted populations](index.md) · [Fit tables and inputs](replay.md)

A recovered Doppler profile upstream of Puijo before and during 18:25–19:56 UTC could test whether both types of ascent were plausible. A simultaneous droplet spectrum or liquid water measurement would test the inferred evaporation independently of the optical range.
