# At Mount Helmos, one nucleus per drop still leaves the activation midpoint above the modeled peak

![At 05:29 UTC on Mount Helmos, reaching half activation at the predicted peak would require 151.05 extra nuclei per cm³. The probe estimate accounts for only 81.36 per cm³.](../../../images/helmos-activation/toc.svg)

How much can a cloud sampler miss when large droplets fail to enter its inlet? At Mount Helmos in Greece, [Foskinis and colleagues](https://doi.org/10.5194/acp-24-9827-2024) used aerosol from a lower station to predict how many cloud droplets formed at the summit. We examined six intervals when the summit probe’s estimate fell within 25% of that prediction. At the predicted peak supersaturation, fewer than half the cloud condensation nuclei in the fitted population would activate, even if we restored one readily activated nucleus per droplet. The shortfall ranged from 30 to 116 nuclei/cm³ at the reported concentrations. Three shortfalls disappeared when we combined a hypothetical air-volume conversion with a smaller estimate of the total population and a higher droplet estimate. Two Particula reconstructions of the 05:29 UTC interval on 22 November 2021 gave similar activation midpoints despite mean cloud peaks of 0.47% and 0.26%. A midpoint alone leaves the cloud peak uncertain.

## The lower-station model matched droplet counts and midpoints at different times

As rising air cools, water vapor can exceed saturation. The largest percentage excess during an ascent is the peak supersaturation. For a given aerosol population, a higher peak allows more particles to grow into cloud droplets. As the droplets grow, they consume vapor and limit the peak.

During the 2021 CALISHTO campaign, a summit optical probe measured liquid water and effective radius, from which the authors estimated droplet number. A separate counter exposed sampled particles to increasing supersaturation. Its activation midpoint is the supersaturation at which the fitted count reaches half its upper limit. The midpoint depends on which particles reach the counter. The cloud itself may never reach that midpoint.

The summit inlet can miss large drops and the readily activated particles they carry. [Foskinis et al.](https://acp.copernicus.org/articles/24/9827/2024/#section3) found that using summit aerosol in their model could then underestimate droplet number, especially at low black carbon concentrations. Aerosol from Vathia Lakka, about 500 m lower, sometimes gave a closer estimate. Did the same calculation also predict a peak close to the counter midpoint?

We paired the authors’ [Figure 6 and 7 results](https://doi.org/10.16904/envidat.537) by exact time. Of 163 pairs, 75 were complete and 65 fell within the plotting range. We counted a match when the probe estimate or counter midpoint fell between 75% and 125% of its corresponding prediction. The bands describe agreement without assigning a statistical confidence level.

**With lower-station aerosol, none of the 65 records matched both quantities.** Each column counts records that met the stated criterion.

| Aerosol supplied to the published model | Droplet matches | Midpoint within band of peak | Both |
|---|---:|---:|---:|
| Lower station | 24 | 13 | 0 |
| Summit | 15 | 25 | 4 |

Including all 75 complete pairs still gives zero joint matches for the lower station. The choice of denominator matters. Defining the bands as ±25% of the probe estimate and counter midpoint instead gives two joint matches among the 65.

## At 05:29, reaching half activation would take nearly two nuclei per drop

Consider the 72 minutes starting at 05:29:30 UTC on 22 November 2021. The lower-station calculation predicted 73.93 droplets/cm³, close to the probe estimate of 81.36/cm³. Yet its predicted peak of 0.311% was less than half the mean of the two fitted counter midpoints, 0.715%. Averaging the two [Figure 4d response curves](https://doi.org/10.16904/envidat.537) first gives a midpoint of 0.709%. We used that mean curve to test whether inlet losses could account for the difference.

At the predicted peak, the mean curve gives 4.14 active particles/cm³ out of a fitted upper limit of 159.33/cm³. To give inlet loss its greatest possible effect, assume every drop missed the inlet and carried one nucleus that would activate by the predicted peak. Restoring one such nucleus raises both the active count and the total by one.

Even under that assumption, only **35.5%** would activate. Adding 81.36 nuclei/cm³ gives 85.50 active nuclei/cm³ out of 240.69 total. Half the restored total is about 120.35/cm³. Why would we still need 69.69 more nuclei/cm³ when the active count looks only about 35/cm³ too low?

Adding two active nuclei raises the halfway mark by one nucleus. Each pair therefore closes the gap by one. Using the [full calculation](methods.md#each-missing-nucleus-increases-both-the-active-count-and-the-total), reaching half takes 151.05 extra nuclei/cm³ in all, or 69.69 beyond the one per drop already restored. With one per drop, the lowest possible restored midpoint is 0.564%.

A shortfall also occurred in five other [intervals with complete counter fits and matching droplet predictions](methods.md#six-windows-link-the-probe-and-counter-to-the-same-cloud-interval). In each row, the diamond marks the minimum count required. The circle marks how many nuclei the retrieved droplets could supply.

![For all six windows on 22 and 23 November, the minimum count of missing nuclei exceeds the retrieved droplet count by 30.4 to 116.3 per cm³.](../../../images/helmos-activation/bound.webp)

*Labels give the additional nuclei needed per cm³ beyond one per drop. Five windows fall on a single morning, and adjacent windows share counter fits.*

## The assumed air volume and upper count can change the answer

The [CCN-100 operator manual, pp. 102–103](https://d3pcsg2wjq9izr.cloudfront.net/files/43294/download/649846/1-3.pdf#page=102) defines concentration as the number of droplets counted per cubic centimeter of air sampled by the counter. The [Helmos archive](https://doi.org/10.16904/envidat.537) gives the fitted concentrations in cm⁻³ without specifying whether the researchers adjusted them to outdoor or standard conditions. We use the reported values and test separately what would change if they referred to standard air.

We then replaced the extrapolated upper limit with the fitted count at the highest nominal setting, 1% supersaturation. Finally, we raised the droplet estimate by 15.8%, using the probe’s hourly uncertainty as a sensitivity test.

**Changing the air volume alone leaves all six windows short.** Each row adds one assumption to the row above.

| Assumptions applied in sequence | Windows short, out of six | 05:29 shortfall, cm⁻³ |
|---|---:|---:|
| Reported concentrations and fitted plateau | 6 | 69.69 |
| Convert counter from hypothetical standard to ambient volume | 6 | 31.16 |
| Also use the fitted response at 1% | 4 | 9.39 |
| Also increase retrieved drops by 15.8% | 3 | −3.47 |

A negative shortfall means the drops could supply enough nuclei. These [sensitivity tests](methods.md#the-counter-uses-the-volume-of-its-sample-flow) ask whether the restored midpoint could coincide with the predicted peak. The actual cloud peak remains unmeasured.

## Similar midpoints can accompany different cloud peaks

Could two clouds produce similar counter midpoints yet respond differently to changes in aerosol or ascent speed? We used Particula to grow droplets in rising air with a finite supply of water vapor. We started with the summit size distribution and added particles to represent those the inlet might have missed. After growth, we excluded drops at least 10 µm across from the simulated inlet and calculated the activation spectrum of the remaining particles. We repeated each ascent with 10% more particles, then separately with 10% faster ascent.

At 05:29, both reconstructions started at 99% relative humidity and rose 180 m with a common hygroscopicity parameter κ of 0.27. With stronger updrafts we added 41 particles/cm³ centered at a dry diameter of 115 nm. With weaker updrafts we added 81 particles/cm³ centered at 180 nm.

**Increasing particle number produced a larger droplet gain than increasing ascent speed in both cases.** The difference was larger at 180 nm. Each simulated peak is the mean of 33 individual peaks. We fitted the midpoint to the mean counter response across those updrafts. The last two columns give changes in drops/cm³.

| Case | Drops/cm³ | Mean peak | Activation midpoint | 10% more particles | 10% faster ascent |
|---|---:|---:|---:|---:|---:|
| Probe and averaged counter curve | 81.36 | Unknown | 0.709% | — | — |
| 115 nm addition | 71.84 | 0.471% | 0.729% | +4.80 | +3.79 |
| 180 nm addition | 80.81 | 0.263% | 0.693% | +6.80 | +1.82 |

Two uncertainties limit the comparison. First, the 115 nm case falls within 10% of the probe’s 8.77 µm effective radius when we estimate the pooled radius from liquid water across updrafts (9.60 µm). Averaging individual radii gives 9.95 µm, outside that band. Both averages pass for the 180 nm case. We compared the probe estimate with simulated drops at least 3 µm across. The original liquid water record was unavailable to check the conversion to droplet number.

Second, the two cases require about 7 and 47 more particles/cm³, respectively, than the lower station recorded. Summit winds pointed toward that station, so its air may already have passed through cloud. We lack a measurement of the population entering the cloud.

To separate the effects of particle size, number and updraft speed, we tested all [eight combinations at a common ascent of 155 m](methods.md#slower-ascent-and-more-particles-have-opposite-effects-on-droplet-number). Weaker ascent reduced droplet number by 21.9/cm³ on average. Doubling the added population raised it by 25.8/cm³. Both changes lowered the peak. Their opposing effects on droplet number help explain how similar counts can accompany different peaks.

## At 04:17, changing particle size reverses a small difference in response

Would particle number still have the larger effect if we changed only the size of the added particles? In the earlier 04:17 window on 22 November, the probe gave 63.59 drops/cm³ and the mean fitted midpoint was 0.716%. We kept the number of added particles at 47.69/cm³ and held κ, the updraft distribution and the 155 m ascent fixed. Changing only the dry size distribution reversed which perturbation produced more drops.

**Faster ascent added more drops at 75 nm, while extra particles added more at 180 nm.** The two simulated counter midpoints differ by less than 0.007 percentage points.

| Added mode center | Drops/cm³ | Fitted midpoint | Mean peak | Gain from 10% more particles | Gain from 10% faster ascent |
|---|---:|---:|---:|---:|---:|
| 75 nm | 66.32 | 0.717% | 0.505% | 3.80/cm³ | 4.24/cm³ |
| 180 nm | 69.58 | 0.723% | 0.424% | 4.60/cm³ | 3.47/cm³ |

The ordering [persisted on a finer grid](methods.md#the-smaller-response-difference-survives-refinement), but the smaller advantage was only 0.44 drops/cm³. Both cases require 38.92 particles/cm³ more than the lower station recorded. They illustrate how the response can change without establishing a switch in the real cloud.

## A counter reading at 0.6% could distinguish the 05:29 cases

The two 180 m simulations for 05:29 differ by 29.3 nuclei/cm³ at the 0.6% counter setting. The 115 nm case gives 42.9/cm³ and the 180 nm case gives 72.2/cm³. The mean of the two archived fits, 48.6/cm³, lies closer to the first. At 1%, the mean fitted count of 130.1/cm³ lies closer to the 180 nm prediction. These fits helped select the cases through their midpoints, so agreement across the scan is a consistency check.

![The 05:29 simulated activation spectra separate near 0.6% supersaturation. The 115 nm curve lies closer to the mean fitted response there and the 180 nm curve comes closer at 1%.](../../../images/helmos-activation/scan.webp)

*The shaded band spans the two fitted responses, from 38.6 to 58.7 nuclei/cm³ at 0.6%. Points show the nominal settings, with lines to guide the eye. The simulated counter assumes equilibrium activation. Residence time and optical detection could change the counts.*

At 04:17, the 75 and 180 nm additions predict 48.59 and 48.53 nuclei/cm³ at 0.6%, above the mean fitted 37.8/cm³. With less than 0.1/cm³ between predictions, a size measurement would help distinguish them.

At 05:29, equal error bands narrower than ±14.6/cm³ on each prediction would keep the two predictions separate at 0.6%. The next test is to recover the original counts and sample flows at 0.6% and 1% and compare them with the concentrations used in the fits. Processing records could resolve the air volume question. A simultaneous upstream size distribution could test whether the extra 47 particles/cm³ in the second case were available.

## Reproduce the comparison

[Check the six-window calculation](bound.py) · [Measurement and simulation methods](methods.md) · [Download the data, redraw the figures and rerun the calculations](data.md)
