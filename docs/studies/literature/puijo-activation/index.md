# Matching cloud visibility and droplet number can mask size-dependent activation errors at Puijo

![Puijo observation tower in cloud, with twin aerosol inlets above the roof. The observed and sulfate-rich fitted median optical ranges were 119.5 and 120.8 m. High-growth activation rose by 8 percentage points between 120 and 150 nm in the observations, by zero in the sulfate-rich fit and by 5.5 in the glycol-rich fit. The central 95% range for the last rise was 2.9–7.9 points in paired 10-minute block resamples.](../../../images/puijo-activation/puijo-toc.svg)

A cloud model can match visibility and droplet number while missing which particles activated. At Puijo, Finland, Väisänen and colleagues estimated that 69% of the more hygroscopic particles at 120 nm and 77% at 150 nm formed droplets on 11 October 2014. We used Particula to follow the measured aerosol size distribution through a range of possible ascents and fitted the amount of drier air mixed into the cloud. A sulfate-rich scenario came within 2 m of the observed median optical range and 2 droplets cm⁻³ of the published count. It gave 73.3% activation at both sizes. A glycol-rich scenario with two ascent histories recovered 5.5 of the observed eight percentage points, but its count was 15% low. The central 95% of modeled rises span 2.9–7.9 points when we resample the fitted cloud in ten-minute blocks. The published measurements give a single estimate for each group, so the precision of the observed rise remains uncertain.

## At the same dry size, particles that took up more water formed droplets more often

Väisänen et al. wanted to know how much aerosol composition could change droplet number even if particle sizes and abundance stayed the same. They measured how much each dry particle diameter increased at 90% relative humidity. A growth factor of 1.25 or more placed a particle in the high-growth group. Two inlets above the roof of Puijo observation tower sampled the cloud. One collected aerosol including dried droplet residues. The other excluded droplets. The difference between the alternating samples gave an estimate of the fraction that had activated. [Rooftop sampling setup](https://doi.org/10.5194/acp-14-6021-2014) · [Väisänen et al. (2016), methods and Table 1](https://doi.org/10.5194/acp-16-10385-2016)

Across four October clouds, 57–70% of the high-growth particles at 120 nm activated, compared with 0–4% of the low-growth particles. Among high-growth particles, activation rose from 120 to 150 nm on all four dates, by 23, 8, 19 and 13 percentage points on 8, 11, 13 and 20 October. The authors linked this rise to the weaker curvature effect on larger droplets and a small increase in hygroscopicity.

The authors then calculated what would happen if all particles acquired the properties of the high-growth group. They held the peak supersaturation, the maximum excess of water vapor above saturation, fixed for each cloud hour. From their 26 plotted hours we recovered a median increase in droplet number of 15.5% and a maximum of 67.4%. [Published Figure 5](https://acp.copernicus.org/articles/16/10385/2016/acp-16-10385-2016.pdf#page=10)

## Competition for water left 61–70% of the simulated droplet gain

The additional droplets consumed water vapor that other particles needed to activate. To measure that feedback, we first checked how well we could reconstruct the original cloud. The published hourly points have no timestamps, so we used the four events in Table 1 and the archived dry particle spectra. On 11 October, using just two mean growth factors per size at a fitted peak supersaturation gave 92 droplets cm⁻³ against the published 135. The cloud had to be better represented before we could interpret a change in droplet number. [Puijo aerosol and weather archive](https://doi.org/10.5281/zenodo.13358529)

We simulated parcels rising 100 m at different speeds and combined them to represent the air sampled at the tower. Only 11 October met all three checks in the central calculation. We required the droplet count to agree within 15% and the activated fraction within five percentage points for each of the four size and growth combinations and each of eight dry-size bins. Competition reduced the gain from 66–84 to 42–58 droplets cm⁻³ across those mixtures. The left panel shows how closely the baseline followed the inlet measurements. The right compares the extra droplets formed after giving all particles high-growth properties, first by replaying the original vapor history and then by letting the particles draw on that vapor together.

![The 11 October activation curve follows the archived inlet difference. Competition for vapor reduces the droplet gain, with losses among particles already in the high-growth group.](../../../images/puijo-activation/october11.webp)

*Lines at left use one or two growth factors per group. Bars at right span acceptable mixtures of ascent speeds. The last two bars separate particles by their original growth group.*

Within each mixture, the net gain with water competition was 61–70% of the gain with the original vapor history. Even particles whose properties stayed fixed lost 9–14 droplets cm⁻³ as peak supersaturation fell. The size of this feedback depends on the cloud histories consistent with the inlet observations. The next question was whether the cloud’s visibility could narrow the range of plausible histories. [Four-event reconstruction and water budget](water.md)

## The simulated cloud blocked too much light for most of the event

Optical range tells us about the combined area of droplets in the light path. Many small droplets can block as much light as fewer large ones. To use that constraint, we returned to the original aerosol and reconstructed the approach to the hilltop tower for each of 92 minutes. We used the tower wind and terrain to estimate air motion, and a ceilometer about 2 km away to estimate cloud depth. The two paths included or omitted an assumed background ascent of 0.15 m s⁻¹. Vertical velocity along the approach remains unknown.

We tested particles containing ammonium sulfate, a soluble organic surrogate called pentaethylene glycol, and material that takes up no water. The AIOMFAC model describes how the dissolved material changes water activity. At 120 nm, high-growth particles containing either 11% or 45% ammonium sulfate by dry volume could both grow to 1.41 times their dry diameter at 90% relative humidity. Their predicted critical supersaturations were 0.253% and 0.186%, respectively, so size-selected activation could help distinguish mixtures that agreed below saturation. [Chemical composition and activation thresholds](chemistry.md)

Both chemical endpoints and both ascent histories produced median optical ranges of only 50–60 m, against 119.5 m measured. The tower range exceeded the simulations in 83–85 of 92 minutes. The discrepancy persisted when we resampled consecutive minutes and allowed a common ±10% calibration shift. Reducing the particle supply came close to the droplet count but left the range too short. A shallower cloud reproduced the median range but produced too many droplets. [Optical measurements, power and sensitivity tests](visibility.md)

| 11 October comparison | Median optical range | Activated number |
| --- | ---: | ---: |
| Tower and published inlet estimate | 119.5 m | 135 cm⁻³ |
| Sulfate-rich model with 70% of the measured aerosol supply | 55 m | 136 cm⁻³ |
| Sulfate-rich model with a constant 34.6 m of in-cloud ascent | 121 m | 214 cm⁻³ |

*Simulated counts use the parcel volume at arrival. The first case keeps the original ascent. The second keeps the measured aerosol supply.*

## Matching each size within five points can miss the entire eight-point rise

Mixing drier air into the cloud let droplets shrink, reducing their optical area while many survived. We assigned the nearby cloud-base measurement at the time the modeled air passed closest to the ceilometer. For each composition we then adjusted mixing using the minute-by-minute optical record. We assumed that incoming air had 90% relative humidity and carried the original dry aerosol abundance. For the event as a whole we required the median range to agree within 10%, the count within 15%, and each activation fraction within five percentage points. We then asked how many individual minutes matched the measured range to within 10%, setting a target of 74 out of 92.

A shared mixing law based on cloud depth and time in cloud matched at most 52 of 92 minute ranges within 10% while meeting the event criteria. Allowing mixing to vary with each measured range improved agreement on those same minutes. For the reference ascent with background lift, we selected the fits matching the most minutes, 92 for sulfate and 91 for glycol. For two histories we minimized the largest error across the four activation fractions. The selected glycol-rich fit matched 75 minutes.

Both single-history fits passed the separate high-growth checks while missing the entire rise with size. Read across each row and subtract activation at 120 nm from activation at 150 nm. Then compare that rise with the eight percentage points observed at the inlets. [Ascent, cloud-base timing and entrainment](ascent.md)

| 11 October | Median range | Droplets cm⁻³ | High growth, 120 nm | High growth, 150 nm |
| --- | ---: | ---: | ---: | ---: |
| Observed | 119.5 m | 135 | 69% | 77% |
| Sulfate-rich, one history | 120.8 m | 133.7 | 73.3% | 73.3% |
| Glycol-rich, one history | 124.2 m | 114.9 | 73.9% | 73.9% |
| Glycol-rich, two histories | 110.5 m | 114.8 | 71.1% | 76.6% |

The sulfate-rich fit overshot the 120 nm estimate by 4.3 points and undershot the 150 nm estimate by 3.7 points. The mean signed error is just +0.3 points. Subtracting the 120 nm error from the 150 nm error exposes the full eight-point shortfall. The two-history glycol fit missed the rise by only 2.5 points, with errors of +2.1 and −0.4 points at the two sizes.

The two-history fit assigned 12.5% of the sampled air to terrain-driven ascent alone and the rest to ascent with the background motion. We refitted mixing when adding the second history, so the change in activation reflects both adjustments. The droplet count barely met our 15% tolerance. Tightening that tolerance to 10% increased the smallest achievable worst error across the four activation fractions from 2.1 to 4.0 percentage points. The fit depends on how much weight we give the count and how freely we let ascent and mixing vary.

## Pairing the sizes reveals what the separate uncertainty ranges hide

The sulfate-rich fit varied substantially over time, yet the two high-growth fractions moved together in every modeled minute. We resampled the same minutes for both sizes, keeping consecutive 10-minute blocks together to preserve short-term changes in the cloud. On the left, each sulfate-rich high-growth range contains its corresponding observation. On the right, subtracting the 120 nm fraction from the 150 nm fraction within each resample gives zero every time.

![The four modeled activation fractions span the individual field estimates. The paired rise is zero for sulfate and 5.5 points for the two-history glycol fit, compared with eight points observed.](../../../images/puijo-activation/activation_ranges.webp)

*Open diamonds show event estimates. Colored symbols show the fitted means. Bars span the central 95% of 40,000 resampled event means for each fixed scenario.*

The glycol-rich two-history rise spanned 2.9–7.9 points with 10-minute blocks and 1.8–8.7 with 30-minute blocks. The latter includes the published rise. These ranges reflect how much of each cloud regime the simulation samples. The alternating inlets yield one published estimate per group and size for the event. Without the uncertainty shared by those estimates, we cannot tell how precisely the field data resolve the eight-point rise. [Paired resampling and particle variability](variability.md)

## The next test is whether the rise survives the inlet switching cycle

The optical range and droplet count constrain how much droplet area the cloud carried and how many particles supplied it. To evaluate which particles activated, compare the rise across dry sizes directly. Allowing incoming humidity of 90% or 92% and adjustable mixing, all seven tested compositions could meet the separate optical, count and activation tolerances. The better size contrast in one glycol-rich scenario therefore leaves the actual aerosol composition open.

The effect of inlet switching could be tested by reanalyzing the original time-resolved growth distributions. For each droplet-free sample, the rise in activation from 120 to 150 nm could be calculated twice, first using the preceding total-air sample and then the following one.

The growth instrument switched inlets every 24 minutes, leaving few independent comparisons in the 92-minute cloud. The authors also noted that low particle counts could increase uncertainty on 11 October. Repeating the comparison across all four dates would show how sensitive the rise is to the sampling sequence. A positive rise that persists across alignments and excludes zero under the sampling uncertainty would challenge the equal-activation fits. If the rise depends strongly on alignment, changes in the sampled air could explain part of the contrast.

## Data and methods

[Original paper and supplement](https://acp.copernicus.org/articles/16/10385/2016/) · [Station data](https://doi.org/10.5281/zenodo.13358529) · [Model inputs, saved results and reproduction](replay.md)
