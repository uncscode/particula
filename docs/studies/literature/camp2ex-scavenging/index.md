# When strong cloud scavenging leaves a weak aerosol signature

![With 70% of activated droplets removed, the simulated loss gap fell from 58 percentage points at 0.4 m/s and 25% soluble volume to 12 at 1.5 m/s and 75%.](../../../images/camp2ex-scavenging/toc.svg)

A cloud can remove more particles overall while leaving less evidence that it preferentially removed large ones. [Xiao et al.](https://doi.org/10.1029/2026JD047330) inferred greater removal of large particles in a tropical cloud. We used Particula to ask when an aircraft could detect such a preference. In each simulated cloud we removed 70% of the droplets that formed. With slow ascent and little soluble material, the fraction of large particles lost exceeded that of small particles by 58 percentage points. With faster ascent and more soluble material, most small particles also formed droplets. The gap narrowed to 12 points. As the gap narrowed, the fraction of virtual flights in which a test detected preferential removal fell from 99% to 66%. The test used particle sizes and dry volume. In the aircraft data, uncertainty about which air entered the cloud limits what we can infer from the sizes that remained.

## Xiao and colleagues inferred greater removal above 100 nm

Rain can carry away the particles that seed droplets in later clouds. On 25 September 2019 the [CAMP²Ex aircraft campaign](https://doi.org/10.5067/SUBORBITAL/CAMP2EX2018/DATA001) sampled a precipitating tropical cumulus cloud. Surrounding air had mixed into the outflow. Xiao and colleagues used the estimated dilution to infer the fraction of particles the cloud removed. Of two raindrop size distributions they tested in large-eddy simulations, the gamma distribution came closer to both aircraft estimates.

| Fraction removed by number | 50–100 nm dry diameter | 100–600 nm dry diameter |
| --- | ---: | ---: |
| Aircraft inference, mean ± one standard deviation | 53 ± 9% | 79 ± 5% |
| Authors’ gamma simulation | 57% | 83% |
| Authors’ exponential simulation | 78% | 92% |

We recovered all four dilution fits in the [authors’ Figure 4 archive](https://doi.org/10.5281/zenodo.19616059) to rounding precision. The Figure 7 simulation means depended on which hours we included. For the small and large particles, the gamma simulation gave 56.6% and 82.7% for hours 9–11. The exponential simulation gave 77.7% and 91.7% across all stored hours. No single time selection we tested recovered all four means within half a percentage point. We lacked the full journal methods, so we report the published means in the table.

## When small particles activated too, the difference in removal narrowed

A particle activates when it takes up enough water to grow into a cloud droplet. For each combination of ascent speed and soluble volume fraction, we simulated separate 300 m ascents for particles from eight sampled altitude bands. We counted droplets at least 3 µm in wet diameter at the end of each ascent as activated. We prescribed a 70% chance of removal for each activated droplet without simulating rain formation.

Faster ascent and more soluble material together narrowed the gap in the fraction activated. At 0.4 m/s and 25% soluble volume, just 8% of small particles activated, alongside 91% of large particles. At 1.5 m/s and 75% soluble volume, 83% of small particles and all large ones activated. The [worked example](analysis.py) multiplies each activation fraction by 0.70 to obtain the fraction lost from each size class. The first and last pairs of bars show how much more the loss changed for small particles.

![The small-particle loss rises from about 6% to 58% between the slow, less soluble and fast, more soluble cases. Large-particle loss rises from 64% to 70%.](../../../images/camp2ex-scavenging/activation.webp)

*The left bar in each pair shows small particles and the right bar shows large ones. We used whole instrument channels, roughly 51–103 and 103–485 nm dry diameter, so the limits differ from Xiao and colleagues’ bands. We combined the eight source populations using the same air fractions in all four cases.*

## A virtual aircraft missed a third of the cases with the smallest gap

Could an observer identify preferential removal from the size distribution alone? We paired each virtual flight with a control that lost the same number of particles from each source at random. Both included background air and simulated the timing and dilution of the aircraft samples. Adding a separate measurement of total dry particle volume improved detection in all four cases. Only the fast, more soluble case stayed below our 80% target.

| Ascent | Soluble volume fraction | Detected with sizes | Detected with sizes and volume | False alarms with both |
| --- | ---: | ---: | ---: | ---: |
| 0.4 m/s | 25% | 97.4% | 99.4% | 1.6% |
| 1.5 m/s | 25% | 97.2% | 98.2% | 1.4% |
| 0.4 m/s | 75% | 96.6% | 98.0% | 3.4% |
| 1.5 m/s | 75% | 62.2% | 66.4% | 1.0% |

The combined test missed a third of the preferential losses in the last row despite few false alarms. With diameter offsets up to 2% and 5% scatter in log volume, it identified 332 of 500 flights with preferential loss and flagged 5 of 500 controls. Each row uses [500 pairs under these error assumptions](reproduce.md). The 95% simulation interval for detection was 62.1–70.4%. The flights reuse the same cloud calculations, so the interval covers variation among simulated flights only.

A second test detected preferential removal more often in the hardest cases. We trained it specifically for this loss pattern, included sizing drift and recalibrated the thresholds. Across eight combinations of ascent, composition and sizing error, detection reached at least 84.5% in fresh simulations with 600 pairs per combination. The maximum false alarm rate was 3.7%.

Separate estimates of the fraction of particles reaching the cloud from each source improved detection further. We assumed a standard deviation of ten percentage points per source. At 70% droplet removal, the minimum detection rate rose to 97.2% and the maximum false alarm rate to 4.2%. At 40% removal, even with these estimates, minimum detection fell to 53%. The aircraft lacked such source measurements.

## Matching the measured total left too many large particles

Could uniform removal explain the size distribution in the actual outflow? We estimated incoming sizes from the eight altitude bands, removed the same fraction at every size and added the estimated background. We chose the fraction to match the measured total over 14 seconds of relatively little dilution. Both populations then contained 213 particles per standard cm³ between 50 and about 485 nm. Above 100 nm the model left 90 where the aircraft measured 74. Above 125 nm the gap widened to 60 versus 32. We chose this second cutoff after examining the flight.

![The model and aircraft counts start together at 50 nm. Above 125 nm the model retains about 60 particles per standard cubic centimetre and the aircraft records 32.](../../../images/camp2ex-scavenging/outflow.webp)

*Squares mark model predictions and circles mark aircraft measurements at the two cutoffs. Each count includes particles from the indicated dry mobility diameter to about 485 nm, the largest diameter with common coverage. Standard volume refers to 273 K and 1013 hPa.*

The [field comparison](field.md) shows how changing the incoming air could erase the gap at 100 nm. The aircraft sampled the lowest source layer later, 86–102 km away. With all 16 complete channels, a model allowing uniform loss within each source fit the counts within a simulated error allowance if we added 5.47 particles per standard cm³ near 105 nm. We cannot establish whether that population was present. Omitting the last four seconds also allowed uniform loss without adding particles.

## Competition for water narrowed the difference in a second cloud

Would the excess of large particles translate into more droplets in a later cloud? We moistened the modeled and measured populations and simulated a further 100 m of ascent at 0.2 m/s. Both included the same measured 10–50 nm particles.

Competition for water narrowed the predicted difference in droplet numbers. With water uptake estimated from optical growth, fewer large particles took up water early in the parcel based on the aircraft spectrum. Its peak supersaturation reached 0.348%, compared with 0.312% for uniform removal. That allowed smaller particles to form droplets. At the lower peak, equilibrium activation predicted 12.9 more nuclei per ambient cm³ for uniform removal. Letting each parcel reach its own peak reduced the difference by 9.0 nuclei per ambient cm³.

Changing the hygroscopicity parameter κ, which governs water uptake, could reverse the difference. The table gives mean droplet counts per ambient cm³ over 12 paired draws of statistical particles. We counted droplets at least 3 µm across at the end of each simulated ascent.

| Water uptake assumption | Uniform removal | Aircraft spectrum | Uniform minus aircraft |
| --- | ---: | ---: | ---: |
| Optical growth estimate, κ = 0.134 | 43.78 | 39.86 | +3.92 |
| Chemistry estimate, κ = 0.452 | 66.67 | 67.88 | −1.21 |
| Background κ = 0.452, residual particles κ = 0.10 | 56.14 | 44.79 | +11.35 |

Faster ascent and stronger water uptake produced similar droplet counts but opposite changes in peak supersaturation. Starting with the aircraft spectrum and κ = 0.134, raising the speed to 0.5 m/s gave 65.5 droplets per ambient cm³. Raising κ to 0.452 at the original speed gave 67.9. Automatic differentiation at the reference peak time showed that faster ascent raised supersaturation while stronger uptake lowered it. In the full simulations the peaks reached 0.478% and 0.273%, respectively.

These are hypothetical clouds. The aircraft sampled drier air, the merged flight record lacked usable cloud condensation nucleus counts and neither κ estimate establishes the composition aloft. Even the sign of the difference in predicted droplet counts remains uncertain.

## Measuring the inflow could distinguish removal from mixing

A weak difference between sizes can accompany substantial loss when both sizes activate. Conversely, mixing air with different particle sizes and cloud histories can create an apparent preference even when each source loses the same fraction at every size.

A new flight could test these explanations. Sample the inflow first and use winds and gases to constrain which sources could reach the outflow. Measure activation separately in the background and outflow. Reserve a repeat pass at similar cloud water content to test predictions above 100 and 125 nm and in the adjacent whole channels. If every plausible mixture with uniform loss misses those counts beyond calibrated sizing and counting errors, test whether measured activation explains the discrepancy.
