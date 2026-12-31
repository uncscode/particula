# Particles with the pre-rain composition could supply at most 16% of the chlorine in Créteil’s first rain sample

![At an assumed rain depth of 0.08 mm, the first sample contained 93.08 µg of chlorine per square metre. Its sodium allows at most 14.87 µg from particles with the pre-rain composition.](../../../images/creteil-rain/toc.svg)

The first rain collected in Créteil, France, on 11 March 2022 contained 6.26 times as much chlorine per unit of sodium as the particles sampled before the storm. [Audoux et al. (2023)](https://doi.org/10.5194/acp-23-13485-2023) measured both elements in air and rain. We asked how much chlorine falling drops could have picked up from particles below the cloud. Even if those particles supplied all the sodium in the first bottle, they could account for only 16% of its chlorine at the measured particle composition.

We used Particula to calculate drop fall speeds and particle water uptake. In simulations designed to favor particle capture, letting small drops arrive first raised the particle contribution from 5.9% to 14.4% of the chlorine. The largest uncertainty is whether the filter captured the same chlorine-to-sodium ratio as the particles the drops encountered.

## The March storm had the highest chlorine washout ratio of three storms

Audoux and colleagues collected rain in successive bottles during eight storms to study how rain removes material from the atmosphere. For three storms they could compare the first bottle with particles collected through a PM₁₀ inlet before the rain. The authors expressed each element’s concentration per kilogram of rain relative to its concentration per kilogram of air. They called this the washout ratio.

The March storm, labeled R3, stood out. Its chlorine washout ratio reached 69,618, compared with 3,058 and 14,402 in the other two storms. In R3, the chlorine ratio was 6.26 times the sodium ratio. We calculated both R3 washout ratios from the concentrations plotted in [Figure 5b](https://acp.copernicus.org/articles/23/13485/2023/acp-23-13485-2023-f05-web.png) and recovered the values in [supplementary Table S6](https://doi.org/10.5194/acp-23-13485-2023-supplement) to within 1.2%.

| Element in R3 | Air (µg/kg) | Rain (µg/kg) | Ratio from Figure 5b | Ratio in Table S6 |
| --- | ---: | ---: | ---: | ---: |
| Chlorine | 0.01674 | 1,163 | 69,509 | 69,618 |
| Sodium | 0.05206 | 572 | 10,991 | 11,119 |

The authors discuss several ways chlorine could reach the bottle. Drops can carry material from the cloud, absorb gases or collect particles as they fall. Could particle collection below the cloud alone explain both elements?

## Replacing the air brings too much sodium along with the chlorine

Even collecting every particle between the ground and the reported cloud base would leave a chlorine shortage. To estimate the mass available, we divided the rain concentrations from Figure 5b by the [tabulated washout ratios](data.md). We assumed that the resulting air concentrations held throughout the 2 km below the cloud.

The first bottles across storms collected 0.06–0.10 mm of rain. The exact depth for R3 was unavailable. At an air density of 1.20 kg/m³, supplying the chlorine across that range would require 3.48–5.80 km of air.

At the midpoint of 0.08 mm, the column holds less than half the chlorine needed and more than twice the sodium. The rightmost column of the table shows how much chlorine the particles could deliver if they supplied all the sodium in the bottle.

| Element | First bottle at 0.08 mm (µg/m²) | Entire 2 km column (µg/m²) | Maximum allowed by sodium (µg/m²) |
| --- | ---: | ---: | ---: |
| Chlorine | 93.08 | 40.11 | 14.87 |
| Sodium | 45.77 | 123.50 | 45.77 |

Wind could replenish the column, but collecting more particles would also bring more sodium. Each microgram of sodium in those particles would bring only 0.325 µg of chlorine. The bottle held 2.033 µg of chlorine per microgram of sodium.

Dividing the particle ratio by the rain ratio gives the [maximum chlorine share](budget.py). Equivalently, divide the sodium washout ratio by the chlorine washout ratio, 11,119 / 69,618 = 15.97%. Bottle depth, cloud height and collection efficiency cancel as long as the captured particles keep the measured chlorine-to-sodium mass ratio. Any other source of sodium lowers that ceiling.

The authors’ [Figure 6](https://acp.copernicus.org/articles/23/13485/2023/acp-23-13485-2023-f06-web.png) also draws on the rain chemistry. We reproduced the plotted chlorine scavenging coefficient of 1.09 × 10⁻⁵ s⁻¹ from the washout ratio, rain rate and cloud height. Using it directly as a particle loss rate in an [isolated 2 km column](methods.md) would supply just 0.12% of the bottle’s chlorine over the estimated 255 s filling time.

## Small drops could more than double the particle contribution

For the same volume of rain, many small drops sweep more air than a few large ones. The authors’ [Figure S1b](https://doi.org/10.5194/acp-23-13485-2023-supplement) gives drop counts for the whole storm. It leaves open which sizes filled the first bottle.

We reconstructed drop sizes before evaporation using fall speeds and air properties from Particula. We then used a [collision model developed for this study](methods.md) to follow particles around each drop. To favor capture, we put the airborne chlorine and sodium on salt particles near the PM₁₀ cutoff, 6.8 µm in dry diameter, and assumed that every contact led to capture.

We spread the drop counts uniformly within each diameter class and allowed for uncertainty in reading the figure. Each calculation used fresh air throughout the descent, a 0.08 mm first bottle and 1.03 mm of rain over the storm.

When the cloud releases every size on the same schedule, larger drops arrive sooner. Even the most favorable mixture under that constraint supplies only 5.9% of the chlorine. Allowing the smallest drops to arrive first raises that limit to 14.4%.

Small drops also absorb more gas per kilogram of rain. We calculated how much gaseous hydrogen chloride (HCl) would supply the remaining chlorine if every molecule reaching a drop stayed there. Giving the smallest drops priority cut the required mixing ratio nearly fourfold, from 1,045 to 273 parts per trillion by volume (pptv).

| Simulated first bottle | Share of measured sodium | Share of measured chlorine | HCl required in air (pptv) |
| --- | ---: | ---: | ---: |
| Same size proportions as the reconstructed storm | 28.8% | 4.6% | 1,513 |
| Common release schedule, favorable limit | 36.9% | 5.9% | 1,045 |
| Smallest drops first, favorable limit | 90.0% | 14.4% | 273 |

Use the sodium column to check how close each simulation comes to the 15.97% ceiling. When the smallest drops arrive first, they deliver 90.0% of the bottle’s sodium. At the assumed composition that supplies 0.900 × 15.97% = 14.4% of its chlorine. The common schedule delivers only 36.9% of the sodium, giving 0.369 × 15.97% = 5.9%. Timing changes how much material reaches the bottle while the chlorine carried per microgram of sodium stays fixed.

At 1 pptv of HCl, the small-drop mixture absorbs 3.65 µg of chlorine per kilogram of water, compared with 1.05 µg for the common schedule. That difference explains most of the change in the gas requirement. We had no local HCl measurement to test either value. Gas uptake alone would still leave a sodium shortage.

## A moving shower could put the smallest drops first

Wind carries slow drops farther. If the shower reached their upwind starting points early enough, small drops could arrive first despite their longer descent. We estimated how the onset of rain varied across the region using [rain gauges](https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-6-minutes) within 20 km and then within 30 km of Créteil. The two estimates reversed the arrival order.

Both estimates missed the onset at individual stations by 12–15 minutes on average, longer than the estimated 3–5 minutes to fill the bottle. We therefore used them as two possible histories. For each, we simulated an initial burst followed by later rain. We kept only cases that filled the bottle at the estimated rate and matched the storm depth and duration.

In the 30 km scenario, a burst lasting the entire filling interval delivered too little water in all 256 simulations. Shortening the burst to one fifth of that interval allowed 80 of 256 simulations to fill it.

With the shorter burst, the two histories predict very different readings at a local drop counter. In the 20 km scenario, drops smaller than 0.75 mm delivered a median of 10.8% of the first bottle’s water. In the 30 km scenario, they delivered 89.5%.

![At 0.75 mm, the median cumulative share of first-bottle water reaches 10.8% in the 20 km simulations and 89.5% in the 30 km simulations.](../../../images/creteil-rain/water.webp)

*The dashed line (20 km) and solid line (30 km) show the median cumulative water share at each diameter class’s upper edge. Shading spans the 5th to 95th percentiles of accepted simulations. The dots mark the 0.75 mm cutoff.*

With more water in small drops, particles supplied a larger share of the chlorine and the median HCl requirement fell by more than 1,000 pptv. Parentheses give the middle 90% of accepted simulations. The counts depend on which inputs we tested and cannot tell us which history occurred.

| Gauge radius | Accepted simulations out of 256 | Median chlorine share from particles | Median HCl required in air (pptv) |
| --- | ---: | ---: | ---: |
| 20 km | 249 | 4.4% | 1,534 (1,398–1,710) |
| 30 km | 80 | 9.4% | 468 (400–525) |

The local 30-second drop counts and bottle switch times could test these predictions if recovered. The comparison would need to cover the entire filling interval. In a [separate test that resampled stations within 30 km](timing.md), small drops supplied most of the first minute’s water in 283 of 301 accepted simulations with immediate opening. In 114 of those 283 cases, larger drops supplied most of the water by the time the bottle filled.

## A different particle composition could remove the discrepancy

The air filter sampled for 15–24 hours before the storm. A short-lived plume, particles above the inlet cutoff or preferential capture of a chlorine-rich size class could give the drops a different mixture. Loss of chlorine from the filter would also make the rain appear more enriched. The two assays add uncertainty because the authors report dissolved chloride in rain but leave the particulate chlorine contribution unclear.

How large a filter loss would it take? Suppose the filter recovered all the sodium. If it recovered only 16% of the chlorine, the inferred particle composition would match the rain. The calculation below assigns all rain sodium to those particles.

| Assumed chlorine recovery relative to sodium | Particle chlorine per µg of sodium (µg) | Share of rain chlorine explained |
| --- | ---: | ---: |
| 100% | 0.325 | 16% |
| 50% | 0.650 | 32% |
| 15.97% | 2.033 | 100% |

The last row gives the recovery needed to match the ratios. The drops would still have to collect enough particles to explain the absolute masses. [Filter experiments elsewhere](https://researchportal.hkust.edu.hk/en/publications/experimental-study-of-the-sampling-artifact-of-chloride-depletion/) found large chlorine losses under different sampling conditions and cannot establish the recovery at Créteil.

At the measured pre-rain composition, a model that matches the chlorine simply by collecting more particles would overpredict sodium by a factor of 6.26.

For a new storm, collect short air samples by particle size, use a backup filter to check chlorine recovery and measure gaseous HCl separately. Match each air sample to a rain bottle. If the recovered particle ratio approaches the rain ratio, test whether the drops can collect enough of both elements. Otherwise, use sodium to limit the particle contribution before fitting a removal rate.

## Reproducibility

[Data and downloads](data.md) · [Particle and gas budgets](methods.md) · [Rain timing and drop counts](timing.md) · [Sodium constraint calculation](budget.py)
