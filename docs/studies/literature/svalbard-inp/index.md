# How the gaps between Arctic freezing measurements can reverse a cloud ice prediction

![In the simulated 16 July cloud, the mixed fit produces 3.54 fewer crystals per 1,000 litres with log interpolation and 1.39 more with linear interpolation.](../../../images/svalbard-inp/toc.svg)

If two fits match every freezing measurement, can we tell which will produce more cloud ice? [Ren and colleagues](https://acp.copernicus.org/articles/26/17875/2026/#section3) found too many ice-nucleating particles in their July simulations for Svalbard. Even after we scaled their calculation without bacteria to match the −25 °C mean, it predicted 3.25 times the measured mean at −15 °C. We used Particula to compare two fits to all seven readings reconstructed from one filter. The direct fit joined the readings themselves. The mixed fit assigned part of the count to dust and joined the remainder. We simulated the 16 July layer at 0.8 m/s mean ascent with droplets that had already cooled while wet. With logarithmic interpolation, the mixed fit produced 3.54 fewer ice crystals per 1,000 standard litres of air than the direct fit. With linear interpolation, it produced 1.39 more. The warmer 15 July layer showed no reversal. A finer freezing record could test how activity changes between readings.

## Reducing dust alone leaves too many ice nuclei at −15 °C

Some airborne particles can trigger ice formation in supercooled water. As the water cools, more particles become active. A freezing spectrum records how many have become active by each temperature, per litre of sampled air.

[Ren et al.](https://doi.org/10.5194/acp-26-17875-2026) studied how Arctic warming changes the supply and activity of these particles. Their model overpredicted the July counts at Ny-Ålesund. They suggested that local dust emissions could be too high. They compared a July model mean for 2010–2019 with six filters collected by [Tobo et al.](https://doi.org/10.1038/s41561-019-0314-x) at Zeppelin Observatory on 14–20 July 2016. We can test a correction to that mean. The model error on any individual sampling day remains unknown.

We subtracted the authors’ calculation without bacteria (NoBac) from their full calculation (Base) in [Figure 1c of the archive](https://doi.org/10.5281/zenodo.24565596). With the other sources held fixed, removing all the dust would still leave at least the bacterial contribution. At −15 °C that term alone was 0.04620 L⁻¹, more than twice the highest observed count of 0.01915 L⁻¹.

For a second test, we scaled *all* sources in NoBac together to match the observed mean at −25 °C. This cold fit falls within the observed daily range at −20 °C. At −15 °C it still predicts 3.25 times the observed mean.

| Temperature | Measured mean | Ren Base | Ren NoBac | Scaled NoBac |
|---|---:|---:|---:|---:|
| −10 °C | 0.000998 | 2.069 | 2.022 | 0.01385 |
| −15 °C | 0.01407 | 6.727 | 6.681 | 0.04574 |
| −20 °C | 0.11094 | 17.546 | 17.500 | 0.11980 |
| −25 °C | 0.57290 | 83.732 | 83.686 | 0.57290 |

*All counts are per litre of air. The last column scales NoBac by the observed mean divided by the NoBac mean at −25 °C (about 0.00685). We used the archived calculations without rerunning the atmospheric model.*

## The same five filters show a 35-fold rise on cooling

The number of usable filters changes with temperature. To compare the same samples, we reconstructed the individual filter readings from [Tobo et al., Figure 2b](https://doi.org/10.1038/s41561-019-0314-x). They reproduce all 12 published means and extrema to rounding. At −10 °C, the four available readings each appear to represent just one frozen drop. We therefore paired the five filters with readings at both −12.5 and −20 °C.

Across the five paired filters, the mean count rose about 35-fold. To recover that factor, divide the mean at −20 °C (0.12959 L⁻¹) by the mean at −12.5 °C (0.00370 L⁻¹). Use the same five filters for both means. Including the sixth filter only at the cold end would lower the numerator to 0.11094 L⁻¹ and change the sample midway through the comparison.

The left panel shows where the cold fit misses the warm counts. On the right, each bar shows one filter’s cold count divided by its own warm count. Averaging the five bars gives about 41, with equal weight for every filter. The dotted line at 35.02 shows the ratio of means. It gives more weight to filters with higher warm counts.

Even the smallest individual rise exceeds the dashed red line, the steepest rise allowed by the [Arctic dust law of Kawai et al.](https://doi.org/10.1029/2022GL102470) and [five local soil curves from Shi et al.](https://doi.org/10.5281/zenodo.19617227).

![The cold calibration overshoots the observed warm range. Individual filters rise by factors of 93.4, 57.6, 19.9, 17.5 and 16.5, all above 9.54.](../../../images/svalbard-inp/spectrum.webp)

*The whiskers span observed days. The sixth filter has the lowest −20 °C count and lacks a −12.5 °C reading. The [paired counts](data.md) are in `pairs.csv`.*

A grain can trigger freezing only once. As more sites on the grain become active, the probability of freezing can rise no faster than the number of active sites. A fixed mixture therefore cannot rise faster than its steepest component. The six curves permit a 9.54-fold rise, leaving 0.0943 L⁻¹ unexplained at −20 °C if we match the paired warm mean. A different dust response could fill part of that gap. The gap alone cannot identify a biological source.

The evidence for a steeper rise weakens when we account for uncertainty in the [reconstructed droplet counts and temperatures](data.md). Under the six-curve limit the combined tail probability is 0.011. It rises to 0.102 without filter I or to 0.332 with all five filters and a shared temperature offset of up to 1 °C. The raw counts, blanks and dilution log would help resolve that uncertainty.

## Prior wetting increased the difference between two ice predictions 14-fold

We chose filter II because two [balloon soundings](https://doi.org/10.1594/PANGAEA.875194) crossed humid layers during its collection. The layers were 4.3–4.8 km above sea level, far above the 474 m station. We asked what would happen **if** those particles entered a liquid cloud there. The timing alone cannot establish that those particles reached the layers or that liquid cloud was present.

We scaled NoBac again, this time to filter II’s own −25 °C count of 1.353 L⁻¹. We compared that cold fit with a **direct fit** joining all seven reconstructed filter readings on a log scale. Particula supplied the droplet population and ice settling speeds. A [trajectory calculation](methods.md) followed the drops as they moved, evaporated or froze, then tracked ice growth and settling for up to 40 minutes.

We count each droplet’s first freezing event as primary ice, even if the ice later disappears. For droplets that cooled while wet before entering the layer, we include any earlier freezing. On 16 July the cold fit predicted 0.00691 more crystals per litre for droplets first wetted at entry. With prior wetting the excess reached 0.09814 L⁻¹.

| Exposure | Direct fit | Cold fit | Cold minus direct |
|---|---:|---:|---:|
| First wet at entry | 0.09598 | 0.10289 | +0.00691 |
| Prior cooling while wet | 0.12561 | 0.22375 | +0.09814 |

*Simulated primary ice per standard litre of air supplied, at 0.8 m/s mean ascent with 0.14 g of initial liquid water per kg of dry air.*

## Matching all seven temperatures still leaves the ice prediction open

Would two fits that matched all seven readings agree on primary ice? We built a **mixed fit** by assigning as much of the −20 °C count as possible to the six dust curves. We required the remainder to stay nonnegative and never decrease as the sample cooled. The dust curves could supply up to 10.36% of the −20 °C count. We joined the remaining counts and added the dust contribution back. For each fit, we tried straight lines in concentration and straight lines in its logarithm.

Both fits pass through every point in the left panel. The right panel magnifies the gap between two readings. Where the gap narrows, the mixed fit rises faster even though its cumulative count is lower.

![At the seven measured temperatures the two fits coincide. Near −16 °C the gap narrows sooner under linear interpolation than under log interpolation.](../../../images/svalbard-inp/fits.webp)

*The left panel uses logarithmic interpolation. Shading marks the temperatures inside the humid layer on 16 July after we adjusted for evaporative cooling. Negative values mean fewer cumulative ice nuclei in the mixed fit.*

We chose freezing rates that reproduce each spectrum during cooling at 1 K/min. The rate depends on how quickly the count rises and how many droplets remain unfrozen. The longer a droplet spends at a given rate, the more exposure it accumulates.

In the warmer 15 July layer the mixed fit produced less primary ice under both rules. In the colder 16 July layer the mixed fit produced less ice under log interpolation and more under linear interpolation. The reversal held at both ascent speeds and for both wetting histories shown below.

![On 15 July both interpolation rules give less primary ice for the mixed fit. On 16 July log interpolation gives less and linear interpolation gives more at both ascent speeds and for both wetting histories.](../../../images/svalbard-inp/cloud.webp)

*Each marker compares two simulations at 0.14 g/kg. Whiskers show one Monte Carlo standard error, often smaller than the marker. Droplets labeled “first wet” start with no prior exposure to freezing.*

At 0.8 m/s with prior wetting on 16 July, the mixed fit changed primary ice by **−3.54 ± 0.07** crystals per 1,000 standard litres under log interpolation and **+1.39 ± 0.07** under linear interpolation. In both cases the mixed fit sent slightly less ice mass through the lower boundary than the direct fit. At 0.2 m/s even the [mass difference changed sign](methods.md).

The sampling errors exclude uncertainty in transport, freezing rates and plate counts. We held air temperature and vapor fixed at each height after the initial adjustment and omitted secondary ice formation. We have no separate time-step refinement for the mixed fit.

## A pause near −16.75 °C could test the freezing rate

The seven readings leave the slope between them uncertain. Repeat the assay on a fresh suspension, recording individual freezing times, blanks, dilutions and calibrated temperatures throughout the interval from −15 to −17.5 °C. Compare the slopes on either side of −16 °C. For a suspension matching filter II at all seven temperatures, the fits predict these cumulative counts at −16.75 °C.

| Interpolation | Direct fit (L⁻¹) | Mixed fit (L⁻¹) |
|---|---:|---:|
| Logarithmic | 0.0549 | 0.0521 |
| Linear | 0.0662 | 0.0660 |

*At −16.75 °C the closest predictions under the two rules differ by 0.0110 L⁻¹. A measurement precise enough to separate them could distinguish the interpolation rules.*

Hold a separate portion near −16.75 °C. If droplets keep freezing beyond what blanks and temperature drift explain, a fixed freezing temperature for each particle would fail to explain those events. Until we know how freezing depends on time, fitting the filter alone leaves the cloud response uncertain.

## Explore the calculation

[Compare the simulated ice counts](contrast.py) · [Follow the cloud calculation and numerical checks](methods.md) · [Download the data and replay the study](data.md)
