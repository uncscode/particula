---
description: In two simulated cirrus clouds, ice mass changes order five minutes before direct light attenuation. Chamber measurements, dry-air pulses and aircraft optics show how to test the result.
---

# In simulated cirrus, the cloud with less ice can still block more light

![Fifteen minutes after dry air enters, the freeze-dried cloud contains 0.025 mg/m³ of ice and attenuates 0.169% of the direct beam. The re-compacted cloud contains 0.045 mg/m³ and attenuates 0.060%.](../../../images/wagner-cirrus/toc.svg)

When dry air first reached the two simulated clouds, they held the same amount of ice. Fifteen minutes later, one held only 55% as much suspended ice as the other, yet removed 2.8 times as much light from a direct 804 nm beam. What differed was how many crystals formed and how large they grew. Wagner and colleagues had measured how organic-coated mineral particles started ice after two different humidity histories. In Particula we used those measurements to grow a cloud for each history. We then gave the two simulated clouds the same ice mass so we could ask how much their different crystal populations mattered for light transmission. The freeze-dried coating produced many small crystals, which lost water rapidly but still presented a large combined area to the light. For about five minutes, ice mass and direct attenuation ranked the clouds in opposite orders. A simultaneous measurement of crystal area, mass and transmission would test whether a real cloud undergoes that sequence.

## Freeze-drying restored ice activity to coated grains, and re-compaction suppressed it

Wagner et al. asked whether a mineral grain that has passed through an ice cloud can seed another. They coated zeolite with organic material from α-pinene oxidation, formed ice on the particles and allowed the ice to sublime. Microscopy showed that parts of the dried coating had lifted away from the mineral. Humidifying the particles again allowed the coating to re-compact. At 228 K the investigators measured how many mineral-containing particles initiated ice as humidity rose. Activity returned after freeze-drying and fell after re-compaction. The ice saturation ratio indicates how humid the air was. A ratio of 1.163 means the vapor pressure was 16.3% above equilibrium over ice. [Wagner et al., Figures 10–11](https://doi.org/10.1029/2024JD041576) · [Authors’ freezing data](https://doi.org/10.35097/e4xhczc6s8ebypv5)

| Chamber observation at 228 K | Bare mineral | Pristine coating | Freeze-dried coating | Re-compacted coating |
|---|---:|---:|---:|---:|
| First sampled ice saturation ratio with ≥1 active core per 1,000 | 1.073 | None through 1.475 | 1.163 | 1.269 |

Wagner’s team measured the fraction of grains that formed ice during the chamber exposure at each humidity. Which sites became exposed on an individual grain remains open. [How the scans constrain exposure](freezing.md)

Would that difference in ice formation still matter for light transmission when a cloud encountered dry air? To find out, we used Particula to simulate two parcels of air rising along the same path. Both started with 100 mineral grains per litre, freeze-dried in one parcel and re-compacted in the other. As the parcels cooled, Wagner’s measured fractions determined how many grains seeded ice at each humidity. The crystals then grew by taking up water vapor.

<span id="the-cloud-with-less-ice"></span>

## For five minutes, the freeze-dried cloud held less ice while blocking more light

During ascent, the freeze-dried grains produced about nine ice crystals per litre. The re-compacted grains produced about one per seven litres. The first cloud also accumulated more ice, so a difference in light transmission could arise from either the amount of ice or how it was distributed among crystals. For the dry-air test, we kept the crystal counts from the ascent and scaled the crystal volumes until each cloud held 0.5 mg/m³ of ice. At that point, the many smaller crystals in the freeze-dried cloud presented about four times as much area to the beam as the fewer, larger crystals in its partner.

Time zero in Figure 1 marks the arrival of dry air. By then both clouds had the same ice mass, and the air in each was saturated with respect to ice at 228 K. Over the next 20 minutes, incoming air at 50% relative humidity over ice replaced half of each parcel. The large crystals in the re-compacted cloud fell out rapidly, initially leaving more suspended ice in the freeze-dried cloud. Its many small crystals also exposed more surface to dry air. As those crystals lost ice to the air, the freeze-dried cloud came to hold less suspended ice than its partner. The two panels follow the remaining ice and the fraction of a direct 804 nm beam removed along the same 707 m path through each cloud.

| Time after mixing began | Ice mass, freeze-dried / re-compacted (mg/m³) | Direct beam removed, freeze-dried / re-compacted (%) |
|---|---:|---:|
| 15 min | 0.02468 / 0.04468 | 0.16853 / 0.05959 |
| 20 min | 0.00043 / 0.02023 | 0.0046 / 0.0295 |

![Two panels show suspended ice and direct 804 nm light removed during the dry pulse. Shading marks the interval when the freeze-dried cloud holds less ice but still blocks more light.](../../../../website/results/wagner-cirrus/figure-4-1.png)

*Figure 1. Shading marks the interval when the two measurements rank the clouds in opposite orders. The markers at 15 minutes show the pair in the graphical abstract.*

The freeze-dried cloud crossed below its partner in ice mass at 12.4 minutes. Its remaining small crystals still intercepted more light until 17.6 minutes. We chose 15 minutes because it falls midway between those crossings. By 20 minutes both clouds were nearly transparent, and the freeze-dried cloud transmitted slightly more light. A control that replaced just as much air with ice-saturated air preserved the original optical ordering for the full 20 minutes. Dilution alone therefore could not explain the reversal in this pair. [Water budgets, settling controls and timing](cloud-physics.md)

### With fixed freezing thresholds, the freeze-dried cloud transmitted more light in 59% of simulated pairs at 20 minutes

To see whether the crossover depended on a particular pulse, we varied the starting ice content, the humidity of the incoming air, the fraction of air replaced and the chamber measurements within their uncertainties. Each pair shared its atmospheric conditions. At the start of every one of the 2,048 fixed-threshold pairs, the freeze-dried cloud blocked more light. We counted a reversal if, after 20 minutes, it transmitted more light than its partner. We also counted how often that advantage exceeded 0.1 percentage points of the incident beam, since two nearly clear clouds can switch order with very little change in transmitted light.

The ten-second chamber exposure leaves an important choice open. In the fixed-threshold model a core freezes when the air first reaches its assigned humidity. In the time-dependent model a susceptible core has additional chances to freeze while the air stays humid. Both can reproduce the chamber scan. During the reference ascent, allowing 30% of cores to remain susceptible increased the re-compacted population from 0.15 to 4.38 crystals per litre. When we then matched the ice water, each of those crystals carried less ice on average. The cloud therefore entered the same dry pulse with a different size distribution.

| What happened to the direct beam at 20 minutes? | First set of cloud pairs | Independently drawn repeat |
|---|---:|---:|
| Freeze-dried cloud transmitted more light, fixed thresholds | 1,214/2,048 (59.3%) | 1,201/2,048 (58.6%) |
| It transmitted over 0.1 percentage points more, fixed thresholds | 0/2,048 | 0/2,048 |
| It transmitted over 0.1 percentage points more, time-dependent freezing with 30% of cores susceptible | 155/256 (60.5%) | 163/256 (63.7%) |

A change of order was common under fixed thresholds, but every positive difference fell below the chosen benchmark. Freezing duration changed the size of the signal. On the same 256 histories used for the time-dependent comparison, the fixed-threshold calculation exceeded the benchmark zero times. These frequencies describe the specified simulations. For example, giving equal weight to conditions throughout the same input ranges lowered the fixed-threshold reversal rate from 59% to 51%. Measuring how activity evolves at a fixed humidity would help decide which size of optical change to expect. [Paired model comparisons and sensitivity to the sampled conditions](cloud-physics.md)

## Crystal area improved extinction estimates on 13 of 15 flight dates

The cloud-pair explanation rests on an optical assumption we can check in natural cirrus. If two populations contain the same ice mass and number of crystals, does knowing the area those crystals present to a beam improve our estimate of how quickly its light is lost? In 2000 the INCA team flew the same research aircraft through midlatitude cirrus from Punta Arenas, Chile, and Prestwick, Scotland. Gayet and colleagues reported greater extinction in the northern campaign without a significant hemispheric difference in ice water content. The aircraft carried instruments for both particle sizing and light scattering, so the archived flights offered an independent way to test the role of crystal area. [Gayet et al., INCA measurements](https://doi.org/10.1029/2004JD004803)

We selected 6,054 one-second observations within half a degree of the simulated temperature of 228 K. For each second, we first estimated extinction by assigning the measured ice mass to equal-sized spheres at the measured crystal count. We then used the size probes’ area-based effective diameter to account for how much ice was presented to the beam. A separate instrument aboard the aircraft, a polar nephelometer, measured how the crystals scattered 804 nm light in different directions. The INCA team used a calibration from liquid clouds to infer extinction from that signal. This gave us an optical comparison for each second of ice-cloud sampling.

| Estimate compared with the aircraft’s optical measurement | Median estimated / measured extinction across sampled seconds (1 = agreement) | Flight dates with the smaller typical error |
|---|---:|---:|
| Choose one crystal size from total ice mass and number | 2.49 | 2 of 15 |
| Use the size probes’ estimate of projected area | 0.98 | 13 of 15 |

Representing crystal area brought the typical estimate much closer to the observed extinction. Giving each flight date equal weight, the typical reduction in absolute error was 0.41 km⁻¹. Neighboring seconds can sample the same cloud, and flights in the same campaign can share weather and instrument calibration. Both campaigns favored area, although two campaigns alone give little precision about how generally the improvement holds.

For the paired-cloud experiment, that finding gives us a reason to measure crystal area alongside mass. The aircraft sampled naturally occurring ice with unknown nuclei. Its in-cloud selection required extinction above 0.05 km⁻¹. Even the more strongly attenuating cloud in our 15-minute pair gave only 0.0024 km⁻¹, about twenty times below that cutoff. Observing the five-minute lag itself would take simultaneous mass and transmission measurements as dry air enters a cloud. [Aircraft selection and uncertainty](experiment.md) · [Scattering and reflected-light limits](cloud-physics.md)

## At 20 minutes, 48 pairs on a 707 m path gave about 90% simulated power to distinguish freezing models

The two proposed measurements answer different questions. At 15 minutes we would look for less ice and greater attenuation in the freeze-dried cloud relative to its re-compacted partner. Detecting both depends on collecting the largest crystals and resolving a small optical difference. Shortening the beam from 707 m to 10 m reduces the expected contrast to just 15.4 parts per million of incident light.

The proposed 20-minute test would use 48 independent paired experiments. For each pair we would prepare two fresh clouds, one from each coating history, and expose them to matched conditions. At minute 20 we would subtract the re-compacted cloud’s transmission from the freeze-dried cloud’s transmission, giving one difference per pair and 48 differences to average. Repeated readings from the same two clouds still count as one pair. A sufficiently large transmission advantage would favor the tested time-dependent freezing law. With a 707 m beam and 48 pairs, simulated experiments detected that law about 90% of the time even at the least favorable of three chamber calibrations. That result assumes pair-to-pair optical variability of 0.10 percentage points and persistent bias between coatings of at most 0.02 points. A larger bias could hide the difference even with the same number of pairs.

Why can a campaign succeed about 90% of the time when only 60.5% of the time-dependent pairs cleared the 0.1-point benchmark? The benchmark counts individual pairs with a large contrast. The campaign uses the size and sign of every paired difference. For example, the [central fixed-threshold pulse](data.md) gave a +0.02487-point difference at minute 20. It counts as a reversal, falls short of the large-contrast benchmark and would contribute a positive value to the campaign mean.

| Proposed test | Detection in simulated campaigns under the assumed instrument errors |
|---|---|
| Minute 15, detect both lower ice mass and greater attenuation | 81.0% with 12 independent pairs over 707 m. Over 10 m, 24 pairs reached 81.3% assuming optical repeatability of 20 ppm and drift of 4 ppm. |
| Minute 20, distinguish fixed thresholds from the tested time-dependent freezing law | 48 independent pairs over 707 m reached 90.1% power at the least favorable tested calibration in a fresh replication. The highest false-positive rate was 1.75%. |
| Same minute-20 test with a larger allowed bias between coatings | Increasing the bias bound from 0.02 to 0.05 percentage points reduced power to 4.1% after recalibration. |

Distinguishing the two freezing laws by transmission alone would be a substantial experimental campaign. Forty-eight pairs require 96 fresh cloud preparations, and the optical bias between coatings must stay small across the campaign. A first test in the freezing chamber could target the source of the predicted difference directly. Expose each coating to the same humidity for 10 and 60 seconds and compare the fractions of grains that form ice. A rise in activity at fixed humidity would support a duration-dependent source of new crystals. In the paired cloud test, following projected area and collecting the ice that falls out would show whether the mass–light lag results from small crystals sublimating while large ones settle. [Measurement design, precision and controls](experiment.md)

The plotted points, extracted observations and instructions for repeating the simulations are available in the [study data and reproduction guide](data.md).
