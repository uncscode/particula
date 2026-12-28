# How much of the timing can wall temperatures explain?

The [chamber comparison](index.md) asks why large particles disappear from the detector while simulated ice keeps growing. We checked the inlet supply, the recent wall temperatures and the assumed humidity. We then followed particles past individual cold spots on both February dates.

## The dry inlet estimate changes slowly while both optical counts fall

We aligned the one-second records from the SPIN ice chamber by UTC. The small and large channels count optical events below and above the nominal 2.5 µm boundary. The dry inlet column estimates the concentration above 100 nm from scanning measurements. It cannot resolve a pulse lasting a few seconds.

| 23 February UTC | Dry inlet per cm³ | Small per cm³ | Large per cm³ | Ice saturation ratio |
| --- | ---: | ---: | ---: | ---: |
| 16:19:58 | 11,440 | 79.93 | 55.17 | 1.394 |
| 16:20:03 | 11,463 | 63.16 | 35.22 | 1.386 |
| 16:25:07 | 12,651 | 68.90 | 59.78 | 1.439 |
| 16:25:17 | 12,687 | 48.80 | 7.44 | 1.452 |
| 16:25:28 | 12,721 | 63.74 | 43.81 | 1.450 |

*Each row has a complete size record. Counts use the sampled volume before the authors’ correction. The two optical channels come from the same detector.*

In the first interval, small counts fell 21% and large counts fell 36%. Moving particles across the threshold alone would increase the smaller count. A uniform loss of particles would scale both counts together. From 16:25:07 to 16:25:17, the small-particle count fell to 71% of its starting value. Applying that fraction to the large-particle count gives 42.34 particles/cm³. We measured 7.44.

Slower growth could leave some particles too small for either channel. The interpolated inlet record leaves open a change in the supply of particles able to freeze.

## Separate wall readings improve predictions within each rising ramp

We fitted four linear models to the large-particle count on each date. The simplest used the ice saturation ratio at detection. The second included its values five and ten seconds earlier. The third used current saturation, the mean warm wall temperature and cold sensors C3, C4 and C7. The fourth added the temperatures five and ten seconds earlier. No optical channels or phase labels entered the predictors.

| Mean absolute error, particles/cm³ | 23 February, 517 seconds | 28 February, 479 seconds |
| --- | ---: | ---: |
| Current saturation | 13.29 | 15.78 |
| Saturation history | 12.47 | 15.73 |
| Current saturation and separate wall temperatures | 10.48 | 11.12 |
| Current saturation and wall history | 9.96 | 8.16 |

*Each fit excluded one 90-second clock block and 20 seconds on either side. Errors pool the omitted seconds, weighted equally. The models were fitted separately for each day. The second preparation differed in cooling history and coating.*

Although recent wall temperatures improved the overall prediction on 23 February, they increased the error in the first block. In `blocks.csv` from the [figure tables](data.md#redraw-the-figures-without-running-the-chamber), select day 23, mode `complete` and width 90. For block 0, dividing `absolute_error` by the 33 test seconds gives 3.86 particles/cm³ for `saturation` and 11.65 for `history`.

Block 2 carries more weight because it contains 89 test seconds. Across all eight blocks, sum the errors and divide by the total test count for each model. The two sums, 6,870.70 and 5,147.21, divided by 517 give the reported 13.29 and 9.96 particles/cm³.

We used the rising part of the first cold ramp at ice saturation ratios from 1.32 to 1.47. We removed filter periods, flow alarms, instrument errors and records missing pulse sizes. Within each training set we standardized each predictor and used ridge regression with penalty 10 on the sum of squared errors. The intercept was free and predictions could not fall below zero. The wall history improved on current saturation in six of eight blocks on 23 February and all eight on 28 February. The overall improvement persisted for 60- and 120-second blocks.

| Treatment of missing sizes on 23 February | Current saturation error | Wall history error |
| --- | ---: | ---: |
| Omit affected seconds | 13.29 | 9.96 |
| Use recorded sizes only | 17.53 | 11.63 |
| Assign every missing size to the large channel | 21.97 | 15.64 |

*Mean absolute errors in particles/cm³. Including incomplete records raises the sample from 517 to 605. Each treatment changes the training and evaluation data.*

For the [three displayed windows](index.md) we retained the reading at 16:20:00. We counted the pulses with recorded sizes and left out one unsized pulse. We withheld the entire interval between the bursts as well as both bursts and the dip, with a 30-second margin. We chose the tests after inspecting these windows, so the fit is exploratory. A controller cycle, a temperature gradient or another process synchronized with the wall could all make the readings informative.

## A single thermometer changes the first slope but misses the dip

The Particula reference calculation averages C3, C4 and C7. We replaced that average with each individual trace, shifting its mean over the first six temperature histories to match the reference. Each run kept the same particles, growth parameters and optical response.

| Cold wall input | First five-second change | First mean | Dip mean |
| --- | ---: | ---: | ---: |
| Measured counts | −19.95 | 46.57 | 6.96 |
| Three-sensor mean | +6.17 | 46.54 | 53.45 |
| C3 | −2.52 | 38.33 | 53.19 |
| C4 | +8.38 | 45.08 | 53.49 |
| C7 | +4.83 | 50.99 | 53.53 |

*All values are particles/cm³. The C3 trace reverses the sign at the cost of a lower first mean.*

## A constant humidity shift suppresses the wrong burst

We lowered the local ratio of vapor pressure to ice saturation pressure by the same amount throughout every simulated path. The perturbations are sensitivity tests. The shifts do not measure calibration error.

| Additional shift in ice saturation ratio | First mean | Second mean | Dip mean |
| --- | ---: | ---: | ---: |
| 0 | 46.54 | 36.81 | 53.45 |
| −0.04 | 21.31 | 12.04 | 52.46 |
| −0.08 | 5.12 | 2.52 | 38.37 |
| −0.12 | 0.95 | 0.44 | 12.98 |
| −0.16 | 0.15 | 0.07 | 2.75 |

*Means in particles/cm³. The last two shifts bracket the measured dip of 6.96 while predicting fewer than one particle/cm³ in the first burst.*

Doubling the integration from 512 to 1,024 steps moved every prediction in these eight cases by less than 0.03 particles/cm³. That check isolates time discretization. It leaves the assumed freezing law, flow paths and optical response uncertain. A direct humidity trace synchronized to the sample transit would test whether the exposure changed fast enough to account for the missing counts.

## Resolving cold spots improves the timing but misses the size of the drops

The three cold sensors in the reference calculation are among the coldest points on the wall. Applying their mean everywhere extends the time many particles spend in conditions favorable for freezing. Averaging the entire wall has the opposite problem. It smooths out the cold spots that can initiate freezing. We compared both approximations with a model that follows particles past each sensor row.

We used the [SPIN chamber schematic in Garimella et al., Figure 2](https://amt.copernicus.org/articles/9/2781/2016/amt-9-2781-2016.pdf#page=3) to place the sensors. Each path runs down the 1 m growth section at a fixed position across its 30 cm width. Along that path we sampled a distribution of positions in the 8 mm gap between the plates. Heat and water vapor diffuse across the gap as the air advances. The crystals then pass through a 25 cm evaporation section. We had no measurements of the individual particle paths or the gas humidity along them.

For this test we included both rising and falling ramps. We applied the same data quality rules as in the rising-ramp comparison. The detector measures optical size, so we also evaluated just the seconds classified as ice. That distinction changes the result on 23 February.

| Mean absolute error in particles/cm³ | 23 Feb, all 970 | 23 Feb, 235 ice | 28 Feb, all 972 | 28 Feb, 587 ice |
| --- | ---: | ---: | ---: | ---: |
| Cold-spot mean throughout | 29.94 | 15.55 | 26.27 | 20.57 |
| Area-weighted mean throughout | 12.97 | 39.05 | 21.72 | 34.81 |
| Spatial model | 15.30 | 22.62 | 12.80 | 15.08 |
| Fraction fitted from average conditions | 13.66 | 25.13 | 14.37 | 17.86 |
| Fraction fitted with separate cold sensors | 10.26 | 19.05 | 8.67 | 12.49 |

*All three physical runs use the same transit times, evaporation treatment and dry population on each date. The two fits multiply the cold-spot prediction by a fraction between zero and one. The fits use the opposite ramp for 23 February and train on 23 February for the 28 February comparison.*

On 23 February the area average predicts just 4.8 large particles/cm³ across the complete record, compared with 14.1 measured. That low prediction works well during quiet periods. It misses many bursts. Resolving the cold spots improves on the area average during ice-labeled seconds on both dates. Compared with the cold-spot mean, it makes the ice-only error worse on 23 February and better on 28 February.

The spatial model also changes too slowly. Across 456 overlapping five-second intervals on 28 February with six complete ice-labeled readings, the mean absolute change was 10.22 particles/cm³. The cold-spot mean gave 0.59, the spatial model 2.18 and the separate-sensor fit 8.70. The correlation of signed changes with measurements rose from 0.08 to 0.50 and 0.77, respectively. These intervals share observations.

## Path choice alone cannot reverse the first trend

We compared the same 41 positions at the beginning and end of each [highlighted drop](index.md). On 23 February the simulated changes ranged from +4.71 to +9.29 particles/cm³, compared with −19.95 measured. On 28 February they ranged from −11.86 to −1.67, compared with −40.12 measured. Any fixed mixture of the tested paths must lie between their extremes. Moving the assumed rows 4 cm upstream or downstream or reversing the warm plate across the width preserved the sign on both dates. The largest modeled decline on 28 February across all four layouts was 14.05 particles/cm³.

Earlier temperatures carry information beyond the spatial calculation. For the four-second drop on 28 February, the fit using separate cold sensors predicts a decline of 17.6 particles/cm³. The fitted fraction could reflect changes in freezing, delivery to the detector or errors in the modeled exposure. The test is exploratory because we examined both dates while developing the model. It does not measure the fraction of particles that reached a cold spot.

[Chamber equations, inputs and replay](data.md)
