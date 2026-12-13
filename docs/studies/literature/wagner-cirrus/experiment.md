# Optical path length and instrument drift set the power of a paired-cloud experiment

Measure ice mass and direct-beam transmission through the same cloud as dry air enters. In the simulated pair, the cloud seeded with freeze-dried particles retained less ice after 15 minutes, yet its many small crystals still blocked more light than the crystals grown on re-compacted particles. Aircraft measurements give a reason to look for this effect. They also show why a mass measurement alone would be hard to interpret. [How the two crystal populations developed](cloud-physics.md)

## Aircraft measurements favor an estimate that retains crystal area

On 13 of 15 INCA flight dates, accounting for the area that cirrus crystals presented to the beam improved the estimate of extinction at 804 nm. We compared two estimates against a separate instrument, a polar nephelometer that measured scattered light. One estimate assigned all the ice to equal-sized spheres at the number concentration measured by the particle probes. The other used the probes’ area-based effective diameter. The latter diameter incorporates the probes’ own extinction estimate, so the independent check comes from the nephelometer. [Gayet et al., INCA aircraft measurements](https://doi.org/10.1029/2004JD004803) · [Instrument dictionary, pp. 5–6](https://www.pa.op.dlr.de/inca/data/data/README%20for%20INCA%20data%20files_vers4.pdf)

| Optical comparison near 228 K | Equal-sized spheres | Area-based estimate |
|---|---:|---:|
| Median estimated / measured extinction across 6,054 one-second samples | 2.49 | 0.98 |
| Flight dates with smaller typical absolute log error | 2 of 15 | 13 of 15 |

Each date contributed one median paired improvement in error. Across dates, the typical reduction in absolute extinction error was 0.41 km⁻¹. The exploratory two-sided sign test gives *p* = 0.0074 if flight dates are independent. If only the two field campaigns are independent, both favor the area estimate and *p* = 0.50. The flights support measuring the crystal size distribution alongside mass. They did not track the coating histories of the particles that formed those crystals. [Flight selection and data sources](data.md)

## At 15 minutes, 12 pairs on a 707 m path gave 81% power to detect less ice and greater attenuation together

Each experimental pair would expose a fresh freeze-dried and re-compacted preparation to the same dry-air pulse. In the nominal simulation, both began at 228 K with 0.50 mg/m³ of suspended ice. Half the air was replaced over 20 minutes with air at 50% relative humidity over ice. At minute 15 the freeze-dried cloud retained 0.02468 mg/m³ and the re-compacted cloud 0.04468 mg/m³. The proposed test requires both a lower mass and a greater attenuation in the freeze-dried cloud. Power is the fraction of simulated experiments that detected both differences when the modeled effects were present.

| Physical path of the 804 nm beam | Extra attenuation in freeze-dried cloud (percentage points) | Independent pairs | Joint detection |
|---|---:|---:|---:|
| 707 m through a 500 m layer at 45° | 0.10894 | 12 | 81.0% |
| Same path | 0.10894 | 24 | 94.8% |
| 10 m | 0.001542 | 256 | 4.94% |
| 10 m with higher optical precision | 0.001542 | 24 | 81.3% |

Shortening the beam from 707 m to 10 m left an optical signal of only 15.4 parts per million of incident light. The first three designs assume independent Gaussian errors with paired standard deviations of 0.020 mg/m³ in mass and 0.100 percentage points in attenuation. Each campaign also shares a residual offset between coatings, with standard deviations of 0.004 mg/m³ and 0.020 points. Repeating a pair reduces random error in the mean, while the offset persists. The final design assumes optical standard deviations of 20 parts per million per pair and 4 parts per million in campaign drift.

At 12 long-path pairs, 81,009 of 100,000 simulated experiments detected both nominal effects (95% Monte Carlo interval 80.76–81.25%). When only one effect was present and large, the false detection rate stayed below 4.7% for either missing effect. These results assume the model’s nominal mass and attenuation contrasts recur and the instruments achieve the stated precision.

Losing large crystals at the mass inlet could reverse the apparent ordering even with a precise balance. With complete collection, the re-compacted cloud carried 0.0200 mg/m³ more ice. An ideal inlet that excluded crystals with volume-equivalent radius of 100 µm or larger would report 0.0024 mg/m³ less. Counting variability alone requires at least 435 L of sampled air per coating per pair for the assumed mass precision. A pilot should measure collection efficiency across this size range and track differential optical drift over the intended path.

## At 20 minutes, 48 pairs met the power target across the tested calibrations

Two freezing laws can match a short chamber scan and diverge over a cloud’s lifetime. In one, each particle has a fixed freezing threshold. In the other, 30% of the population is susceptible and the chance of freezing accumulates with exposure. The proposed test compares mean transmission at minute 20, freeze-dried minus re-compacted. Here the cloud conditions vary across independent pairs. Within each pair the two coatings share the starting ice mass, the fraction of air replaced and the humidity of the entering air. Three chamber calibrations test how uncertainty in the humidity and activated counts could affect the result. [Freezing and cloud assumptions](cloud-physics.md)

Forty-eight pairs were the smallest tested design that reliably distinguished these two laws on the 707 m path. The one-sided rule favors time-dependent freezing when the mean paired transmission difference exceeds +0.05184 percentage points. It assumes a paired optical standard deviation of 0.10 points and allows a persistent differential bias of up to ±0.02 points. We set the bias in the least favorable direction for each law. Each simulation bank provided 128 cloud histories, resampled into 30,000 experiments per law and calibration.

The bias limit matters even if all 48 pairs are independent. Averaging reduces the instrument’s random contribution to the standard deviation of the mean from 0.10 to about 0.0144 percentage points (0.10 divided by the square root of 48). A +0.02-point offset shared by every pair shifts the mean by the full +0.02 points. That offset favors a false detection under fixed thresholds. An offset of −0.02 points can mask a real signal under time-dependent freezing. A pilot therefore needs to check the optical offset between coating treatments over the full campaign as well as the scatter across pairs.

| Independent pairs | Lowest power across calibrations in screening | Lowest power in a fresh replication | Highest false-positive rate in the replication |
|---|---:|---:|---:|
| 16 | 52.4% | 54.6% | 2.38% |
| 32 | 77.1% | 79.5% | 2.18% |
| 48 | 88.5% | 90.1% | 1.75% |

At 48 pairs the least favorable calibration gave 27,023 detections in 30,000 fresh campaigns (95% Monte Carlo interval 89.73–90.41%). The corresponding minimum power across three independent banks ranged from 88.5% to 97.9%. Allowing 0.05 points of persistent differential bias reduced fresh-replication power to 4.12% after recalibration. On a 10 m beam, 48 pairs reached 91.2% only at the most precise settings tested, a paired standard deviation of 0.0014 points and a bias bound of 0.00028 points.

An independent freezing measurement at the same humidity after 10 and 60 seconds would test the duration assumption directly. Additional freezing during the longer exposure would favor a time-dependent treatment. Measuring the size distribution and direct beam during a matched dry-air pulse would then test how far that difference survives into the cloud. [Study overview](index.md)
