# A low-humidity fit underestimated how many freeze-dried grains formed ice at higher humidity

A little over one freeze-dried core in a hundred had to behave like bare zeolite to reproduce the central weak-humidity fit. At the highest humidity, that fitted fraction could supply little more than one active core per hundred even if every exposed core froze. Wagner et al. measured nearly ten. Whether a larger, randomly exposed fraction can fit the entire scan depends on two very small counts and how the instrument’s humidity errors align. The loss of activity after re-compaction is much better constrained. [Wagner et al., Figure 11a](https://publikationen.bibliothek.kit.edu/1000175796/155347733) · [Archived freezing spectra](https://doi.org/10.35097/e4xhczc6s8ebypv5)

## Fitting the weak rise missed most of the ice activity at higher humidity

The chamber instrument exposed aerosol to humid air for approximately ten seconds. Its active fraction for coated zeolite used the roughly 400 nm mineral-containing mode as the denominator. A separate, smaller pure-organic mode was present. The authors excluded this mode from the coated-core denominator. Here the ice saturation ratio is vapor pressure divided by saturation vapor pressure over ice. A ratio of 1.16 corresponds to 16% supersaturation.

| Measured population at 228 K | Observations | First sampled ratio at ≥0.1% active | Humidity interval at that point |
|---|---:|---:|---|
| Bare zeolite | 40 | 1.073 | 1.052–1.097 |
| Pristine coated zeolite | 43 | None through 1.475 | — |
| Freeze-dried coated zeolite | 31 | 1.163 | 1.128–1.199 |
| Re-compacted coated zeolite | 51 | 1.269 | 1.220–1.316 |

The simplest exposure model assigns a fixed, randomly chosen fraction of mineral cores the measured bare response. The rest follow the pristine coating. Six weak-rise points within the common measured humidity range gave a central fit of 1.14% exposed. We kept that fraction fixed at the stronger rise. The bare measurements ended at a saturation ratio of 1.191, so the range below allows its activity to rise from its last measured value to 100%.

| Ice saturation ratio | Predicted active cores per 100, fixed 1.14% exposure | Freeze-dried active cores per 100 |
|---:|---:|---:|
| 1.170 | 0.244 | 0.181 |
| 1.220 | 0.288–1.162 | 1.841 |
| 1.260 | 0.292–1.166 | 4.958 |
| 1.318 | 0.293–1.168 | 9.643 ± 2.893 |

The freeze-dried column interpolates the measured spectrum at the first three settings. The last entry is Wagner’s strongest measured point and its ±30% fraction uncertainty. These are responses per 100 mineral particles sampled in the chamber. Predicting ice per litre of cloud also requires mineral number, vapor supply and the exposure history.

## Two rare counts and the humidity calibration constrain random exposure

The two lowest freeze-dried measurements reported 0.013 and 0.040 active cores per 100. If those values are quantitative, an exposed population representative of bare zeolite cannot produce both the weak and strong rise. We let every observation move throughout its reported humidity and fraction uncertainty and allowed any nondecreasing continuation of the bare spectrum. A threshold-selected subset permits preferential exposure of cores that originally froze only at higher humidity.

| Assumption about the exposed population | Freeze-dried points used in full scan | Feasible exposed cores per 100 on weak rise | Feasible exposed cores per 100 on full rise |
|---|---:|---:|---:|
| Random subset of bare cores | 31 | 0.50–2.35 | None |
| Random subset, omit two below-onset counts | 29 | 0.50–8.83 | 6.68–8.83 |
| Subset selected by original bare freezing threshold | 31 | 0.50–95.16 | 6.68–91.42 |

Omitting those counts is a sensitivity test. The archive lacks the raw counts and time-matched blanks needed to decide it. All pristine fractions are below onset. Three pairs of pristine measurements conflict slightly with monotonicity even across their reported uncertainties, so the fits use the individual pristine upper limits. Allowing an extra 0.000005 on either side of each pristine fraction gives the same rounded whole-scan ranges.

The surviving random fit makes a testable prediction for bare zeolite. It requires at least 75.7% of bare cores to be active at the strongest freeze-dried setting, versus 23.48% at the last available bare measurement. It also needs sufficient freedom for adjacent humidity estimates to move relative to one another. On central humidity scales, both preferential exposure and shifted thresholds can reproduce the spectrum. The chamber did not track a single core from its original threshold to its newly exposed state.

| Additional constraint or alternative | Result |
|---|---|
| Use a constant or linearly varying humidity bias within each scan | No random subset fits the entire rise, even after omitting the two rare counts |
| Limit adverse relative error between the two humidity scales to 0.05 in saturation ratio | Weak data allow at most 4.24% representative exposure, below the required 6.68% |
| Raise exposed cores’ thresholds by 0.075 in ice saturation ratio, central humidities | A representative subset of 11.80–12.64% fits |
| Reconstruct wall temperatures and ice-lining gap in a steady counter-flow model | None of 1,201 tested scan pairs within the humidity limits fits the full random mixture. Predicted near-wall flow reversal limits that reconstruction. |

## At the freeze-dried peak, re-compaction left at most 7.32% of the earlier activity

At a higher humidity, the re-compacted particles still supplied much less ice than the freeze-dried particles. Even the lower humidity limit of the re-compacted point exceeds the upper limit of the freeze-dried point. If activity is nondecreasing with humidity, the later, more humid measurement therefore bounds re-compacted activity at the actual humidity of the freeze-dried peak.

| Measured state | Central ice saturation ratio | Reported humidity interval | Active per 100 cores | Adverse fraction limit per 100 |
|---|---:|---:|---:|---:|
| Freeze-dried | 1.31774 | 1.26355–1.36951 | 9.643 | ≥6.750 |
| Re-compacted | 1.44307 | 1.37514–1.50524 | 0.380 | ≤0.494 |

Dividing 0.494 by 6.750 leaves at most **7.32% of the earlier activity**. For equal inventories of 100 mineral cores per litre, the difference is at least 6.26 active cores per litre.

Could the most active cores simply have disappeared between scans? Start with 100 cores, including 6.750 active ones at the lower bound. Losing *x* active cores leaves 6.750 − *x* active among 100 − *x* remaining. To reach the re-compacted upper bound, the ratio (6.750 − *x*) / (100 − *x*) must fall to 0.00494 or less. That requires losing at least **6.29% of the starting population** even if every missing core was active. Any inactive cores lost along with them would raise the required total loss. A count of all mineral cores before and after processing would help test that explanation.

A bare scan extending through the strongest freeze-dried setting would test the required 75.7% activation directly. Recovering wall-temperature histories and time-matched blanks would establish how much weight to give the two rare counts. Until then, the measured coating-specific curves can seed a cloud simulation, while a numerical estimate of the fraction of cores exposed remains model-dependent. [Cloud experiment](cloud-physics.md) · [Study overview](index.md) · [Data and replay](data.md)
