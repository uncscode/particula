# Why did the limonene chamber count fall while Particula predicted a rise?

![Over five seconds the measured count falls from 55 to 35 particles per cm³ while Particula rises from 43 to 49.](../../../images/limonene-ice/toc.svg)

Rapp and colleagues exposed sulfate seeds to limonene oxidation products and passed the mixture through a humid chamber near −45 °C. In five seconds the concentration above the 2.5 µm threshold fell from 55 to 35 particles/cm³. Our Particula simulation matched the average across those six samples but rose from 43 to 49. A statistical fit to the wall temperatures captured the decline. Five minutes later both models missed a deeper dip. The detector counted just 7 large particles/cm³ while Particula predicted 53. At that point the archived classifier labeled the signal as water uptake. The discrepancy limits what the counts can tell us about which particles froze.

## The onset measurement combines two bursts

[Rapp et al. (2026), Figure 3 and section 5.2](https://acp.copernicus.org/articles/26/16957/2026/) asked how organic material affects ice formation at cirrus temperatures. They found evidence that organic coatings helped sulfate particles freeze. Few separate organic particles appeared to form in the limonene experiments. Even a small population could matter because the authors used a 0.5% ice fraction as their onset threshold.

We followed the first humidity ramp near −45 °C on 23 February 2024. Partially neutralized sulfate particles had passed through a reactor with limonene oxidation products. At onset the vapor pressure was 1.371 times the equilibrium vapor pressure over ice. The authors’ analysis sorted ice-labeled samples by saturation before taking a moving median. The two groups of samples in the eleven-point window began 58 seconds apart. Reading them in clock order reveals changes the median hides.

| Comparison at onset | Measured | Particula |
| --- | ---: | ---: |
| Median of eleven samples after the authors’ correction, particles/cm³ | 66.21 | 59.68 |
| Change across the first six samples before correction, particles/cm³ | −19.95 | +6.17 |

*The correction multiplies counts by 1.4. The median summarizes the selected samples. For onset the authors used a moving median of fractions, each with the number of dry particles above 100 nm as its denominator.*

## Matching the first mean misses the later drop

We used the [archived detector records](https://doi.org/10.5281/zenodo.24511465) to compare what the instrument could see with what a growing ice particle could produce. The simulation exposes a fixed population of potential ice particles to humidity calculated from the wall temperatures. Particula supplies gas properties and heat and mass transfer. A chamber model adds a freezing probability, shared water vapor and an optical threshold. We used the first six counts and their size distribution to set the response.

![Three windows compare measured large particles with Particula and a statistical fit to wall temperatures. Only the wall fit follows the first decline. Both models miss the dip.](../../../images/limonene-ice/timing.webp)

*Large optical particles per cm³ before the 1.4 correction on 23 February. Points show sampled seconds. Lines join them across gaps. The wall fit uses other parts of this ramp. The dip was selected to challenge the model.*

| Mean large particles/cm³ | Measured | Particula | Wall history fit |
| --- | ---: | ---: | ---: |
| First burst, six samples | 46.57 | 46.54 | 43.18 |
| Second burst, five samples | 45.24 | 36.81 | 36.30 |
| Later dip, six samples | 6.96 | 53.45 | 27.74 |

The chamber model had 53.97 potential ice particles/cm³. At the high saturation during the dip, almost all reached the modeled detection threshold. In the instrument, all six samples carried the label *water uptake*. A large optical signal alone cannot establish ice phase. We kept those samples to test the detector prediction and excluded them from the onset calculation.

## Individual wall readings recover part of the timing

The cold wall did not warm uniformly. Over the first five seconds, sensor C3 warmed by 0.26 °C while C4 cooled by 0.07 °C. A statistical fit using the individual readings and their recent history predicted a fall of 20.4 particles/cm³. On withheld intervals of the same ramp, adding the wall readings reduced the average error from 13.29 to 9.96 particles/cm³. On 28 February the error fell from 15.78 to 8.16 particles/cm³. Using C3 alone in the physical simulation recovered only 2.5 particles/cm³ of the initial fall. The other two sensors gave a rise.

The [timing tests](methods.md) show why a single humidity correction fails. Lowering the simulated humidity enough to approach the dip almost eliminated the first burst. The wall readings reveal when the chamber response changes, but we still lack a measurement of the humidity each particle experienced.

## The counts leave the source of the ice open

A sulfate particle with an organic coating and a separate organic particle of the same size give identical counts if we assign them the same freezing and growth laws. To test where their supplies might differ, we simulated changing the sulfate concentration while holding the condensable vapor supply fixed. A modeled inlet preferentially passed particles larger than 280 nm.

| Sulfate supply relative to the original | Coated sulfate freezes | Separate organics freeze |
| --- | ---: | ---: |
| 80% | 34.68 | 48.85 |
| 100% | 42.72 | 42.72 |
| 120% | 50.51 | 34.49 |

*Simulated median counts per cm³ after the 1.4 correction. The paper did not perform these treatments. We matched the susceptible populations by size at 100% supply.*

More sulfate provides more potential sulfate parents. In the separate-organic scenario the added seeds compete for vapor, leaving fewer large organic particles. A change in vapor production or coating thickness could weaken that contrast. Until we can reproduce the timing, the direction of change is the more useful target for a new experiment.

First, repeat the ramp with a time-stamped tracer pulse and fast humidity measurements along the particle path. Check whether the low count recurs at the same stage of the wall cycle. Then collect the residues of verified ice crystals and test for sulfate alongside dry-particle blanks. That measurement would address composition directly.

[Replay the comparison and download the data](data.md)
