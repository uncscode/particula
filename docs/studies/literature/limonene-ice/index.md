# Why did the limonene chamber count fall while Particula predicted a rise?

![Over five seconds the measured count falls from 55 to 35 particles per cm³ while Particula rises from 43 to 49.](../../../images/limonene-ice/toc.svg)

Rapp and colleagues passed sulfate seeds exposed to limonene oxidation products through a humid chamber near −45 °C. In five seconds the detector count above 2.5 µm fell from 55 to 35 particles/cm³. Our Particula simulation matched the mean of those six samples but predicted a rise from 43 to 49. Could particles passing different cold spots explain the reversal? We reconstructed the temperature and vapor conditions along 41 paths. Every path still gave a rise. In a second experiment all 41 gave a decline, but even the steepest fell short of the measured drop. The recent wall temperatures help predict when the count changes. We still cannot infer which particles froze from that timing alone.

## The onset measurement combines two bursts

[Rapp et al. (2026), Figure 3 and section 5.2](https://acp.copernicus.org/articles/26/16957/2026/) asked how organic material affects ice formation at cirrus temperatures. They found evidence that organic coatings helped sulfate particles freeze. Few separate organic particles appeared to form in the limonene experiments. Even a small population could matter because the authors used a 0.5% ice fraction as their onset threshold.

We followed the first humidity ramp near −45 °C on 23 February 2024. Partially neutralized sulfate particles had passed through a reactor with limonene oxidation products. At onset the vapor pressure was 1.371 times the equilibrium vapor pressure over ice. The authors’ analysis sorted ice-labeled samples by saturation before taking a moving median. The two groups of samples in the eleven-point window began 58 seconds apart. Reading them in clock order reveals changes the median hides.

| Comparison at onset | Measured | Particula |
| --- | ---: | ---: |
| Median of eleven samples after the authors’ correction, particles/cm³ | 66.21 | 59.68 |
| Change across the first six samples before correction, particles/cm³ | −19.95 | +6.17 |

*The correction multiplies counts by 1.4. The median summarizes the selected samples. For onset the authors used a moving median of fractions, each with the number of dry particles above 100 nm as its denominator.*

Why does the sample at onset fall below 0.5%? At 16:20:56 UTC the corrected large-particle concentration was 46.23 particles/cm³ and the dry inlet supplied 11,743 particles/cm³ above 100 nm. That gives 0.394% for that second. The threshold applies to the median of eleven fractions, which reaches 0.578%.

Use the first eleven `sec` entries in [the archived settings](data.md#recover-the-measurements) (`settings.json`). Divide each corrected concentration by the dry count for that second before taking the median. The onset sample lies at the center of the window in the authors’ original saturation order. It comes seventh in clock order and first if you sort those eleven readings by the recalculated saturation `s`.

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

## Every tested path rises during the first drop

The chamber has cold spots near its refrigeration lines. [Rapp et al., section 2.6](https://acp.copernicus.org/articles/26/16957/2026/) describe how the cooling cycle affects freezing. We used the one-second readings at 16 positions on each plate to follow particles down the chamber and through the evaporation section. We kept the freezing law and optical response fixed.

For the approximate layout we derived from the published schematic, all 41 paths predicted increases on 23 February. The smallest was 4.7 particles/cm³ while the detector lost 20. On 28 February, the detector lost 40 in four seconds. The largest simulated drop with that layout was 11.9.

![On 23 February every path predicts a rise. On 28 February all paths predict a smaller decline than measured. The fitted exposure follows more of each drop.](../../../images/limonene-ice/spatial.webp)

*Above, gray shading marks the comparison intervals. The dashed line applies the mean of three cold spots throughout the chamber. Orange follows the measured wall pattern. Purple scales the dashed prediction by an exposure fraction fitted from earlier sensor readings. Below, each orange curve shows the change across 41 paths between the C4 and C5 sides of the plate. The band spans four assumed sensor layouts.*

Giving more weight to one path cannot bridge either gap if the weights stay fixed during each drop. The stream could shift between paths, or freezing could respond more sharply to local conditions than the model allows. The [timing tests](methods.md) compare those paths with a fit that lets the exposed fraction change over time.

## The counts leave the source of the ice open

A sulfate particle with an organic coating and a separate organic particle of the same size give identical counts if we assign them the same freezing and growth laws. To test where their supplies might differ, we simulated changing the sulfate concentration while holding the condensable vapor supply fixed. A modeled inlet preferentially passed particles larger than 280 nm.

| Sulfate supply relative to the original | Coated sulfate freezes | Separate organics freeze |
| --- | ---: | ---: |
| 80% | 34.68 | 48.85 |
| 100% | 42.72 | 42.72 |
| 120% | 50.51 | 34.49 |

*Simulated median counts per cm³ after the 1.4 correction. The paper did not perform these treatments. We matched the susceptible populations by size at 100% supply.*

More sulfate provides more potential sulfate parents. In the separate-organic scenario the added seeds compete for vapor, leaving fewer large organic particles. A change in vapor production or coating thickness could weaken that contrast. Until we can reproduce the timing, the direction of change is the more useful target for a new experiment.

Repeat the ramp at a different refrigeration cycle period while holding the mean humidity and flow steady. Measure local humidity and track a tracer pulse across the chamber. A count minimum that follows the cooling cycle while tracer delivery stays steady would favor a thermal explanation. Then collect the residues of verified ice crystals and test for sulfate alongside dry-particle blanks. That measurement would address composition directly.

[Replay the comparison and download the data](data.md)
