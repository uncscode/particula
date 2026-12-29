# Heavy soot in an Arctic cloud puts a ceiling on size-selective capture

![Soot measured below an Arctic cloud provides the model input. Selecting the largest cores first captures 31.5% of detected cores and 87.4% of their mass.](../../../images/arctic-soot-selection/toc.svg)

Zanatta and colleagues found unusually heavy black-carbon cores near the base of Arctic clouds. Did droplets collect soot-bearing particles and leave larger cores when they evaporated, or did the cloud preferentially capture particles that were already large? We tested the second explanation with Particula. Ice-rich cloud samples on 4 June 2017 carried 12.26 femtograms (fg) of soot per detected core. Starting with the authors’ below-cloud size spectrum and giving the largest cores first access, we could reach that mean by capturing at most **31.5% of incoming detected cores**. Those cores carried 87.4% of the incoming soot mass. Allowing for uncertainty in the spectra and mixing air from above and below the cloud raised the ceiling to 45.6%. If a tracked source fell within that broader envelope and more than 45.6% of its detected cores were recovered at 12.26 fg/core, selection alone could not supply the observed soot mass. [Zanatta et al., 2023](https://doi.org/10.5194/acp-23-7955-2023)

## What made the soot near cloud base unusual?

During four June flights northwest of Svalbard, the Polar 6 aircraft sampled droplets and ice crystals. The cloud inlet evaporated or sublimated their water, and a soot photometer measured the refractory black carbon left behind. In the authors’ vertical profiles, cores larger than about 400 nm accounted for 62% of soot mass near cloud base and 36% near cloud top. We recovered 61.7% and 36.0% by reading the size bins in their Figure 7. Excluding the bin containing saturated signals still left a greater large-core share at cloud base. [Published spectra and measurement methods](https://acp.copernicus.org/articles/23/7955/2023/)

*Table 1. Share of residual soot mass in bins centred above 400 nm, pooled across four flights. The final column recalculates the share after removing the bin that includes saturated signals.*

| Cloud layer | Reported in Figure 7 | Recovered from the bins | Final bin excluded |
| --- | ---: | ---: | ---: |
| Lowest quarter | 62% | 61.7% | 33.1% |
| Highest quarter | 36% | 36.0% | 13.2% |

A drizzle drop can collect several soot-bearing droplets. If their cores join, evaporation could release a heavier core that enters another cloud particle. The authors raised this possibility. Preferential capture offers a simpler explanation with a different consequence: it can increase the mean mass of the captured cores only by leaving enough smaller ones behind. A change in the soot population arriving at the cloud could also change the observed mean. [Zanatta et al., discussion of cloud processing](https://doi.org/10.5194/acp-23-7955-2023)

## How many cores could size selection deliver?

We used the authors’ Figure 3 to reconstruct the soot mass and relative number of cores in 15 size bins for each source population. With equal capture probability at every size, the captured mean would stay at 4.42 fg/core for the below-cloud source. Particula then tracked two populations, the cores incorporated into cloud particles and the cores left behind. Assigning the largest cores first gives selection its strongest possible advantage. At 31.5% capture the selected population reaches the 4 June mean of 12.26 fg/core. Taking more cores adds smaller ones and pulls the mean down. Applying the same test to the above-cloud spectrum gives a lower ceiling of 12.8%. [Published source spectra](https://acp.copernicus.org/articles/23/7955/2023/acp-23-7955-2023-f03-high-res.png) · [Reconstruct the calculation](check_selection.py)

![Capture ceilings for different measured soot means and for the resampling range of the 4 June mean.](../../../images/arctic-soot-selection/selection-ceilings.svg)

*Figure 1. Each ceiling is the largest fraction of incoming detected cores that can reach the measured mass per core. The higher the required mean, the fewer cores can be taken. Filled marks use bin-centre masses for the above- and below-cloud sources. Open diamonds allow source mixing, within-bin variation and uncertainty in reading the spectra. The lower panel varies the flight-wide target over its five-minute block resampling range.* [Download the numerical results](../../../../website/public/study-data/arctic-soot-selection/study.zip)

Smoother size preferences made the test more restrictive. For example, when we made the odds of capture proportional to core diameter squared, the below-cloud population could reach the measured mean at up to 21.5% capture. Across 40,000 allocations we varied how strongly capture favored large particles, the source spectrum, the assumed core size within each bin and the fraction taken. A separate mass-and-number optimization allowed any mixture of the two measured source spectra and the uncertainty in reading and placing the bins. It gave the 45.6% upper limit at the observed mean. The flight sampling mattered more: at the low and high ends of the resampled mean (7.05 and 18.31 fg/core), the corresponding limits were 84.5% and 28.6%.

These limits apply to the instrument’s detected cores and the source distributions used in the calculation. The published source spectra pool several flights. On a particular crossing, measuring both the incoming spectrum and the fraction of its cores recovered from cloud particles would turn the ceiling into a direct test.

## Did heavier soot track ice, or particular parts of the flight?

On 4 June, samples in the ice-rich class carried 12.26 fg/core against a reference of 3.61 fg/core at comparable height and liquid water. The comparison covered 99.8% of the ice-rich core abundance within our flight selection. Requiring a reference nearby along the track reduced the excess from 8.65 to 1.59 fg/core. That closer comparison covered only 34% of the abundance and missed many of the heaviest samples. [Four-flight comparison and sampling uncertainty](flight-comparisons.md#which-cloud-samples-had-a-reference)

*Table 2. Ice-rich soot on 4 June compared with three definitions of a reference. Coverage is the share of ice-rich core abundance with a usable reference. Excess is ice-rich minus reference mass per detected core.*

| Reference for each ice-rich sample | Coverage | Excess (fg/core) |
| --- | ---: | ---: |
| Comparable cloud height and liquid water across the flight | 99.8% | +8.65 |
| Nearby reference within 30 s and 2 km | 34.0% | +1.59 |
| Reference both before and after, within 30 s | 14.5% | −0.57 |

Which value goes into the capture calculation? Use the soot mass per core measured in ice-rich air before subtracting the reference. A cloud particle must carry the full mass of the core it captures. The excess in Table 2 tells us how much heavier that core is on average than one in the comparison cloud.

Take the samples with a flight-wide match and keep the below-cloud source and bin-centre masses from Figure 1 fixed. Samples with nearby controls averaged 6.32 fg/core, so the cloud could capture up to 67.4% of incoming cores by size selection alone. Those without a nearby control averaged 15.34 fg/core, limiting capture to 24.2%. The local comparison thus misses the group that places the tighter limit on selection. [How the choice of controls changes the sample](flight-comparisons.md#which-cloud-samples-had-a-reference)

At the strongest five-minute peak, satellite lidar placed a liquid-phase cloud top near 394 m, and the aircraft camera recorded 27 rimed ice particles. The inlet was then collecting cloud particles with a lower cutoff of 21–23 µm. A second heavy-soot interval occurred at the usual 10 µm setting. Restricting the flight comparison to the standard setting and matching height, liquid water, CO and CO₂ still gave 7.14 fg/core against 3.49 fg/core, or 2.05 times the reference, with a five-minute block resampling range of 1.18–3.43. Those observations covered 62.3% of the ice-rich core abundance at that setting. The images document riming in the cloud. The photometer and camera sampled different particles. [Ice-particle imagery](https://doi.org/10.1594/PANGAEA.902611) · [Inlet settings](https://doi.org/10.1594/PANGAEA.900415) · [Satellite overpass](flight-comparisons.md#what-did-the-aircraft-fly-through)

The amount of ice along the flight track gave a weaker process constraint. Within ice-rich air, doubling local ice water gave a fitted soot multiplier of 0.98 (0.67–2.05). Regions in the highest quarter of small-crystal number accounted for about half the observed excess. Brief spikes in larger-crystal number accounted for only 2.5% when a spike meant twice the surrounding 31-second mean. Simply concentrating crystals with the same mix of soot cores would raise soot mass and core number together, leaving mass per core unchanged. An eddy could raise that ratio if it preferentially transported crystals carrying heavier cores or gave cloud processing time to change the cores. Only three quality-screened turbulence windows overlapped the matched soot observations. The flight locates heavier soot in some ice-rich regions, while its measurements leave open how long those particles spent there or whether eddies delivered them. [Crystal-number and turbulence comparisons](flight-comparisons.md#did-short-ice-spikes-carry-the-excess)

## Could the captured cores account for soot leaving the cloud?

A separate descent near 10:44 UTC let us try the inventory test in the other direction. Two cloud observations containing soot averaged 40.10 fg/core at a 22 µm hydrometeor cutoff. About 14 minutes later, five clear-air observations at a wind-adjusted distance within 3 km averaged 0.96 fg/core. We tried two earlier below-cloud measurements of the source population, with incoming means of 3.04 and 2.79 fg/core. Whether that air fed the descent is unknown.

Suppose the parcel loses cores with the measured cloud-residual mean and the others return to the air unchanged. For each candidate source, the measured decline would require removing a slightly larger share of cores than size selection could supply.

*Table 3. Conditional number budget for the descent. Both fits use the same cloud mean of 40.10 fg/core and the same later clear-air mean of 0.96 fg/core. Percentages are shares of incoming detected cores.*

| Earlier source assumption | Incoming mean (fg/core) | Removal needed | Maximum from size selection |
| --- | ---: | ---: | ---: |
| Both cloud probes indicate clear air | 3.04 | 5.30% | 4.87% |
| Droplet probe indicates clear air | 2.79 | 4.67% | 4.07% |

Removing the heavier of the two cloud observations changes the cloud mean to 0.71 fg/core, too low for removal of those cores to explain the decline. The inferred removal rate therefore depends on which cloud observations represent the departing particles. [One-sided fits, source choices and flow sensitivity](flight-comparisons.md#how-sensitive-were-the-incoming-and-outgoing-legs)

## What would distinguish selection from a change in the cores?

The most informative next flight would measure the incoming soot number and size distribution, then measure both quantities in cloud particles and in the hydrometeors leaving the same tracked layer. Radar and lidar can locate the layer, as a coordinated flight on 2 June demonstrated. That day, matching distance below the lidar cloud top changed the soot excess by only 0.28 fg/core on the same samples, smaller than the sampling uncertainty. Simultaneous, characterized inlet cutoffs would show which sizes of droplets and crystals carried the heaviest cores. [Two-aircraft cloud-depth test](flight-comparisons.md#did-depth-below-cloud-top-explain-the-difference)

Once air-mass continuity, dilution and inlet transmission are constrained, the deciding measurement is the **fraction of incoming detected cores recovered at the observed mass per core**.

*Table 4. How a future crossing could test size selection. Both outcomes assume the same tracked air mass and a ceiling calculated from its measured incoming spectrum.*

| Observation at the measured soot mass per core | Process implication |
| --- | --- |
| Recovered fraction exceeds the ceiling, including measurement uncertainty | Selecting unchanged incoming cores cannot supply enough heavy cores. Test whether collection joins soot cores during cloud processing. |
| Recovered fraction is at or below the ceiling | Size-selective capture remains feasible. Compare the measured residual size spectrum with the size-by-size inventory to test which cores entered the cloud. |

## Reproduce the study

The [worked calculation](check_selection.py) starts with the digitized spectrum. The [compressed study download](../../../../website/public/study-data/arctic-soot-selection/study.zip) includes the synchronized observations, extraction and model code, and numerical results behind the figures.

| To reproduce | Start here | Check against |
| --- | --- | --- |
| Nominal capture ceiling | Worked calculation and the Figure 3 source spectrum | 31.5% of cores and 87.4% of soot mass |
| Four-flight comparison | `observations.csv` and `study.py` in the download | 4 June ice-rich and reference means of 12.26 and 3.61 fg/core |
| Figures, source mixtures and conditional fits | `FIGURE-DATA.md` and `README.md` in the download | Plotted spectra, capture ceilings and both descent budgets |
