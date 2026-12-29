# What the four Arctic flights let us compare

The ACLOUD aircraft sampled the soot left when cloud droplets evaporated or ice crystals sublimated. We combined soot, liquid-water and ice measurements from 2, 4, 5 and 8 June 2017 to ask when the heavy soot in the [size-selection study](index.md) appeared, what air might have supplied it, and what evidence there was for processing within cloud. The published case-by-case time mask is unavailable. Applying the flight-specific height ranges read from the supplement retained 313 minutes of cloud sampling, compared with 197 minutes in the supplement. The comparisons below use that public selection. [Soot archive](https://doi.org/10.1594/PANGAEA.899937) · [Original supplement](https://acp.copernicus.org/articles/23/7955/2023/acp-23-7955-2023-supplement.pdf)

## Which cloud samples had a reference?

We first reproduced the published vertical contrast, pooling the four flights. Much of the near-base soot mass came from large cores. Bins centred above 400 nm contained 61.7% of soot mass in the lowest quarter of cloud and 36.0% in the highest. When the bin containing saturated signals was omitted, the respective shares were 33.1% and 13.2% of the remaining mass.

![Soot mass distributions near cloud base and cloud top. A greater share of soot mass appears in the largest bins near cloud base.](../../../images/arctic-soot-selection/vertical-spectra.webp)

*Figure 1. The two mass spectra were digitized from Figure 7 of Zanatta et al. (2023), CC BY 4.0. The last size bin includes signals assigned the photometer's saturation mass. Each profile pools data across four flight dates.* [Original Figure 7](https://acp.copernicus.org/articles/23/7955/2023/acp-23-7955-2023-f07-high-res.png)

For the Particula flight comparison we classified a three-second sample as ice-rich when the aircraft imaging probe retrieved at least 0.01 and below 1 g/m³ of ice water. The control samples contained liquid droplets and had zero retrieved ice water. Small crystals sometimes appeared in the independent scattering probe even when the imaging probe returned zero. Within each flight, height quartile and liquid-water group, we divided the control soot mass by its core number and applied this reference to the observed core abundance in ice-rich samples.

![Flight-specific soot contrasts and block resampling ranges, with the effect of restricting the 4 June reference to closer observations.](../../../images/arctic-soot-selection/flight-comparison.webp)

*Figure 2. Ice-rich minus reference soot mass per detected core was positive in all four flight averages. Ranges show the central 95% from resampling five-minute blocks. The nearby and two-sided 4 June comparisons retain different portions of the ice-rich population.*

All four flights had a positive mean excess. Only on 4 June did the central 95% range of the excess stay above zero across both resampling seeds and all three block lengths (two, five and ten minutes). How much of that excess would we see if we could compare ice-rich and reference air side by side? We looked for controls within 30 seconds, 2 km horizontally and 15 m vertically, with liquid water within a factor of 1.5.

Most of the drop in the excess came from which ice-rich samples we could keep. Read the first two rows with the same flight-wide matching rule, then compare the last two rows on the same ice-rich samples. All three columns give soot mass in fg per detected core.

| Ice-rich samples and choice of control | Observed | Reference | Excess |
| --- | ---: | ---: | ---: |
| All with a flight-wide match | 12.26 | 3.61 | +8.65 |
| Only those with a nearby match, still using the flight-wide reference | 6.32 | 3.45 | +2.87 |
| Same subset, using nearby controls | 6.32 | 4.73 | +1.59 |

Restricting the samples reduced the excess by 5.78 fg/core. Changing the controls accounted for another 1.28 fg/core. Among the ice-rich samples with a flight-wide match, those without a nearby control averaged 15.34 fg/core.

Requiring a control both before and after each observation narrowed the comparison to 48 ice-rich samples. Together they represented 14.5% of the flight’s ice-rich core abundance. Weighting each sample by its core abundance gave a mean of 5.11 fg/core. The reference means before and after were 8.64 and 2.73 fg/core. Taking their midpoint before rounding gives 5.68 fg/core, so the excess becomes −0.57 fg/core. This reversal tells us little about the heavier samples for which we had no nearby control.

To check the calculation, select 4 June in `overlap-decomposition.csv` and the 30-second row for that day in `bracketing.csv` in the [study download](../../../../website/public/study-data/arctic-soot-selection/study.zip).

## What did the aircraft fly through?

The strongest five-minute interval on 4 June coincided with an opaque cloud layer. Four nearby CALIOP satellite profiles placed its liquid-phase top at 394–424 m above sea level. The aircraft imager recorded 406 particles during the 09:35–09:40 UTC interval, including 27 marked as rimed ice. These crystal images establish that droplets had frozen onto ice. The cloud inlet and imager sampled separate particles, so an image alone cannot establish the history of a particular soot core. [PHIPS measurements](https://doi.org/10.1594/PANGAEA.902611) · [CALIOP cloud layers](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3511965881-LARC_CLOUD)

![Parallel paths of CALIPSO and Polar 6 and collocated cloud-layer heights during the first soot peak.](../../../images/arctic-soot-selection/satellite-overpass.webp)

*Figure 3. The lidar's liquid-phase return near cloud top and the aircraft’s ice detection lower down describe different parts of the same neighborhood. Attenuation limits the retrieved base. Within 3 km and one minute, two profiles at 394 m overlapped 33 ice-rich aircraft samples and no zero-ice reference.*

The threshold of the aircraft inlet varied and applied to the size of the cloud particles entering it. At the standard 9–13 µm setting, controls matched by height and liquid water gave 10.04 fg/core observed against 3.47 expected. At the higher 21–25 µm setting, the means were 58.06 and 1.68. Only 14 positive ice-rich records underlay the higher-setting estimate, compared with 276 under the standard setting. The same source-envelope calculation that gave 45.6% at the pooled 12.26 fg/core gave 57.1% at the standard-setting mean and 7.1% at the higher-setting mean. Cloud collection and inlet transmission can both change which cores reach the detector. [Inlet settings](https://doi.org/10.1594/PANGAEA.900415)

The ship *Polarstern* was about 210 km from the first heavy interval and 170 km from the second. Its radar provided a limited later overlap. Copernicus ERA5 showed full low-cloud cover at all 65 nearest hourly grid locations along the sampled track, useful context for a persistent regional cloud deck. The in situ instruments and the satellite overpass give the local cloud information for the microphysics test. [Ship cloud observations](https://doi.org/10.1594/PANGAEA.919463) · [ERA5 single-level fields](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels)

## Did short ice spikes carry the excess?

The matched standard-inlet comparison used 174 core-bearing ice-rich observations against reference cloud with similar relative height, liquid water, CO and CO₂. A study-specific GPU fit gave 2.05 times the reference mass per core. Doubling instantaneous ice water within the ice-rich group gave a multiplier of 0.98. Resampling 2,048 times in five-minute blocks gave ranges of 1.18–3.43 and 0.67–2.05, respectively. Removing three-second samples whose apparent mean exceeded the 178 fg single-core saturation scale gave an overall multiplier of 1.80 (0.81–3.37). [Trace-gas measurements](https://doi.org/10.1594/PANGAEA.901195)

| Ice-number comparison within the matched ice-rich observations | Core-bearing timestamps in subset | Mass per core relative to matched reference inside / outside subset | Share of observed excess soot mass inside |
| --- | ---: | ---: | ---: |
| Highest quarter of three-second larger-crystal number | 44 | 3.25 / 1.81 | 35% |
| Highest quarter of ten-second small-crystal number | 44 | 3.92 / 1.64 | 50% |
| Larger-crystal number at least twice its surrounding 31-second mean | 32 | 1.10 / 2.39 | 2.5% |
| Larger-crystal number at least twice its surrounding 61-second mean | 50 | 1.57 / 2.29 | 18% |

The last column describes where the measured excess occurred. A causal share attributable to ice would require evidence about the particles' history. The high-small-crystal subset had 2.39 times the enrichment of the remainder, with a resampling range of 0.88–7.95. For the 31-second spike test the corresponding ratio was 0.46 (0.21–1.50). Only 12 of the 174 soot detections overlapped the three quality-screened 30-second turbulence windows. Those windows covered 6.5% of matched core abundance. [Scattering-probe data](https://doi.org/10.1594/PANGAEA.960269) · [Flight turbulence measurements](https://doi.org/10.1594/PANGAEA.900880)

## How sensitive were the incoming and outgoing legs?

At about 11:09 UTC on 4 June, nine cloud observations at the standard inlet setting averaged 59.98 fg/core. We used measured horizontal winds, a prescribed ascent of 0.15 m/s, and tolerances of 15 minutes, 3 km horizontally and 25 m vertically to search for a plausible source. Temperature, total water, CO and CO₂ also had to agree. Requiring both cloud probes to report clear air gave an incoming mean of 1.70 fg/core, based on two core-bearing samples. Allowing air wherever the droplet probe reported zero droplets and liquid water gave 8.50 fg/core from 22 core-bearing samples. The broader source could include falling ice. On identical cloud targets, changing the source changed the required enrichment from 35.3-fold to 7.1-fold. [Aircraft meteorology](https://doi.org/10.1594/PANGAEA.902849)

The earlier 10:44 descent is a separate test. Let the initial soot mass per core be $m_i$, the mean of permanently removed cores be $m_c$, and the mean of the remaining cores be $m_o$. With unchanged surviving cores and no mixing, conservation gives the net fraction removed as $g=(m_i-m_o)/(m_c-m_o)$. We used the **observed cloud residual mean as a proxy for the removed population**. The 22 µm inlet cutoff makes that assumption particularly uncertain. Even a valid estimate of $g$ would give only the product of capture and permanent loss if some captured cores return to the air.

![Ice-rich mass-per-core multipliers and conditional core removal compared with the maximum permitted by the assumed incoming spectra.](../../../images/arctic-soot-selection/process-fit.webp)

*Figure 4. Left, the overall in-cloud contrast is larger than the fitted response to doubling local ice water. Right, for the separate descent, the outgoing mean requires slightly more core removal than selective loss can supply under each candidate incoming spectrum. The two pairs of bars are separate source assumptions, not uncertainty bounds.*

Assuming a descent of 0.15 m/s retained the heavier of the two core-bearing cloud records and yielded 3.1–3.5% inferred net removal. At 0.20 m/s only the lighter one remained, and removing cores of that mass could not explain the measured decrease. Across all four flights, no soot-bearing cloud timestamp had populated clear-air observations on both sides that passed even the looser joint tolerances of 1 K in ice–liquid potential temperature and 0.5 g/kg in total water.

## Did depth below cloud top explain the difference?

On 2 June, Polar 5 flew a radar and lidar above Polar 6. Within 3 km and 60 seconds, 183 ice-rich, core-bearing samples had both a usable radar echo at the sampling altitude and a measured cloud top. They represented 53.1% of that day's ice-rich core abundance and lay a median 125 m below the measured top. Of those, 78 had comparable zero-ice controls under both height definitions, representing 27.1% of the day's ice-rich abundance. [Corrected MiRAC radar](https://doi.org/10.1594/PANGAEA.965027) · [AMALi lidar](https://doi.org/10.1594/PANGAEA.899962)

On these identical targets the observed mean was 4.75 fg/core. Matching height and liquid water gave a reference of 1.79 fg/core. Substituting measured depth below cloud top in 50 m bins raised it to 2.07. The reduction in the ice-rich excess was 0.28 fg/core, with a five-minute block resampling range of −0.96 to +1.41. The second aircraft resolved where Polar 6 sampled within the cloud, while the change in the soot estimate was too small to resolve. [Return to the microphysics study](index.md) · [Compressed observations, model source and replay guide](../../../../website/public/study-data/arctic-soot-selection/study.zip)
