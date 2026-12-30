# Sheath vapor magnifies the dry size shift in a simulated CCN counter

![The simulated median dry diameter shift rises from 0.23 nm for sample vapor alone to 1.61 nm when sheath vapor changes too.](../../../images/romakkaniemi-counter/toc.svg)

Identical ammonium nitrate particles can appear to activate at different sizes when the air surrounding them carries different amounts of vapor. In a simulated cloud condensation nuclei (CCN) counter, we tracked the dry inlet diameter needed to reach a wet diameter of 1 µm at the exit. At 0.404% water supersaturation, lowering ammonia and nitric acid from 3 to 0.1 parts per billion (ppb) each in the sample raised that threshold by a median **0.23 nm** with a gas-free sheath. When the surrounding sheath air tracked the sample, the median shift was **1.61 nm**. All 35 selected cases showed a larger shift when both streams changed. Ten of those shifts exceeded 2 nm. Only one did among the eight cases that matched both reference series.

## Why does evaporation raise the dry size threshold?

A CCN counter exposes particles to humid air and counts those that grow into droplets. The dry inlet diameter at which half register is called D₅₀. Ammonium nitrate can evaporate on the way to the detector. A particle that loses salt must start larger to reach the same wet size. Supplying ammonia and nitric acid in the air can slow that loss.

[Romakkaniemi et al. (2014)](https://doi.org/10.5194/amt-7-1377-2014) measured D₅₀ at eight water supersaturations. Near 0.404%, we read a threshold of about 62 nm from their graph. We interpolated their model curves at the same setting and obtained 64.39 nm with evaporation and 50.95 nm with salt mass fixed. Across all eight settings, the evaporation model averaged 1.88 nm above the measurements, close to the authors’ reported 1.9 nm. Particula’s equilibrium calculation fitted the ten fixed-mass model points with a root mean square error of 0.47 nm.

[Nakao et al. (2014), Figure 10](https://amt.copernicus.org/articles/7/2227/2014/amt-7-2227-2014.pdf#page=11) also found an ammonium nitrate D₅₀ about 15 nm above their equilibrium prediction at 0.4%. They discussed operating temperature as a reason different counters might disagree. Neither experiment measured the effect of switching the sheath gas.

The two model curves at 0.404% sit **13.44 nm apart** (64.39 − 50.95 nm). That gap answers how much the predicted dry threshold changes when the model lets salt evaporate. For the vapor switch in panel B we kept evaporation enabled on both paths. The smaller gaps there measure how much the inlet gases change the threshold when particles can already lose salt.

## What changes when the sheath carries vapor?

Romakkaniemi et al. assumed 0.1 ppb of each gas in both streams for their nitrate comparison. They also modeled a different experiment with variable nitric acid and nonvolatile ammonia. We varied both gases together and compared two sheath conditions. The high concentration of 3 ppb was our choice.

With a clean sheath, gases diffuse out of the narrow sample stream toward the wetted walls. Dosing the sheath supplies more gas and reduces dilution near the particles. This comparison changes the total vapor supply as well as where it enters. We held water conditions fixed and used the dry inlet size that reaches 1 µm wet as a proxy for D₅₀. A wet particle can reach that size without activating.

![Measured thresholds follow the evaporation curve more closely than the fixed-mass curve. All 35 paired lines rise when the sheath also changes.](../../../images/romakkaniemi-counter/counter.webp)

*Figure 1. A shows measurements and interpolated models adapted from [Romakkaniemi et al., Fig. 3](https://amt.copernicus.org/articles/7/1377/2014/amt-7-1377-2014.pdf#page=5) under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Crosses show the Particula fit. In B each line connects the same simulated counter settings across two vapor routes. Black ticks mark medians. The dashed line is an illustrative difference, not an instrument limit.*

## Which differences survive calibration?

We screened 129 parameter sets against the published model and measurements at eight water settings. Both comparisons used the same modeled fixed-mass baseline. We kept 35 sets that fit at least one series within 2 nm root mean square error.

For each set we subtracted the high-vapor threshold from the low-vapor threshold. A positive difference means the low-vapor particles needed a larger starting diameter. A common additive calibration cancels in this subtraction.

| Vapor in the sheath | Median difference (nm) | Full range (nm) | Cases above 2 nm |
| --- | ---: | ---: | ---: |
| Zero on both paths | +0.23 | +0.11 to +0.49 | 0 of 35 |
| Same as each path’s sample | +1.61 | +0.82 to +2.87 | 10 of 35 |

Within each case, we subtracted the sample-only shift from the two-stream shift. The increase ranged from **0.70 to 2.45 nm**, with a median of **1.38 nm**. A tighter solver places the largest sample-only shift near 0.50 nm.

Only **one of eight** cases that fit both reference series exceeded 2 nm. The other nine exceedances came from cases that fit just one series. The direction held under either selection rule. These counts describe imposed cases and cannot estimate how often a counter produces a large shift. [Breakdown by fit criterion](methods.md#select-the-same-cases-for-both-routes)

The largest response illustrates the subtraction. In case 31, with vapor in both streams, the low and high thresholds were 60.86 and 57.99 nm. The common offset was −0.35 nm. Subtracting it moved both thresholds up and left the 2.87 nm gap intact. Giving both paths the same vapor history yields zero by construction.

## A water mismatch can imitate the gas effect

In case 31, two simulated experiments give the same 2.87 nm gap. In the first, change both gases in both streams and hold water supersaturation fixed. In the second, keep both paths at 3 ppb per gas and set one path to 0.374% water supersaturation while the other stays at 0.404%. The drier path now requires a larger particle. Applying that same water deficit to the high-vapor side of the first experiment would instead erase the gas difference.

The water-only explanation predicts a **2.75 nm** shift for a simulated nonvolatile standard. With a clean sheath, matching the smaller gas effect requires a different water setting, 0.398% versus 0.404%, and predicts just **0.48 nm** for the standard.

To distinguish the explanations, split one population, measure both gases in both streams and swap supplies between paths. Match flow, humidity and temperature during switching. Repeat the same switching sequence with a nonvolatile standard protected from gas uptake. A salt response that follows the swap would favor vapor exchange only if the uncertainty in the standard rules out the corresponding water shift.

The calculation assumes pure salt and prescribed gas profiles. It cannot correct mixed ambient aerosol or predict cloud droplet counts. The [Mt. Soledad study](../particle-water-uptake/mt-soledad/index.md) examines a different observable, the count response when ambient air alternated between two paths.

[Methods, data and replay instructions](methods.md) · [Download the digitized curves and simulated thresholds](../../../../website/public/study-data/romakkaniemi-counter/counter.zip)
