# Why Hyytiälä’s ice-crystal burst leaves the yield per breakup uncertain

![Paths to the Hyytiälä camera. During the burst, crystals crossed 409 m an estimated 10–13 km upwind and broken-pellet halves about 3 km upwind. The camera recorded few crystals after the burst, when a constant-yield model still predicted arrivals.](../../../images/hyytiala-ice-burst/toc.svg)

During refreezing rain at Hyytiälä, Finland, a ground camera recorded about ten times as many ice crystals per pair of broken-pellet halves in the second hour as in the first. Did each freezing drop produce more fragments, or did more ice reach the camera? Allowing the slower crystals more time to fall could erase the hourly contrast. The quiet period after the burst provided a stronger test. A model that reproduced the burst by redistributing fall times predicted 518 crystals m⁻² s⁻¹ from 17:10 to 17:55 UTC. The camera recorded 5.54. Radar also detected a strengthening ice-like echo overhead. Using measured winds and the camera fall speeds, we estimated that the peak crystals crossed 409 m roughly 10–13 km upwind, compared with about 3 km for the faster pellet halves. The record favors a temporary increase in the supply of visible ice. How much formed locally and how much arrived in an ice-rich part of the storm remains open. [Pfeifer et al., original observations](https://doi.org/10.1038/s43247-025-02953-3)

## What did the camera count after the rain began to refreeze?

On 16 February 2024 a vertically pointing radar detected a refreezing layer over Hyytiälä by 14:30 UTC. A stereo camera at the ground photographed pellets, some shaped like halves of broken drops. The authors identified a slowly moving radar echo near 700 m around 15:10 and reported that it reached near the surface around 15:25. Columns of ice, aggregates of columns and columns with a drop attached subsequently became abundant in the camera images. The authors interpreted these shapes as evidence that splinters ejected from freezing drops had grown during descent. [Original study, Figures 1–4](https://doi.org/10.1038/s43247-025-02953-3) · [Supplementary radar analysis](https://media.springernature.com/full/springer-static/esm/art%3A10.1038%2Fs43247-025-02953-3/MediaObjects/43247_2025_2953_MOESM2_ESM.pdf)

Pfeifer and colleagues asked how much secondary ice the storm produced per freezing drop. We first repeated their calculation from measured sizes, concentrations and vertical speeds. We then asked when the visible crystals might have formed, using half the downward flux of hemispheres as a proxy for the rate of *complete breakups*. This second denominator excludes intact drops and breakups without two recognizable halves. Each aggregate counts as one camera arrival. No individual crystal was linked to the drop that produced it. [Archived camera data](https://doi.org/10.5281/zenodo.17434700) · [Flux calculation and detection limits](burst-fit.md#two-counts-answer-different-questions)

| Comparison | Period (UTC) | Classified crystal arrivals |
| --- | --- | ---: |
| Published lower estimate, signed flux per reconstructed parent drop | 15:30–17:00 | 1.2 per drop |
| Reanalysis using the published denominator and signed flux | 15:30–17:00 | 1.179 per drop |
| Downward flux per visible hemisphere pair | 15:30–17:00 | 7.79 per pair |
| Downward flux per visible hemisphere pair | 14:30–15:30 | 0.80 per pair |
| Downward flux per visible hemisphere pair | 15:30–16:30 | 8.70 per pair |

The choice of parent explains most of the difference between 1.179 and 7.79. Hold 15:30–17:00 fixed and compare the mean fluxes in m⁻² s⁻¹.

- For all reconstructed parents, start with the signed drop flux. It includes both halves of a broken pellet. Subtract half the hemisphere flux to count each pair once. That leaves 1,793.09 − 471.60 / 2 = 1,557.29 parents m⁻² s⁻¹. Dividing the signed crystal flux of 1,835.64 by 1,557.29 gives 1.179 arrivals per parent.
- For visible breakup pairs alone, divide the same signed crystal flux by half the signed hemisphere flux. The ratio 1,835.64 / (471.60 / 2) gives 7.7847 arrivals per pair. Keeping only downward motion gives 1,836.82 / 235.93 ≈ 7.7854, which rounds to 7.79.

The last two rows compare equal hours under that second counting rule. The later hour ends at 16:30, leaving out the last half hour of the 90-minute comparison.

## The period after the peak tests what fall times can explain

Many crystals counted during the late hour could have formed during the early one. We traced each measured size class back to a moving interface identified from radar depolarization. Using the surface fall speeds throughout descent reduced the late-to-early ratio from 10.84 to 1.54. Resampling ten-minute blocks within each hour gave a range of 0.91–4.95 for the central 95% of resamples. Giving the radar's slower Doppler speed and the camera speed equal weight where a slow echo was detected brought the ratio to 1.00. That weighting is a sensitivity test. The radar weights scattering power, and its Doppler velocity includes air motion. [Fall-time assumptions and uncertainty](burst-fit.md#a-moving-refreezing-layer-shifts-crystals-between-hours)

We then ran the calculation forward from the observed supply of hemisphere pairs. With a constant yield, an adjustable distribution of travel times could concentrate arrivals into a burst. The same calculation sent many crystals onto slow paths that delivered them well after the observed flux had subsided. Allowing the supply of visible crystals per pair to increase and then fall reproduced much more of the subsequent quiet period. An increase in this fitted supply could arise from breakup, growth into view, survival, or a change in the upstream population. [Fits through the burst and its aftermath](burst-fit.md#the-late-arrivals-test-conservation-of-crystal-number)

![Top, measured and modeled ground flux through the burst and quiet period. Below, the pulse in inferred crystal supply shifts with the assumed descent time.](../../../images/hyytiala-ice-burst/burst.svg)

*Figure 1. Top, observed and predicted downward crystal flux against arrival time. Shading marks four ten-minute intervals withheld from the fits. The dotted indigo curve also withholds the 15:50–16:00 peak. The gray dotted line at 17:10 UTC marks the end of fitting, after which late arrivals test the competing models. Below, each point gives the fitted number of visible crystals per inferred breakup pair against release time. Shorter descents move the inferred pulse closer to the camera peak.* [Plotted data](../../../../website/public/study-data/hyytiala-ice-burst/plot-data.zip)

## The wind separates the crystal and broken-pellet paths

The ice-like return strengthened above the station during the burst. At 409 m the slowly moving, depolarizing component had 5.67 times as much power at the camera peak as during onset. Ten peak minutes still showed a stronger slow return when matched with ten onset minutes with comparable fast precipitation echoes. Crystal habit, orientation and size affect this power as well as number. [Vertical radar analysis](radar-and-wind.md#the-slow-echo-strengthened-at-409-m)

The radar beam overhead and the camera at the ground sampled different parts of the storm. For the 15:50–16:00 peak, the representative crystal took about 15 minutes to descend from 409 m under the camera-speed assumption, compared with four minutes for a hemisphere. Applying measured winds placed the two crossings kilometres apart. Broad-beam weather radar saw precipitation over both locations. Its time series could not identify a small-ice population moving toward the camera. [Wind profiles and spatial tests](radar-and-wind.md#did-the-scanning-radar-track-an-incoming-ice-rich-region)

![Left, weather-radar reflectivity and inferred 409 m crossings of crystals and pellet halves. Right, separate measurements of the overhead ice-like echo and ground-camera flux through the peak.](../../../images/hyytiala-ice-burst/footprints.svg)

*Figure 2. Left, bulk precipitation reflectivity from the 15:40 UTC C-band scan. The points locate the modeled 409 m crossings of particles reaching the camera at 15:55–16:00. Right, separate five-minute measurements of ice-sensitive radar power at 409 m overhead (top) and downward crystal number flux at the ground (bottom). Shading marks the 15:50–16:00 camera peak. Neither instrument measured small-ice number at the modeled upwind crossings.* [Footprint calculation](radar-and-wind.md#wind-places-the-peak-crystals-farther-upstream-than-the-pellet-halves)

## Could an ice-rich patch cross the camera and leave it quiet?

Which source came closer to the quiet period depended on what the camera revealed about the parent drops. We compared a patch of ice entering 12 km upwind with a temporary increase in visible crystals per breakup pair inside the domain. On the finest grid, the local source came closest when its supply of parents followed the measured pellet record throughout. When we withheld later pellet measurements and carried the earlier supply forward, the incoming patch came closer. Both then predicted more than 1,040 crystals m⁻² s⁻¹ during the decline, when the camera measured 569. These forecasts give no independent attribution of the burst to local breakup or incoming ice. [Open-boundary fits, refinement and number budgets](open-flow.md)

| Parent supply in the finest 12 km calculation | Camera quiet-period mean | Local yield pulse | Incoming patch |
| --- | ---: | ---: | ---: |
| Later pellet measurements available | 5.54 | 7.07 | 19.24 |
| Earlier parent supply held constant | 5.54 | 41.27 | 19.24 |

Fluxes are downward visible crystals m⁻² s⁻¹ from 17:10 to 17:55 UTC. The incoming patch had a fitted background yield of zero, so continuing the earlier parent supply left its prediction unchanged.

## Follow the small ice and its parents along the wind

For this event a second number-resolving measurement near 409 m, roughly 10–13 km upwind of the camera for the peak crystal paths, would have made the alternatives testable. The most informative interval includes the decline and quiet period. A paired measurement of small-ice number, breakup-pair flux, particle size and air motion at both sites could distinguish a patch arriving already enriched from production as it travels. Both could contribute in the same storm.

| Pattern along a tracked air path | Inference it would support |
| --- | --- |
| An elevated small-ice count per breakup pair appears upwind and reaches the downwind site at a similar magnitude after the wind-predicted delay. | A passing ice-rich region delivered part of the burst. |
| A population enters the refreezing layer with little small ice, then gains crystals per breakup as it crosses the layer. | Fragment multiplication occurred along the observed path. |
| Small ice persists aloft while the ground flux of classifiable crystals falls. | Growth through the camera's size range, loss and lateral diversion need to be separated before inferring production. |

## Reproduce the comparison

Particula supplied the number-conserving size-spectrum calculations and, for the open-boundary comparison, native particle transport with FlowGrid, GridReplay and GridRun. The earlier trajectories and the inverse fits used study-specific Warp CUDA code on an NVIDIA GeForce RTX 5060. The linked source includes the models, fitting code and retrieval instructions. Seven compact CSVs supply the four figures. A downloadable Python script checks the plotted comparisons.

| To repeat | Resource |
| --- | --- |
| Reconstruct the camera flux and compare fall-time and supply models | [Burst analysis](burst-fit.md) · [Original observations](https://doi.org/10.5281/zenodo.17434700) · [Authors' plotting notebook](https://doi.org/10.5281/zenodo.17434749) |
| Test what the vertical and scanning radars can distinguish | [Radar and wind analysis](radar-and-wind.md) · [Original radar record](https://hdl.handle.net/21.12132/1.d980ed07e8924e86) |
| Test an incoming ice patch against a temporary increase in local yield | [Open-boundary comparison](open-flow.md) · [Open-flow plot data](../../../../website/public/study-data/hyytiala-ice-burst/open-flow-plot.zip) |
| Inspect model assumptions or regenerate the figures | [Scientific source and replay instructions](https://github.com/uncscode/particula/tree/main/studies/hyytiala-ice-burst) · [Plot data](../../../../website/public/study-data/hyytiala-ice-burst/plot-data.zip) · [Download the worked check, simulation source and plot data](check_burst.py) |
