# The central estimate for AIDA run 16 limits large dust grains to about 4.5% of primary ice

![At 246.33 K in AIDA run 16, grains from 10 to below 62.5 µm carried about 17% of the surface. Their number limits their share of primary ice to about 4.5% at the central estimate.](../../../images/morocco-dust/toc.svg)

When large dust grains settle out of the air, how much of the dust’s ability to freeze cloud droplets goes with them? [Vergara-Palacio and colleagues](https://acp.copernicus.org/articles/26/9113/2026/) lofted soil from L’Bour, Morocco, in the AIDA cloud chamber and cooled it by expanding the air. They measured freezing across the mixture. They could not tell which grain froze which drop. But each intact grain can initiate at most one frozen drop. At 246.33 K in run 16, the large grains held about 17% of the dust surface. There were at most 0.40 such grains per cm³. Against the central estimate of 8.92 primary ice particles/cm³, that caps their direct contribution at about 4.5%. At the lower ice estimate the ceiling rises to 15.1%. In the atmosphere, smaller grains settle too. Our transport simulations show why the answer then depends on which grains enter droplets.

## There were too few large grains for ice to follow surface area

The [largest class in Figure 13e](https://acp.copernicus.org/articles/26/9113/2026/acp-26-9113-2026-f13.png) spans 10 to below 62.5 µm. Diameter here means the diameter of a sphere with the same volume as the grain. A sphere has the smallest surface for that volume, so even the smallest grain in this class needs at least 314 µm² of surface.

In run 16 the class held about 17% of the initial 745 µm² of dust surface per cm³ of air. Divide that share by 314 µm² and the upper limit is 0.403 grains/cm³. To supply 17% of the ice, those grains would have to freeze 1.516 drops/cm³. **Even at the maximum grain count, each grain would have to freeze 3.76 separate drops.**

Consider two hypothetical inlets. One removes the large grains. The other removes the same fraction of surface by thinning every size class uniformly. Hold cooling and the behavior of the remaining grains fixed. If active grains freeze separate drops, how much primary ice would remain?

| AIDA run and temperature | Initial area in large grains | Inferred ice/cm³ | After removing large grains, ice/cm³ | After uniform removal of equal area, expected ice/cm³ |
| --- | ---: | ---: | ---: | ---: |
| 16 at 246.33 K | 17% | 8.92 | ≥8.51 | 7.40 |
| 5 at 246.10 K | 56% | 7.75 | ≥5.11 | 3.41 |

Under those conditions the size cut would leave at least 1.11 more ice particles/cm³ in run 16. How certain is that difference? At the lower end of the plotted ice range, the same grain count could explain up to 15.1% of the ice. The minimum difference shrinks to 0.05/cm³. [Check the figure readings and the two runs](methods.md) or [try the grain count yourself](bound.py).

## Smaller grains can carry more ice per unit area if they enter drops

A grain that almost always freezes its drop gains little from having more surface. Distribute that surface over several smaller grains and each has a chance to freeze a separate drop. But what if most small grains never enter a drop?

We used [September 2019 observations at L’Bour](https://acp.copernicus.org/articles/23/7177/2023/) to start 70 simulated dust releases. Particula supplied settling speeds. We followed each size through turbulent air for up to six hours, then asked how many grains reaching 1 km could freeze drops at the run 16 temperature. For each release, the uniform comparison delivered the same surface area while preserving the source size proportions.

The **immersion midpoint** is the diameter at which we assume half the grains enter liquid drops. Smaller grains enter less often. Each row changes only that assumption. Positive differences mean that size-selective transport delivered more potential ice than uniform transport.

| Assumed entry into drops | Median selective minus uniform delivery at equal area, potential ice particles per m² per second of emission | Releases with less ice under selective transport |
| --- | ---: | ---: |
| All grains enter | +2,451 | 0 of 70 |
| 5 µm midpoint | +63 | 17 of 70 |
| 6 µm midpoint | −46 | 55 of 70 |
| 8 µm midpoint | −182 | 70 of 70 |

These are cumulative delivery estimates for one second’s worth of emissions from one square metre. The releases share wind records. The counts describe these scenarios only. No cloud ice concentration was measured.

## Grains beyond the counter range can reverse the comparison

The counter bins in our comparison covered diameters up to 21.24 µm. [Panta and colleagues](https://acp.copernicus.org/articles/23/3861/2023/) collected larger grains at L’Bour. Four microscopy samples overlapped later parts of simulated journeys. None overlapped the 15-minute source samples, so the images cannot tell us how much extra area to include at emission.

We added 10% of the original surface as 35 µm grains to both transport calculations and matched the delivered area again. At most 394 of the 2,097,152 simulated paths per release carry a 35 µm grain to 1 km. The uniform control still assigns them a share of the delivered area, leaving less surface on smaller grains that can freeze more drops. At the 6 µm midpoint, the median difference rose from −46 to +99 potential ice particles per m² per second of emission. **The sign flipped in 46 of the 70 releases.**

![At a 6 µm immersion midpoint, 55 of 70 releases fall below zero with the counter bins alone. Adding 10% extra surface as 35 µm grains leaves nine below zero.](../../../images/morocco-dust/delivery.webp)

Each line joins two simulations of the same release. One line crosses zero even though none of the added grains reached 1 km in the simulated paths. For the [first release in time](data.md#check-the-saved-results) (`start_s` 44100), the selective estimate stayed at 881 potential ice particles per m² per second of emission. The uniform estimate fell from 937 to 863 as the control allocated some of its fixed delivered area to the large grains. The entire reversal in this pair came from the change in the control.

The added grains are a sensitivity test. The field record leaves both their abundance and the probability of entering drops unresolved.

## A paired inlet test could separate two reasons a grain fails to freeze a drop

Repeat run 16 with one inlet excluding grains at least 10 µm across. Measure the area it actually removes, including any grains above 62.5 µm. Match that loss with uniform thinning in the second inlet. Calibrate both inlets and count the droplets before deciding how much air to sample. If active grains randomly share just 10 drops/cm³, the central 1.11/cm³ difference falls to 0.50/cm³ in a [simple sharing calculation](methods.md#how-many-drops-are-available).

Measure grain sizes outside droplets, inside liquid drops and inside ice. For each size, divide the number of grains in ice by the total recovered from liquid and ice. When each drop contains a single grain, this helps distinguish grains that missed drops from those that entered without triggering freezing. Check how often grains share drops. A grain found in ice may have shared its drop with the one that froze it. For the field comparison, sample above 21.24 µm at the same time as the flux measurements. That would test whether the missing surface is large enough to change the prediction.

[Reproduce the calculations and download the data](data.md)
