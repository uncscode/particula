# Why the first minute can misrepresent the rain sample

To test the [Créteil chlorine budget](index.md), use local drop counts over the entire filling interval. In a test that resampled gauges within 30 km, drops smaller than 0.75 mm supplied most of the first minute’s water in 283 of 301 accepted simulations with immediate opening. In 114 of those 283 cases, larger drops supplied most of the water by the first bottle switch.

## Two regional estimates reverse the order of arrival

Slow drops drift farther in the wind because they spend longer falling. If the shower reached their upwind starting points early enough, they could arrive before faster drops. We fitted a plane to the times when [Météo-France gauges](data.md) first accumulated 0.1 mm after 10:00 UTC. We used a robust loss with a six-minute scale. The nearest two gauges, 3.1 and 4.4 km away, first recorded rain 24 and 60 minutes after the Créteil start.

Including stations out to 30 km reversed the northward gradient in onset time. Positive gradients mean later rain toward the east or north. To estimate the timing error, we left out each station in turn and averaged the absolute errors at the omitted stations.

| Radius | Stations | East (min/km) | North (min/km) | Timing error |
| --- | ---: | ---: | ---: | ---: |
| 20 km | 12 | 2.99 | −0.25 | 12.46 min |
| 30 km | 19 | 1.73 | 1.27 | 14.65 min |

Both errors exceed the estimated 3–5 minutes to fill the first bottle. A gauge can register after drizzle begins or record a different shower. We therefore use the fitted gradients as scenarios and set time zero at the first modeled arrival.

For gradient $g$ in minutes per kilometre and wind displacement $s$ in metres, subtract $0.06\,g\cdot s$ seconds from each drop’s flight time before shifting the earliest arrival to zero. The 20 km estimate delays the smallest drops relative to the largest. The 30 km estimate reverses that ordering.

## A short burst allows the slower drops to fill the bottle

[Audoux et al.](https://doi.org/10.5194/acp-23-13485-2023) report 1.03 mm of rain in 133 minutes. The first rate read from Figure 6 is 1.128 mm/h. It would take 255 seconds to collect 0.08 mm at that rate. We varied the depth over 0.06–0.10 mm and the rate over a two-pixel reading range on either side. Denote each resulting filling time by $T$.

For each diameter, let $a$ be its first arrival time and $y$ the depth of water it contributes to the storm in mm. During a uniform release lasting $bT$, the fraction delivered by the switch is $p=(T-a)/(bT)$ clipped to the interval from zero to one. To fill a bottle of depth $P$, assign a fraction $P/\sum yp$ of every size class to this burst. Reject a fraction at or above one or a switch that falls in a dry gap.

Start the remaining release at $T$ for the earliest class and finish it at 7,980 seconds minus the latest offset. Shift that release by each class’s offset so the last drops arrive at 7,980 seconds.

With the 30 km gradient, a release lasting the whole filling interval delivered too little water in all 256 simulations. Shortening the release to one fifth of that interval allowed 80 cases to fill the bottle. In those cases, particles supplied a larger median share of the chlorine than in the 20 km simulations with the same burst duration.

The table gives median particle contributions and the median amount of gaseous hydrogen chloride (HCl) needed to supply the remaining chlorine. We assumed that every HCl molecule reaching a drop stayed there.

| Radius | Release duration | Accepted cases out of 256 | Sodium from particles | Chlorine from particles | HCl needed (pptv) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20 km | T | 256 | 25.6% | 4.1% | 1,767 |
| 30 km | T | 0 | — | — | — |
| 20 km | T/5 | 249 | 27.6% | 4.4% | 1,534 |
| 30 km | T/5 | 80 | 58.7% | 9.4% | 468 |

We used the first 256 points of a scrambled 26-dimensional Sobol sequence, seed 11032022. For each point the two gradients shared the bottle inputs, an air replacement time from 60 to 900 s on a logarithmic scale, a 50–54 cm² beam area, and a linear tilt of counts within each diameter class. We varied the storm spectrum between a calibrated distribution and a second feasible distribution formed by filling the diameter classes to their allowed maxima in scrambled order. Both preserve the 1.03 mm total. The acceptance counts depend on these choices and cannot tell us which history occurred.

The [layer model](methods.md) takes these arrival times as inputs. Changes in evaporation then affect the water budget and residence time without refitting the onset slope. The timing test precedes this calculation, so refining the layers cannot change which cases qualify.

Refinement had little effect on the predicted sodium share or HCl requirement. For the first 32 short-burst cases per gradient, we doubled the layers from 160 to 320 and the time slices from 64 to 128. We also shortened the gates from 4 to 2 s.

| Radius | Accepted cases at both resolutions | Median HCl at finer resolution |
| --- | ---: | ---: |
| 20 km | 31 of 32 | 1,540 pptv |
| 30 km | 9 of 32 | 474 pptv |

Across the 40 accepted pairs, refinement changed the sodium share by less than 0.002 percentage points and the required HCl by less than 0.006 pptv.

## A late opening changes which sizes the bottle collects

A simulated optical counter can overstate the small drops’ contribution to the bottle if we use only the first minute. We estimated the water in each size class during those 60 seconds by weighting expected counts by the cube of the class centre diameter. The first four included classes have centres at 0.3125, 0.4375, 0.5625, and 0.6875 mm. We compared their combined share with the simulated share in the full bottle. The last two columns count cases in which small drops supplied more than half the water in each interval.

For this separate test we fixed the calibrated spectrum, depth of 0.08 mm, beam area of 54 cm², release lasting T/5, and air replacement time of 300 s. We resampled whole stations with replacement and shifted each original tip time within ±3 minutes. Using seed 1106, we drew 1,024 sets per radius and used the first 708 per radius for paired opening tests. We used the same sets for each delay.

| Radius | Opening delay | Accepted cases out of 708 | Small drops dominate first minute | Small drops dominate bottle |
| --- | ---: | ---: | ---: | ---: |
| 20 km | 0 s | 472 | 103 | 20 |
| 20 km | 30 s | 449 | 96 | 15 |
| 20 km | 90 s | 407 | 83 | 14 |
| 30 km | 0 s | 301 | 283 | 169 |
| 30 km | 30 s | 414 | 397 | 220 |
| 30 km | 90 s | 517 | 499 | 184 |

We counted water arriving between the delayed opening and the switch, refitting the burst fraction while keeping missed water in the storm total. The 30 km rows show why the delay comparison needs matched cases. Delaying the opening by 30 s raised the count of bottles dominated by small drops from 169 to 220, but it also raised the number of accepted cases from 301 to 414. Subtracting 169 from 220 cannot tell us how many bottles switched majority.

In [the figure archive](data.md#what-the-figure-archive-contains), select `radius = 30` and `lag = 30` in `switch.csv`. The `pairs` column counts the 296 gradients accepted at both opening times. Of those, 67 switched majority in either direction (`flip`), so the delay changed the dominant size group in 67 / 296 = 22.6% of the paired simulations.

The local switch times and 30-second size records were unavailable. For a direct test, retain the counts before the cover comes off, align the complete open interval with the counter, and compare integrated volume with the funnel. That comparison could narrow the [gas requirement](methods.md). Testing the sodium ceiling also requires the chlorine-to-sodium ratio of the particles the drops collected.

[Data and replay instructions](data.md)
