# Assuming equilibrium until 29 m below cloud base advanced simulated drizzle onset by 33–56 seconds

![At 0.40 m/s below cloud, the model reached one drizzle drop per initial cubic metre in 106 seconds with uptake from release and 50 seconds with uptake over the last 29 m.](../../../images/oahu-salt/toc.svg)

[Ackerman, Nugent and Taing](https://acp.copernicus.org/articles/23/13735/2023/) found more giant sea salt along Oʻahu’s windward coast than offshore. We used Particula to ask how the time salt needs to absorb water affects the drops it forms in cloud. In two simulated ascents, assuming instantaneous equilibrium until 29 m below cloud base changed the number of salt particles arriving by less than 0.03% compared with tracking uptake from release. Yet **46% and 76% more arrived with wet radii of at least 40 µm**. The clouds reached one drizzle-sized drop per starting cubic metre 33 and 56 seconds earlier. We counted drops of at least 50 µm wet radius, including those already exported at that size. Starting finite uptake 200 m below cloud base recovered both mean times to within a second. The two collision samplers gave no consistent answer on whether the shortcut increased total liquid in drizzle-sized drops after 15 minutes.

## Coastal lift helped large salt particles stay aloft over Oʻahu

Large salt particles can grow into drops that collect smaller cloud droplets. To find out which particles could reach a cloud, [Ackerman et al. (2023)](https://doi.org/10.5194/acp-23-13735-2023) collected sea salt on slides and modeled how the wind carried it inland. In their simulations, coastal lift mixed large particles upward while some of the largest particles released farther offshore fell out.

The authors calculated particle size in equilibrium with local humidity. As air rises and moistens, that calculation gives the salt all the water it can hold at each height. What happens if a particle rises faster than it can absorb that water? All sizes below are radii.

## A 12.2 µm salt core reached the top of the profile nearly 10 µm smaller

The authors’ [Figure 4 data](https://doi.org/10.5281/zenodo.10052135) end at 1,021 m and 97.97% relative humidity. We reproduced the equilibrium radius there and checked the fall speed with Particula. Then we released the same dry core at 10 m in a steady 1 m/s updraft and let water uptake and settling affect each other throughout the climb.

| Calculation at 1,021 m | Wet radius | Fall speed relative to air |
| --- | ---: | ---: |
| Authors’ equilibrium model | 48.68 µm | 0.247 m/s |
| Equilibrium with Particula drag | 48.68 µm | 0.245 m/s |
| Finite uptake from release | 39.33 µm | 0.171 m/s |

In air rising at 0.22 m/s the smaller drop could still climb while the equilibrated drop would descend. Slower settling might deliver more salt to the cloud even as each particle carries less water. We tested which effect mattered for the largest wet drops.

## Almost the same number of cores arrived, with more large drops under the shortcut

We weighted each dry size by its abundance on 12 coastal slides. We extended the humidity profile through the final 29 m to saturation at the reported cloud base of 1,050 m. Within each wind scenario the three growth calculations followed the same 8,192 gust histories. Each salt particle counted once, on first arrival. The weaker wind had twice as long to deliver the particles, so compare starts within each row.

**Arrivals with wet radius ≥40 µm per starting cubic metre.** The last two columns give the distance over which we tracked finite uptake after assuming equilibrium lower down.

| Mean wind below cloud and time limit | From release | Last 200 m | Last 29 m |
| --- | ---: | ---: | ---: |
| 0.22 m/s, 2 h | 3.317 | 3.320 | 4.842 |
| 0.40 m/s, 1 h | 4.247 | 4.235 | 7.462 |

The 76% increase in the second row mostly added drops just below drizzle size. At 0.40 m/s the total number of salt cores arriving fell slightly, from 9,051 to 9,050 per starting m³. Of the 7.46 drops per starting m³ that reached 40 µm under the shortcut, 0.47 also reached 50 µm. That leaves 6.99 between the two thresholds. Adding the two counts would count the largest drops twice.

Neither cloud reached one drizzle drop per initial m³ at entry. The shortcut left a gap of 0.53 drops/m³, compared with 0.84 for uptake from release, which delivered 0.16. How long would that head start last as the drops competed for vapor and collected one another?

## The clouds reached the drizzle count about half a minute to a minute earlier

We pooled the arrivals for each case and started them together. We put the arrivals from one starting cubic metre into one cubic metre of cloud containing 50 small drops per cm³. Each simulated super-droplet represented many identical drops. Particula tracked salt and liquid water separately as drops merged. All clouds rose at a mean of 0.40 m/s for 15 minutes with gusts and mixing.

**Mean seconds after cloud entry to reach one drop of wet radius ≥50 µm per initial m³**, including drops exported at that size. The last column compares the 29 m start with uptake from release. The intervals resample 32 paired cloud runs.

| Wind below cloud | From release | Last 200 m | Last 29 m | Seconds earlier (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| 0.22 m/s | 144.8 | 144.8 | 112.3 | 32.5 (30.9–34.1) |
| 0.40 m/s | 105.9 | 105.9 | 49.9 | 56.0 (54.4–57.6) |

The timing advantage depended on what we counted. When we required 0.01 mg of liquid in drizzle-sized drops per initial m³, the advantage shrank to 11 and 22 seconds. Reducing the salt supply tenfold reduced the original count advantage to 13 and 26 seconds. The [sensitivity tests](methods.md) show how timing changed with finer steps, more super-droplets and different cloud conditions.

## A second collision sampler left the sign of the water change uncertain

We first gave both growth treatments the same candidate collision pairs by keeping empty positions in the sampling pool. We then repeated the comparison using Particula’s native sampler, which pairs only occupied positions. Both gave an earlier count threshold in every pair. Their estimates of the water change were less consistent.

![All four timing intervals lie below zero. Both native sampling intervals for water mass span zero.](../../../images/oahu-salt/drizzle.png)

*Each point compares the last 29 m with uptake from release. Bars show 95% intervals from resampling paired clouds. The native sampler used half as many seeds, and changes in which positions were occupied could also change collision partners.*

**Liquid in drizzle-sized drops after 15 minutes, mg per initial m³.** The total includes water still suspended and water in drops that left the calculation at or above 50 µm.

| Wind below cloud | Collision sampling | From release | Last 29 m | Relative change (95% interval) |
| --- | --- | ---: | ---: | ---: |
| 0.22 m/s | Fixed positions, 32 pairs | 0.753 | 0.758 | +0.64% (+0.30 to +1.08%) |
| 0.22 m/s | Active only, 16 pairs | 0.710 | 0.712 | +0.32% (−4.53 to +5.94%) |
| 0.40 m/s | Fixed positions, 32 pairs | 0.920 | 0.931 | +1.16% (+0.73 to +1.64%) |
| 0.40 m/s | Active only, 16 pairs | 0.888 | 0.875 | −1.47% (−6.37 to +3.81%) |

Of the 0.920 mg in the stronger case, 0.513 remained suspended, 0.156 crossed the rising layer’s lower face and 0.251 left when collectors reached 70 µm. The shortcut raised the amount crossing the lower face to 0.159 mg. That face moves upward with the air. These amounts cannot tell us how much rain reached the ground.

## A wet size spectrum near cloud base could test the 200 m start

In both simulated ascents, tracking uptake over the last 200 m preserved mean onset to within a second with either sampler. The [salt samples and humidity profile](reproduce.md) came from different days, and we prescribed the final 29 m of humidity. A modeler can test the 200 m start against growth from release before using it for another plume.

Follow one plume with simultaneous wet and dry sizes, humidity, vertical wind and dilution measurements. Hold back the wet spectrum at cloud base and the suspended counts near 50 µm for the first three minutes aloft. For the comparison aloft, divide the simulated number of suspended drops of at least 50 µm wet radius by the cloud volume at each sampling time. Exclude exported drops. If uptake from release reproduces the observations while the 200 m start misses them beyond measurement uncertainty, begin tracking uptake earlier. To test a separate prediction about precipitation, extend the model to track drops through a fixed height and measure the liquid flux there.

## Reproducibility

[Recalculate the paired differences](onset.py) · [Cloud model and sensitivity tests](methods.md) · [Source data, versions and full simulation replay](reproduce.md)
