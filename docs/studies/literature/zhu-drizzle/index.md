# With 100 m cells and ten-minute steps, drizzle collected nearly as much water inside a cloud as above it

![In CARMA, drizzle starting inside and above a cloud collected 35.3 and 34.6 mg/m² on the coarse grid. On the finer grid with shorter steps it collected 16.1 and 34.0 mg/m².](../../../images/zhu-drizzle/toc.svg)

Drizzle starting above a cloud can sweep through the whole layer. Drizzle starting inside has less water in its path. Yet in our stand-alone CARMA simulation, the two releases gained almost the same mass in an hour on a 100 m grid with ten-minute steps. With 6.25 m cells and 7.5 s steps, drizzle starting above gained 34 mg/m², more than twice the 16 mg/m² gained by drizzle starting inside. Zhu et al.’s settling tests suggested why the distinction could disappear. A falling layer can spread across model levels while retaining nearly all its mass. We used Particula to follow collectors through a cloud of known depth. Testing both starting positions exposed a sensitivity that a complete crossing alone would have missed.

## Half the drizzle remained aloft when the last drop should have landed

[Zhu et al. (2026)](https://doi.org/10.5194/gmd-19-11729-2026) describe how CARMA represents cloud particles in an Earth system model. Large drops can form and leave a cloud within a single model step. To see how accurately the model moves them, the authors first isolated settling. In [Figures 4 and 5](https://gmd.copernicus.org/articles/19/11729/2026/#F4), they released cloud drops and drizzle separately between 2,000 and 2,100 m on a uniform 100 m grid. Each population fell at a single prescribed speed.

We recovered the published result that about half the drizzle was still airborne at two hours. The [archived simulation](https://doi.org/10.5281/zenodo.19373048) gives 48.2%. At 0.30 m/s, even a drop starting at the top should have reached the ground by 117 minutes. Interpolating ten-minute samples put the median arrival only four minutes late. The middle 80% took about 108 minutes to arrive, compared with 4.44 minutes for a layer falling without spreading. Even without interpolation, the samples bracket that interval between 100 and 120 minutes.

The slower cloud drops show why a mass check can miss the problem. After ten hours, 99.98% of their mass remained aloft. Yet the peak concentration was only half what a sharp layer would give on the same grid. Compare the two peaks on the left with the much longer period of drizzle loss on the right.

![The archived cloud peak reached 30% of its initial concentration against 60% expected. The archived drizzle mass declined over several hours around the exact crossing.](../../../images/zhu-drizzle/fall.webp)

*The two panels show separate releases. Circles mark ten-minute samples. Our first-order upwind calculation follows the drizzle record closely but spreads the cloud too far. The [archive checks](methods.md) distinguish this calculation from CARMA.*

## Refinement halved collection for drizzle starting inside the cloud

Could a spreading layer change which drops collide? We added both populations to a still-air column in [stand-alone CARMA v4.11](https://github.com/ESCOMP/CARMA/tree/v4.11). The cloud contained 100 drops per cm³ at 10 µm radius. An equally deep layer contained one drizzle drop per liter at 50 µm radius. We moved the drizzle layer one cloud depth down or up, or released both layers together.

When drizzle started above, the coarse and finest runs differed by less than 1 mg/m². Starting inside changed the result by 19 mg/m². Starting below exposed an even simpler problem. The faster drops should move away from the cloud, yet they collected water on the coarse grid.

| Grid and timestep | Below | Inside | Above |
|---|---:|---:|---:|
| 100 m, 600 s | 3.54 | 35.27 | 34.58 |
| 100 m, 60 s | 0.63 | 23.56 | 32.48 |
| 12.5 m, 15 s | 0.006 | 15.79 | 33.73 |
| 6.25 m, 7.5 s | 0.001 | 16.08 | 33.99 |

*One-hour mass gain from collisions in mg/m², using CARMA’s own speeds and collection efficiencies. We subtracted a cloud-only control from the gain in bins centered at 50 µm radius and above. The finest run provides a comparison. Its accuracy remains uncertain.*

A useful check is to divide the gain from above by the gain from inside.
A ratio near one means the extra path through cloud added little water.
In the [result tables](../../../../website/public/study-data/zhu-drizzle/figure-data.zip),
open `coupled/final/pairs.csv`. The column `co` means both layers started
together. The file reports `above` divided by `co` as `ratio`.

For CARMA’s own collision laws, select `mode = 2` with zero wind (`w`),
`seed = 8` for the starting drizzle bin, `eff = 1` and `extra = 0`.
The ratio rises from 0.980 at 100 m and 600 s to 2.114 at 6.25 m and
7.5 s. The gain from above hardly changes. The smaller gain from inside
accounts for the separation. Both grid spacing and timestep changed in
this comparison. The [fixed-speed tests](methods.md) vary the timestep
on a single grid.

## Particula recovered the difference between a partial and a full crossing

To isolate path length, we prescribed how much cloud each collector passed through. Particula’s statistical particles sampled collisions along that path. We let the collector grow and assumed every geometric encounter led to collection. The same paths gave a full crossing and an average over starting positions inside the cloud.

| Starting position | Particula gain (mg/m²) | Continuous calculation (mg/m²) |
|---|---:|---:|
| Inside | 27.91 (27.71–28.12) | 27.80 |
| Above | 60.06 (59.67–60.45) | 59.86 |

*Parentheses give 95% sampling intervals for means across 1,024 paths. The continuous calculation tracks the probability of each successive capture as the collector grows.*

The longer path gave more than twice the gain because early captures increased the area available for later collisions. Restoring the collector’s initial radius at each update brought the ratio back to 1.99. CARMA’s own collection efficiencies and fall speeds differ from these assumptions, so the absolute gains answer different physical questions.

The [collision tests](methods.md) also showed why update frequency mattered. A statistical collector could collide again immediately. The particle-resolved solver allowed one capture per collector per call. Dividing each 0.1 m crossing into six updates raised its full-path gain from 55.54 to 59.47 mg/m².

## CARMA was faster for two estimates of collected water

For the [timing comparison](timing.md), we required both release means to fall within 3% of the fixed-radius reference gains. Particula reset the collector radius at each call but allowed growth within the call. The fastest qualifying pair of one-hour CARMA columns used 12.5 m cells and 15 s steps. It took 0.325 s on one CPU thread. Particula’s optimized statistical solver took 3.558 s on the GPU for 1,024 paths.

At 12.5 m and 7.5 s, CARMA took about one-sixth as long as Particula. Their largest observed differences from the reference were 0.47% and 0.44%, respectively. The two calculations also tell us different things about how the water moved.

| What do you need to know? | Which calculation helps here? | What to check |
|---|---|---|
| How much water moves into drizzle as the column evolves? | CARMA follows settling and collection across heights and size bins. It gave the two mean gains faster in this test. | Vary grid spacing and timestep. A full crossing alone hid the sensitivity to starting height. |
| How much does each collector gain along a known path? | Particula’s statistical particles record successive captures. We could count how much water came from second and later collisions within an update. | The study prescribed the paths. These histories cannot establish how much the cloud spreads during transport. |

For this cloud, use the particle calculation to check collection over a known distance, then test whether the column model preserves the difference between short and long paths. Agreement on that difference still leaves the choice of fall speeds and collection efficiencies to test.

## Three release positions can reveal errors that a mass budget misses

In [their coupled tests](https://gmd.copernicus.org/articles/19/11729/2026/#F11), Zhu et al. found that shortening the step or solving settling and collection together reduced excess growth of large drops. Their cloud had a distribution of sizes. In our two-size experiment, reducing the step from ten minutes to one lowered the gain inside the cloud from 35.27 to 23.56 mg/m². Doubling the number of mass intervals between the starting sizes at ten minutes changed the gain to 35.86 mg/m². Even the one-minute result remained well above the 16.08 mg/m² on the finest grid.

A useful next test would repeat all three releases on the coarse grid with simultaneous settling and collection. Our CARMA release lacked that option. If the difference between starts inside and above returns, update order helps explain the discrepancy. If collection from below persists, test how far transport alone spreads the layers. These idealized columns cannot tell us how much rain reaches the surface in CESM.

## Study resources

[Methods and physical controls](methods.md) · [Timing protocol and results](timing.md) · [Figure and result tables](../../../../website/public/study-data/zhu-drizzle/figure-data.zip) · [Download the replay](../../../../website/public/study-data/zhu-drizzle/replay.zip)
