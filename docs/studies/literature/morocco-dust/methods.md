# From one frozen drop per grain to a prediction at 1 km

How much can we infer without knowing which grains entered drops? The [chamber comparison](index.md) needs only the total surface, its share in a size class and the inferred ice count. Predicting delivery to 1 km also requires a distribution of sizes, a freezing probability and a model of vertical motion.

## Count grains before assigning freezing probabilities

[Vergara-Palacio et al., Table 1](https://acp.copernicus.org/articles/26/9113/2026/acp-26-9113-2026-t01.xlsx) give the starting dust number and area. We multiplied the [archived linear site density](https://doi.org/10.5281/zenodo.17933358) by that area to undo the normalization in [Eq. 7b](https://acp.copernicus.org/articles/26/9113/2026/). With area $S$ in µm²/cm³ and site density $n_s$ in m⁻², the implied ice count is $I=10^{-12} S n_s$ per cm³. Dividing by dust number checks the normalization against the same observations.

| Run | Dust/cm³ | Area, µm²/cm³ | Inferred ice as a share of dust number | Figure 13a reading |
| --- | ---: | ---: | ---: | ---: |
| 16 | 292 | 745 | 3.05% | ≈3.0% |
| 5 | 140 | 1,480 | 5.53% | ≈5.8% |

Let $c$ be the area fraction on grains with volume-equivalent diameter from 10 to below 62.5 µm. With a minimum surface of $\pi (10\,\mathrm{µm})^2$ per grain, their count cannot exceed $C=cS/(100\pi)$ per cm³. Each intact grain can initiate at most one primary event. We exclude fragmentation, secondary ice and changes in the remaining grains’ immersion or activity.

If active grains occupy separate drops, cutting the class leaves at least $I-C$. Uniform thinning leaves an expected $(1-c)I$. The minimum difference is $cI-C$. It is positive when the inferred ice per unit area exceeds the maximum number of large grains per unit area. Neither run has nonzero archived surface at a bin center above 52 µm. A real inlet must still measure any larger grains it removes.

For a positive area share, dividing the minimum difference by $c$ gives $I-S/(100\pi)$. At this 10 µm cutoff, the total surface alone determines the ice count at which the lower bound reaches zero. In run 16 that threshold is $745/(100\pi)$, or 2.37 ice particles/cm³. Even the lower estimate of 2.67 clears it. Run 5 has almost twice the surface, raising its threshold to about 4.71 ice particles/cm³. Reducing its central estimate by 40% gives only 4.65. Below the threshold, counting grains alone leaves the better inlet uncertain.

## Which reading controls the bound?

We read the cold red and blue diamonds in the [2067 × 2202 pixel Figure 13](https://acp.copernicus.org/articles/26/9113/2026/acp-26-9113-2026-f13.png) from the upper left. In panel a, 246 K is near pixel 145 with 229 pixels per kelvin. The active fraction is 1% at vertical pixel 147 and increases tenfold every 130 pixels upward. The centers for runs 5 and 16 are near (169, 48) and (222, 85). Both inferred fractions agree within a 6% relative reading tolerance.

In panel e, the bars span vertical pixels 2001 to 1529. The green segments extend down from the top to about 1793 and 1611. We use 56% and 17%, allowing about one percentage point for reading. The run 16 legend rounds to 20%. Using that instead raises the ice ceiling from 4.52% to 5.32%.

Reducing both inferred counts by 40% as a stress test based on the paper’s site-density uncertainty leaves a minimum difference of +0.51/cm³ in run 16 and −0.035/cm³ in run 5. The latter no longer guarantees an advantage. Separately, the lower whisker near pixel 152 in run 16 gives 2.67 ice particles/cm³. That leaves only +0.051/cm³ at the 17% reading. These checks vary one assumption at a time.

## How many drops are available?

If $A$ active grains per cm³ are randomly allocated to $L$ drops per cm³ with Poisson occupancy, the expected frozen count is $L[1-\exp(-A/L)]$. Treat the two central run 16 predictions as active grain counts for this illustration. At $L=10$, they give 5.73 and 5.23 frozen drops/cm³. This changes the assumed supply of drops without refitting the chamber data.

With separate drops, equal sample volumes and independent Poisson counts, a two-sided 5% test conditions on the total number detected. Under equal rates, either arm has probability one half. We average the two equal-tail rejection probabilities over possible totals. At the central minimum difference, 149 cm³ per arm gives about 92% power. If the cut arm reads 2% low and the uniform arm 2% high, 292 cm³ gives similar power. At the lower whisker, even ideal instruments need about 19 L per arm for 91% power in this calculation.

## A possible size distribution connects the chamber to the source

The paper already accounts for a finite freezing probability in Eq. 5. We use $1-\exp(-\lambda g)$ for an immersed grain of area $g=\pi D^2$ with diameter $D$ in metres. Fitting the run 16 ice count gives $\lambda=1.708\times10^{10}$ m⁻². This fit assumes every grain enters a separate drop and has the same activity per unit area.

The fit depends on how we reconstruct the 61 archived diameter bins. The archive describes `ds_dlogd` as a density but lacks the merged bin edges. Centered log widths assign 9.34% of area to grains at least 10 µm across. Treating the entries as relative weights gives 18.04%, closer to the plotted 17%. We chose the latter for this scenario. After normalization to the measured area, it recovers only about 63% of the measured number. We multiplied weights below 2.5 µm by a power of diameter, preserved their combined area and solved for the exponent that recovers total number. Dividing each bin’s area by its single-grain area gives its count. The chamber ceiling uses neither this reconstruction nor the fitted activity.

## What reaches 1 km in six hours?

For each of the [70 selected starts](data.md#select-the-source-intervals), Particula calculates dry settling speeds with drag and slip correction for spherical grains of density 2,600 kg/m³ in air at 273.15 K and 90 kPa. The run 16 freezing temperature applies only after transport. We start grains at the flux height, 2.58 m before 7 September 2019 at 10:15 UTC and 2.65 m thereafter.

The [sphere drag correction](https://github.com/uncscode/particula/pull/2497) reduced the 35 µm settling speed from 0.10108 to 0.09973 m/s. We evaluated both speeds on identical paths. The number reaching 1 km increased in 19 of 70 releases, with the maximum rising from 394 to 438. The measured-bin speeds stayed the same. No release changed the sign of its selective-minus-uniform difference under any of the four immersion assumptions.

We prescribe a mean ascent of 0.02 m/s and Gaussian velocity fluctuations with 60 s memory. The initial upward fluctuation has a Rayleigh distribution. Its scale and the target standard deviation of the subsequent fluctuations equal 1.25 times the measured friction velocity. We update this scale every 15 minutes and carry velocity forward. This extrapolation with height is an assumption.

A Warp kernel samples velocity and integrated displacement jointly every 1.25 s. For each size we subtract the settling speed times elapsed time from the same air path. The first boundary reached determines whether the grain deposits or reaches 1 km. Grains still aloft after six hours contribute to neither exit. We use 2,097,152 paths per start. Halving the step for the first release changed the fraction reaching 1 km by at most 0.000142 across sizes. This check includes sampling variation and covers one release.

## Compare equal areas within each release

For bin $i$, let $Q_i$ be the source number flux and $p_i$ the simulated fraction reaching 1 km. The uniform control delivers the same fraction of every bin, $u=\sum_i Q_i p_i g_i/\sum_i Q_i g_i$. The probability of entering a drop is $f_i=1/[1+(D_{50}/D_i)^4]$, or one for full immersion. The difference in potential ice per m² per second of emission is

$$
\sum_i Q_i (p_i-u) f_i [1-\exp(-\lambda g_i)].
$$

We take the median of these paired differences. For the coarse sensitivity, we add a 35 µm bin whose number flux supplies 10% of the original area flux. We recalculate $u$ with that bin in both sums. The large grains add considerable area per grain but can freeze only one drop each. At equal delivered area, assigning more of the uniform control to those grains can reduce its expected ice yield.

[Inspect the release tables and rerun the comparison](data.md)
