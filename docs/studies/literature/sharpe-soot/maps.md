# One flaming particle gives a reason to repeat a small part of the scan

The flaming particle in [Figure 4B of Sharpe et al.](https://doi.org/10.1021/acs.analchem.6c04225) looks speckled. Is there a region where nearby sites tend to have the same label? Across the whole map we found about as many transitions between soot and brown carbon as a random shuffle would produce. One disk had an unusually high concentration of soot labels. A single exchange of labels made that result inconclusive.

## Recovering sites from a printed image

From variations in image intensity we estimated the period and phase of the displayed grid in each direction. We sampled the center of each cell and compared its color with the printed key, masking legends and scale bars. We registered the conventional and revised images independently. The conventional EC mask coincided exactly with the union of the soot and brown carbon masks. The two versions also agreed on the whole particle footprint.

| Figure | All particle sites | Conventional EC | Soot | Brown carbon | Soot among EC |
|---|---:|---:|---:|---:|---:|
| 4A, brown carbon proxy | 2,237 | 1,526 | 0 | 1,526 | 0% |
| 4B, flaming | 2,299 | 1,517 | 917 | 600 | 60.4% |

These are reconstructed site counts. We lack the instrument's original per-energy counts, normalization and masks. Moving the sampling grid of 4B by a quarter of a **rendered image pixel** along either or both axes changed at most one assignment with linear or cubic interpolation. Nearest-neighbor sampling changed as many as 14. A full image pixel of displacement changed up to 170. These checks measure uncertainty in reading the image. They do not test registration of the original energy channels.

The collages in Figure 5 include rescaled images. We therefore counted colored image area separately. With a blue-channel floor of 30, green below 145 and red below 165 on an eight-bit scale for gray pixels, gray occupied 61.0%, 3.2% and 0.45% of gray plus gold area in the flaming, smoldering and proxy panels. Admitting dark boundary pixels raised those estimates to 63.8%, 6.1% and 1.46%. The flaming collage includes the particle in 4B. The ordering supports the paper's qualitative comparison. Pooling area gives more weight to larger images, and no particle abundance follows from these illustrative collages.

## A global count and a local exception

We held all 1,517 eligible positions and the two totals fixed. Of 2,809 horizontal or vertical neighbor pairs, 1,357 had different labels. Under random assignment without replacement the expected count is

$$
2809\frac{2(917)(600)}{1517(1516)}=1344.06.
$$

In 19,999 shuffles the central 95% range was 1,293–1,394. The two-sided permutation probability was 0.619. This null is conditional on the eligible footprint. Independent label errors, unresolved small domains and genuine fine mixing can all produce it.

The test can detect large coherent patterns. In 2,000 trials per setting we assigned the 917 closest sites to a random center to soot, retained a random subset of the map and shuffled the rest. At a two-sided 5% cutoff, power was 53% for a 20% retained subset and 99% for 30%. Those percentages describe how we injected a pattern. They cannot estimate how much soot is present.

After examining the picture and short lags, we compared 34 more statistics covering direction, distance, edges, gradients and disks. We used the largest absolute standardized departure in each shuffle to account for that search. The [disk in the comparison](index.md) at row 44, column 34, radius four sites, held 45 soot labels among 49 sites. The adjusted probability was 0.026. Restricting shuffles by distance from the particle edge gave 0.027. Exchanging a strategically placed soot label inside with a brown label outside raised the unrestricted probability to 0.199. Exploratory selection and that sensitivity make the disk a target for fresh data.

## A local repeat should test two spectral changes

Locate the disk with an independent image. Compare it with the 161 eligible sites more than five and at most nine sites from its center. The original map assigned 100 of those surrounding sites to soot. The annulus is a local comparison with mixed labels. Fix both regions before looking at the repeat. Record counts at 278, 288.5, 301, 307, 315 and 320 eV. A full repeat of the [index](bands.md) also needs 285.4 eV.

Pool the transmissions in each region before taking their negative logarithms. After pre-edge subtraction, use the 320 eV jump $j$ to scale two measurements. Require **both** lower $D(288.5)/j$ and higher curvature

$$
K=\frac{D(307)-[8D(301)+6D(315)]/14}{j}
$$

in the disk. A ratio that uses the 307 eV signal in both tests can respond twice to an error in that one channel. The revised pair still shares the jump. Neither contrast identifies a material by itself.

We simulated new Poisson counts in both regions with 100 blank sites. We used the difference between the two Figure 1 spectra to change composition while conserving each energy's integrated optical depth. For the alternative, we chose a test effect without estimating it from the map. The intrinsic 288.5 to 307 ratio was lower by 0.15 inside. We tested a step and a tapered thickness profile, maximum nominal 307 eV signal of 0.25 or 0.5 above background, Gaussian blur one site wide at half maximum and a 307 eV displacement of up to a quarter site. The estimated standard errors propagate the pooled counts and shared blank. We required both signed changes to exceed 2.371 standard errors, a conservative threshold carried over from an earlier ratio simulation.

| Test with 4,096 effective blank counts per site per energy | Fraction passing both conditions |
|---|---:|
| No contrast | 0–0.06% |
| Imposed contrast of 0.15 | 86.5–100% |
| No contrast, one biased channel | 0.08–1.02% |
| No contrast, 2% loss at 288.5 and 2% gain at 307 | 0.26–8.76% |
| No contrast, 5% loss at 288.5 and 5% gain at 307 | 17.6–93.2% |
| No contrast, 10% loss at 288.5 and 10% gain at 307 | 90.0–100% |

We ran 5,000 trials per setting. The 95% Wilson interval for the lowest nominal power was 85.5–87.4%. Using half the pre-edge counts, three quarters at 320 and 1.25 times as many at 301, 307 and 315 raised minimum nominal power to 91.4% for the same incident counts. That allocation was tested only in the nominal scenarios.

Errors of opposite sign in two channels gave the most false positives. Even a two-channel test can repeatedly confirm an artifact. Record beam position, bracket the acquisition with standards, reverse energy order and test fresh locations at reduced exposure. Counts are a design variable here. They provide no safe dose estimate. The article discusses radiation sensitivity of oxygenated features, and the [heating controls](controls.md) show why the chemical history also matters.

## How many sites should agree on a second map?

A whole-map repeat avoids choosing the disk after seeing the labels. Fix the 1,517 eligible sites and register the two maps using independent landmarks. If both assign 917 sites to soot, the number $K$ assigned to soot twice under an independent random placement follows a hypergeometric distribution with population 1,517, marked count 917 and draw size 917. Counting both labels gives $2K-317$ agreements.

Chance agreement averages 52.18%. The first count with one-sided probability below 0.05 is **825 agreements** (54.38%, $p=0.041$). The preceding attainable count, 823, gives 0.052. This minimum corresponds to Cohen’s $\kappa$ of only 0.046. It would be weak evidence of reproducibility. A point estimate of $\kappa\geq0.6$ would require at least 1,227 agreements. That illustrative target says nothing about chemical accuracy.

Recalculate the null if the second total changes. Holding the totals fixed within each of 17 distance bands one site wide from the particle edge raises the first count to 839, by convolution of the separate overlap distributions. A horizontal or vertical shift by one site made this same image agree with itself in only 51.8% or 51.6% of the shared footprint. Shared artifacts can increase agreement. Registration error or beam damage can destroy it.

These repeat scans ask whether a spectroscopic contrast persists. To establish which phase absorbs most light, we need [a separate optical test](closure.md).
