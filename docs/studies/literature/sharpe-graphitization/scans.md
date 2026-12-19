# How stable is the carbon signal across scans?

At 320 eV, pooled area-integrated optical density fell by 26.5% between a four-energy X-ray map and a longer stack of the same seven X2 particles.
At 285.4 eV, near the C=C resonance, it rose by 4.6%.
The near-edge to post-edge ratio rose mainly because its denominator fell.
The data come from a separate study of related material, with no heating step documented between scans.

## How large is the near-edge to post-edge ratio in related X2 material?

Morales et al. studied waste condensates from cured-in-place pipe installations.
The 2020 archive contains four-energy maps and stacks of 95 or 96 images at successive photon energies.
X2 came from a different resin formulation than X1, X4, and X5.
The labels identify related materials across studies, and the particle matches are within the 2020 archive. [Morales et al.](https://doi.org/10.1038/s41565-022-01219-9), [2020 scan archive](https://doi.org/10.4231/XR71-ZM27), [Sharpe heating comparison](evidence.md).

The one-band test for Sharpe’s X2 sample permits 42% post-edge retention only if the starting ratio is at least 0.405, given the heated ratio of 0.965.
Across 11 usable X2 particles in the archive, the band ratio ranged from 0.058 to 0.112 (mean 0.074) after subtraction of the mean optical density at energies up to 282 eV.
With the baseline included, the range was 0.311–0.418.
The baseline sensitivity, small sample, and lack of matched particles across studies leave the initial ratio in Sharpe’s experiment unknown.

## Do other materials show the same scan dependence?

We examined X2 first, then fixed the matching rule and made a prediction before examining the intensities for the other three materials.
We expected the 320 eV integral to fall below 80% of its map value and the 278 eV integral to stay within 20%.
X1 and X4 met both criteria.
X5 missed the 320 eV criterion, with a weak signal from one matched field.

![Pooled and field-level ratios of the later X-ray stack signal to the earlier map signal. The pooled ratios at 320 eV fall to about three quarters in X1, X2, and X4 and to 98% in X5.](../../../images/sharpe-graphitization/scans.webp)

*Stack-to-map ratios by energy. For the diamonds, we sum the particle signals before dividing. The circles show the seven fields individually. Some field ratios overlap at this scale. The 19 matched particles share measurement conditions within their respective fields.*

| Material | Matched particles | 278 eV | 285.4 eV | 320 eV | Fold change in the 285.4-to-320 eV ratio |
|---|---:|---:|---:|---:|---:|
| X2, first comparison | 7 | 0.991 | 1.046 | 0.735 | 1.423 |
| X1 | 4 | 0.965 | 1.001 | 0.767 | 1.306 |
| X4 | 5 | 0.973 | 0.969 | 0.783 | 1.237 |
| X5 | 3 | 1.149 | 1.173 | 0.977 | 1.200 |

*Signal ratios are dimensionless. Each energy column uses the sum of signed optical density times pixel area in each scan, with no subtraction of the 278 eV signal. Giving each particle equal weight gives mean 320 eV ratios of 0.674, 0.744, 0.770, and 0.971 in row order.*

In X4, the near-edge signal fell while its ratio to the post-edge signal rose 24%.
For X2, using the 278 eV signal as the denominator reduces the apparent rise from 42% to 5.6%.
Both choices lack an independent check of stability.

We tested a smooth background equal to the 278 eV signal times $(278/E)^p$ at energy $E$, with $p=2.5$ or 3.
After subtraction, the near-edge to post-edge ratio rises by factors of 1.71–1.76 in X1 and 1.37–1.39 in X4.
For X2, the ratio rises by 2.34–2.50. The subtraction leaves one particle with a negative near-edge signal, illustrating sensitivity to the baseline.
These scan ratios have different definitions and inputs from the published sp² index and provide no correction for the heating result.

### Particle matching and sensitivity to scan processing

We located particles on the channel nearest 288.6 eV by applying a Gaussian filter with a standard deviation of one pixel, then requiring optical density above 0.15 and at least 25 connected pixels.
We rejected edge fragments.
We required a unique earlier map match on the same day, with a center separation of at most 0.25 µm in stage coordinates, a diameter ratio of 0.75–1.33, and a nominal dwell of 1 ms per pixel in both scans.
A single rounded particle can be ambiguous.
Neighboring particles align in both X2 fields.

Within each scan, we aligned channels by integer cross-correlation, expanded the particle masks by two pixels, and summed $-\ln(I/I_0)$ times pixel area.
The blank $I_0$ was the median intensity outside the 0.08 optical-density mask expanded by four pixels.
We rejected pairs with nonpositive intensities and omitted missing pixels after registration.
Across the four channels, X1 had two missing pixels and X5 had eleven. X2 and X4 had none.
Restricting the peak optical density at 278, 285.4, and 320 eV to at most 1.5 in each scan leaves six X2 particles and a 320 eV ratio of 0.693.

- Changing the masks, blanks, and registration gives X2 post-edge ratios of 0.733–0.752, rounded.
- Varying transmission blur, two-pixel binning phase, one-pixel shifts, and aperture by field and channel widens the X2 range to 0.686–0.795. The same perturbations can erase the X4 rise in the near-edge to post-edge ratio.
- Applying the largest mean residual from a complete 8 × 8 blank tile uniformly across each aperture, independently by channel and scan, can just erase the rise in the X2 near-edge to post-edge ratio. The 320 eV decrease persists. These checks vary measurement choices without assigning probabilities to the perturbations.

## Can the same pixels change classification?

Morales et al. used a pre-edge to post-edge ratio above 0.5 to flag inorganic-rich pixels.
We applied that threshold to the common coverage of centroid-matched particle cores eroded by two pixels.
We required the pre- and post-edge optical densities to lie in (0, 1.5] in both scans.
Of 1,118 X4 pixels, 470 passed on the map and 859 on the stack, a rise from 42% to 77%.
For 2,933 X2 pixels, the count rose from 2 to 504.
Neighboring pixels are correlated. [Morales et al., Supplementary Note 10](https://media.springernature.com/full/springer-static/esm/art%3A10.1038%2Fs41565-022-01219-9/MediaObjects/41565_2022_1219_MOESM1_ESM.pdf#page=25).

We used the same pair of energies to estimate apparent organic and inorganic volumes.
Let $A$ and $B$ be the integrated signals at 278 and 320 eV.
In a fixed two-component absorption model, organic volume is proportional to $B-\gamma A$, where $\gamma$ is the inorganic absorption coefficient at 320 eV divided by that at 278 eV.
The organic coefficient and density cancel when we divide the stack estimate by the map estimate, so changing the organic surrogate alone gives the same volume ratio.

For ammonium sulfate, $\gamma=0.751$.
In X2, the apparent organic volume ratio between the stack and map is 0.680, or 0.577–0.799 under the blank perturbation.
Allowing $\gamma$ anywhere from zero to one still gives lower organic contrast in the stack in both fields.
With calcium carbonate as the inorganic surrogate, the apparent organic volume ratio is 0.593.
With ammonium sulfate and sucrose, the apparent sulfate volume triples from 0.067 to 0.199 µm³.
Substituting adipic acid for sucrose gives a factor of 1.64 for the apparent sulfate increase.
Using oxalic acid gives negative volumes.
Changes in specimen signal during a scan can produce such inconsistencies in the inversion, leaving the actual salt content unresolved.

### Does the inversion recover known mixtures?

We checked the inversion against standards prepared from known mixtures of ammonium sulfate and sucrose.
Before reading the intensities, we chose the twelve Stage C short scans.
Two lacked the locating channel.
For the other ten, we used the same segmentation and summed the registered pre- and post-edge signals.
We computed the dry recipe volumes using densities of 1.77 g/cm³ for ammonium sulfate and 1.59 g/cm³ for sucrose.
We required the same ordering and absolute deviations below 0.10 for all three mixtures. [Fraund et al., measurements of standard mixtures](https://doi.org/10.5194/amt-12-1619-2019).

| Sulfate-to-sucrose mass ratio | Particles | Recipe organic volume fraction | Recovered organic volume fraction |
|---|---:|---:|---:|
| 10 to 1 | 59 | 0.100 | 0.112 |
| 1 to 1 | 52 | 0.527 | 0.479 |
| 1 to 10 | 52 | 0.918 | 0.876 |

The short scans met both criteria for the feed recipes.
Long-stack performance and the composition of waste condensate remain unverified.

## How could we test for a dose effect?

The full scans acquired 278 eV first and 320 eV tens of minutes later, so dose, elapsed time, instrument response, and energy order vary together.
The pooled X2 signal near 288.6 eV also rose 35%.
The two scans sample slightly different energies on a steep peak, adding another source of signal change.
None of the 17 full scans includes both a region covered by an earlier map and a region outside it.
A comparison between fields changes the particles as well as their exposure.

On fresh material, acquire identical short maps before and after a stack of a randomly chosen half of the field.
Include a map-only repeat, vary dwell, and reverse the stack’s energy order in replicate fields.
A change that persists in the second map only in the half exposed to the stack would support a dose effect.
A change seen only during the stack would implicate scan mode or timing.
A change across both halves would point to a shared exposure or drift.
Irradiation can alter other organic materials, and its effects on these particles remain unmeasured. [Soft X-ray irradiation](https://doi.org/10.1107/S0909049503003261), [electron irradiation](https://doi.org/10.1046/j.1365-2818.1998.00376.x).

[Vapor exchange in the airborne experiment](heating.md) · [Scan inputs and replay instructions](data.md)
