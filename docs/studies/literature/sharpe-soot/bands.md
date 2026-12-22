# How to reproduce the Soot Index from four energies

To reproduce the four-energy index, put all four readings on the scale used for calibration. [Sharpe et al.](https://doi.org/10.1021/acs.analchem.6c04225) specify normalized optical density. Their figures favor the scale of the plotted spectra or something close to it. We could not determine from the publication alone how to put an arbitrary four-point measurement on that scale.

## Two comparisons answer different questions

The conventional map first flags candidate elemental carbon (EC). Page 29822 compares the optical density at 285.4 eV divided by the carbon jump, $D(320)-D(278)$, with the same quantity for highly ordered pyrolytic graphite. The cutoff is 0.35 times the graphite ratio. For these candidates, the paper uses **SI above 0.1** for soot carbon and below 0.1 for brown carbon. The printed inequalities leave exact equality open. We count only strict exceedances as positive. Other chemical masks may overlap.

For normalized optical densities $a,c,g,j$ at 285.4, 288.5, 307.0 and 320.0 eV, respectively, the equation on page 29824 is

$$
\mathrm{SI}=\frac{g-c}{g+c}\,\frac{ga}{j}.
$$

The first factor compares a graphitic feature with an oxygenated feature. The second weights the contrast by signal strength and aromatic content. The four energies describe this second stage. A separate pre-edge reading remains useful for determining the carbon jump, the initial mask and the background.

To evaluate the index, the authors used $R$, the ratio of fitted graphitic to aromatic peak areas from the full scan. The authors classify $0.3<R<0.4$ as mixed and $R\geq0.4$ as soot dominated. Both count as containing soot. The cutoffs are empirical.

| Reading of the reference spectra | Above cutoff among 12 with $R>0.3$ | Above cutoff among 25 with $R\leq0.3$ |
|---|---:|---:|
| Conventional graphite band in Figure 2B | 12 | 15 |
| Published index in Figure 3 | 12 | 1 |
| Index from our traces of the fitted curves, full peak | 11 | 1 |

The first row uses the authors’ color bins. We calibrated ten vertical and six horizontal grid lines in the journal PDF and read each vector marker in Figure 3. The nearest index values on opposite sides of 0.1 were 0.075 and 0.122. Using the bounding box center instead of the centroid for triangles changed no calls. The single discordant point has $R=0.260$ and SI 0.164, consistent with the paper's account of a flaming wood sample. The article reports 36 agreements in 37. Reapplying the index to [digitized fits](spectra.md) gives 35. In particular, S12 gives 0.085 in our reconstruction against 0.127 from its position in Figure 3.

These comparisons use particle spectra and include calibration materials. The map procedure first applies the EC screen to each site. An apparent index crossing alone need not survive that screen. For example, S15 gives a four-point-normalized index above 0.1 but only about 0.245 on the graphite scale.

## What scale do the figures support?

Multiplying all four optical densities by $s$ multiplies SI by $s$. Thus the index changes with a common scale even though its sign and $R$ stay fixed. We tested the displayed vertical axis of each fit, division by the largest optical density over the full scan, division by the largest of the four samples, and division by the carbon jump.

We matched the 28 nonzero ratios in Figure 3 to the ordered bars in Figure 2B, which agreed in height within 0.005. We left the nine ties at zero unassigned. Figure 1 provided a separate check on tracing. Its blue data gave conventional ratios of 0.425 and 0.563, close to the published 0.43 and 0.57. The respective index values on the plotted scale were 0.001 and 0.212.

| Divisor applied to the plotted fits | RMS difference from 28 published index values | Best RMS across five common energy offsets |
|---|---:|---:|
| None | 0.0153 | 0.0120 |
| Full maximum | 0.0156 | 0.0123 |
| Four-point maximum | 0.0420 | 0.0420 |
| Carbon jump | 0.2131 | 0.171 |

The offsets were 0, ±0.1 and ±0.3 eV for the interior channels with 320 eV fixed. These residuals include digitization, assumed baseline, smoothing and any difference between evaluated points and fitted curves. The first two rows are too close for us to identify a unique rule. Even the best common multiplier for the plotted fits, 0.951 at zero offset, leaves an RMS discrepancy of 0.0125. Reading only the blue data marks gives 0.0471 and 0.0485 for the full and four-point maxima, respectively, and 0.133 for the jump. This evidence concerns the spectra in Figure 3. The map itself supplies no maximum between the four energies. The article estimates roughly 0.02 eV and 0.05 normalized optical density uncertainty in its own digitization of earlier work. Those numbers do not describe the error distribution of our traces.

For maps, the [cited public MATLAB routine](https://github.com/MFraund/STXM_GUI/blob/1ff6c2d129193cf2d2d6e768ee1c289542407a2a/Functions/Elemental%20Mapping/CarbonMapsSuppFigs.m#L185-L225) subtracts a pre-edge term in the aromatic numerator, uses a graphite factor of 0.4512/0.8656 and applies spatial filtering. The printed numerator on page 29822 has no explicit subtraction. We use a zero pre-edge baseline in the model and the S3 graphite curve. The public routine establishes a conventional workflow. It did not supply the missing index normalization for the published maps.

## Four identical readings can conceal two different maxima

Consider linear combinations of [the fitted optical depths](data.md) scaled to unit carbon jump. Both mixtures below assign 18.65% of that jump to the same hexane soot reference S5. This equality constrains a spectral weight. It says nothing about grams of carbon. S16 itself is the discordant wood sample, so the remaining terms need not be soot-free.

| Mixture | Other contributions to the jump | Peak energy | SI with full maximum |
|---|---|---:|---:|
| Higher index | S16 11.88%, S17 65.72%, S28 3.75% | 292.4 eV | 0.114 |
| Lower index | S15 43.95%, S25 10.79%, S27 26.61% | 299.9 eV | 0.086 |

![Two combinations of reference spectra have the same four readings. The larger peak between the channels lowers the index from 0.114 to 0.086.](../../../images/sharpe-soot/same-readings.webp)

*The points show the four sampled energies. Both curves have the same carbon jump. The extra energy at 297 eV samples a region where they diverge.*

The four readings in energy order are 1.1280, 1.0989, 1.3917 and 1.0000. Both pass the aromatic screen at 0.482. Both give SI 0.133 if normalized to the four readings alone. The disagreement arises only when the maximum elsewhere in the spectrum enters the divisor. A laboratory that specifies a common scale from the four readings would obtain a single answer. The mixtures were selected to show the ambiguity and have no assigned atmospheric frequency.

## One extra energy helps on the reference library

How much can the true maximum exceed the sampled maximum? We tabulated 421 energies from 278 to 320 eV and allowed nonnegative mixtures of S2, S5, S8, S9 and S13–S36 except the three Cheng spectra S18, S33 and S34. For each candidate energy we maximized the mixture optical density subject to a maximum of one at every sampled energy. This rescaling gives the largest possible peak ratio. A linear inequality enforces the graphite screen. We checked each optimum against its dual bound.

We chose extra channels one at a time to minimize the worst ratio before imposing the screen. After imposing it, the 25-curve bound fell from 1.974 to 1.141 with 297.0 eV, then to 1.106 with 292.7 eV as well. Pine S14 alone set the first bound. Potassium features around 297 eV can dominate the scale. Removing S14 and S15 lowered the first bound to 1.551. Expanding to all 37 spectra raised the five-energy bound to 1.210 and adding the 20 heated spectra raised it to 1.391.

The limit failed on individual rays in the [Cheng archive](imaging.md). Of 871 aromatic-screened rays with positive readings in all four channels, 526 exceeded the nominal five-energy bound of 1.141. Only one of 13 eligible whole-particle averages exceeded it. The maximum of many noisy readings can be high even when the underlying curve is ordinary. Channel registration and spectral composition also differ. The full maximum yielded 39 positives. The four-point maximum added 12 and the five-point maximum still added ten.

**Record the divisor and acquire full scans on a subset.** A fifth point can check a particular family of spectra. It did not recover the missing scale reliably on a new map. [Repeating selected sites](maps.md) addresses a different uncertainty, whether the spatial pattern persists.
