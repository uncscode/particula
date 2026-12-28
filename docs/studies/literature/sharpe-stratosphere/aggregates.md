# Does core size still help for soot aggregates?

Matching a mass-weighted core diameter sharply reduces the largest possible difference in absorption for [compact spheres](optics.md). We tested whether that reduction survives when particles with the same mass can have different shapes. Two published libraries of simulated aggregates and an independent set of urban measurements challenge different parts of the calculation. None samples the same particles as the DCOTSS images.

## The answer changes with the size window

We used [Beeler and Chakrabarty’s discrete-dipole calculations](https://doi.org/10.5194/acp-22-14825-2022) for coated black carbon (BC). Of 345 archived rows, 284 overlap the size limits of our model and have nonzero coatings. We converted the BC mass to a volume-equivalent core diameter at 1.8 g/cm³ and the coating mass to volume at 1.2 g/cm³. Each population is a weighted mixture of the same available rows. This first test uses no DCOTSS frequencies or positions.

We matched particle count, BC mass and coating mass in each of five host bands split at 200, 300, 400 and 500 nm. For each row we also calculated a centered compact sphere with the same volumes, using 532 nm and refractive indices of 1.55 for the coating and $1.95+0.79i$ for BC. The paper’s Figure 4a and tabulated MAC values support the choice of a clear-coating reference. The workbook does not identify all optical constants, so a difference between optical calculations cannot be attributed entirely to shape.

| Response and particle selection | Matched counts and masses | Also match $D_{43}$ | Fraction left |
| --- | ---: | ---: | ---: |
| Centered sphere, 284 rows | 4.98 | 2.30 | 46% |
| Published aggregate, 284 rows | 6.19 | 4.40 | 71% |
| Centered sphere, all 345 rows | 8.36 | 3.54 | 42% |
| Published aggregate, all 345 rows | 9.11 | 4.42 | 48% |

*Entries give the largest attainable differences in mass absorption cross section (MAC) in m²/g BC. Here $D_{43}$ weights the volume-equivalent core diameter by BC mass.*

Why does matching diameter seem more useful in the full aggregate library? The gap left after matching barely changes, from 4.40 to 4.42 m²/g BC. Restoring bare BC and particles outside the window increases the starting gap from 6.19 to 9.11. Use the unrounded widths in [`aggregate.csv`](data.md#download-the-tables) to calculate the fraction left. For the full library, 4.41749 divided by 9.11042 gives 48.49%, just below the boundary for rounding to 49%.

Changing the optical calculation can have a much larger effect on the same pair. The populations that retain the 4.40 gap give a signed difference of just −0.04 m²/g under the sphere calculation. The 2.30 in the sphere row comes from choosing the pair that disagrees most under that calculation.

In a [second library](https://doi.org/10.5194/acp-24-8821-2024), coatings surround individual primary particles. Matching the diameter reduces the gap only from 1.378 to 1.354 m²/g BC at 530 nm. The coating absorbs at this wavelength, so the numerator includes a contribution from material other than BC.

## Does a shape label have to stay with each particle?

A pooled compact fraction leaves open which cores are compact. We therefore tested a stronger requirement. Match parcels of BC mass between two populations in the same host band, with both core and host diameters differing by at most 2% of their respective pair means. Match coating mass by band and $D_{43}$ overall. Require each population to reproduce DCOTSS carrier frequencies by flight and band and the per-flight mean EC fractions under the particle-average reading of S4. This transfers a frequency pattern to simulated BC. The library has no measured EC positions.

For the first archive we labeled aggregates with fractal dimension $D_f=3$ as collapsed. Matching the **pooled BC mass fraction** in this class leaves a gap of 2.06 m²/g BC, close to 2.13 without the class constraint. Requiring the class to agree within each matched pair lowers the gap to 0.88. The pooled pair has MACs of 16.02 and 13.95 even though both assign about 48% of mass to the collapsed class.

The improvement depends on just 77 collapsed rows. Removing them leaves 0.88 for all three comparisons. Moreover the archive has few independent geometries at a given mass and shape. Matching increasingly fine labels can identify the original row by construction. A threshold at $D_f=2.2$ leaves a gap of 1.53 despite retaining the same number of eligible pairs as the collapsed split. The result reflects the specific construction of the collapsed particles.

The flight frequencies and close matching of individual sizes restrict these pairs further than the band totals in the first test.

![Pairing the shape label halves the gap in the discrete-dipole library. In the coated-cell library the gap falls by at most 13%. In the first library finer labels eventually identify individual rows and eliminate the gap.](../../../images/sharpe-stratosphere/shape.webp)

*Figure 4. A compares a label pooled by BC mass with the same label attached to each matched pair. Both archives use the flight size frequencies without the S4 composition constraint here. B restores S4 in the first archive. Diamonds give gaps for the collapsed split, a different threshold, three classes and exact fractal dimension. Vertical ranges show 99 reassignments of two or three labels chosen to keep similar numbers of eligible pairs.*

[Romshoo et al.](https://doi.org/10.5281/zenodo.7523058) provide a second test with a different construction. Their coated particles have BC mass fractions of at least 0.180, too high for several of the S4 constraints. We therefore omitted S4 from **both** archives for Figure 4A. For the second we used the two highest of eight fractal dimensions, $D_f\ge2.7$, because there is no class at 3. The test specified a twofold reduction from pooled to paired labels before calculating the result.

| Particle library | No labels | Pooled | Paired |
| --- | ---: | ---: | ---: |
| Discrete dipoles, nominal 532 nm | 2.188 | 2.187 | 1.067 |
| Coated cells, 530 nm | 1.051 | 0.765 | 0.668 |
| Coated cells, 660 nm | 0.995 | 0.564 | 0.557 |

*Largest MAC differences in m²/g BC. We imposed the five broad size frequencies. In the coated-cell library, identical conditional mixtures can be split among flights within each band to recover their frequencies. Reported cross sections and the BC mass denominator follow each library.*

Pairing fails the twofold criterion in the second library. At 660 nm, where the coating is transparent, the change is less than 0.01 m²/g BC. These data give little basis for prioritizing a particular compactness label on a new flight. A convincing test would need multiple independently generated shapes per mass and label, along with an observable definition of that label.

## Does the optical model survive a different measurement?

[Wei et al.](https://doi.org/10.5194/acp-26-2881-2026) measured the distribution of coating-to-BC mass ratios in Hangzhou. We used the [six number histograms](https://doi.org/10.6084/m9.figshare.31131391.v1) at total particle masses of 4.35 and 9.38 fg in three cases. The article’s qualitative conclusions were known before choosing the tests. We fixed the comparison before analyzing the numerical worksheet.

For each histogram, we held count and mean BC mass fixed and varied the distribution over the reported mass-ratio grid. We then added its measured-distribution $D_{43}$, inferred at 1.8 g/cm³ for BC and 1.5 g/cm³ for coating. At 630 nm we used a core index of $1.85+0.71i$ and coating index 1.50. We asked whether adding the diameter at least halved the range of calculated MAC in at least five of six cells.

- With centered spheres the test passed in all six. Allowing 21 displacements up to 99.5% of the available radius also gave six passes.
- A coating-dependent transition between bare and centered absorption gave **zero passes**. We used the [Liu et al. parameterization](https://doi.org/10.1038/ngeo2901), with a centered fraction of zero through mass ratio 1.5, $0.57\,\mathrm{MR}-0.74$ between 1.5 and 3 and one at and above 3. This is a rival optical response for the same mass inventories.

The measured scattering channel exposes a further limitation. At 1064 nm, all six lightly coated groups (mass ratios 0.5–1) have median observed-to-centered scattering ratios of 0.59–0.87. The displaced-sphere calculation stays above 0.98 for that range. A 10% allowance still leaves the low medians below the calculation. Only three ratio bins contribute to each such median. We could not reproduce the absolute centered denominator from the worksheet using total scattering or the angular checks at 45° and 135°. [Instrument response and the leading-edge reconstruction](https://doi.org/10.5194/amt-17-3719-2024) matter, so this mismatch cannot isolate morphology.

### Hourly absorption is a separate check

Wei et al. also report absorption enhancement at 630 nm relative to a bare reference extrapolated to zero coating, 9.08 ± 0.53 m²/g BC. They estimate 26–32% uncertainty in the enhancement. The following are means of the authors’ hourly series on the same complete records for all four columns.

| Case | Hours | Measurement | Uniform model | Resolved model | Empirical model |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 416 | 1.08 | 1.79 | 1.60 | 1.22 |
| 2 | 91 | 1.87 | 1.75 | 1.61 | 1.48 |
| 3 | 70 | 1.58 | 1.69 | 1.56 | 1.34 |

*There were 733 hours with a measured value and 577 with all four series. Hours share air masses. The authors’ empirical column is separate from our Liu transition test.*

The resolved model is high in Case 1 and low in Case 2. Even with an informative particle-size summary, a calculation can tightly constrain the wrong response. The urban comparison supplies an independent reason to require optical closure before interpreting a small model gap as measurement accuracy.

[Return to the study](index.md) · [Compact calculations](optics.md) · [Archive versions and replay](data.md)
