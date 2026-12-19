# What would selective loss have to remove?

A carbon resonance can become more prominent when heating removes material that absorbs mainly elsewhere in the spectrum.
We compared projected shrinkage and carbon K-edge spectra to test whether selective loss could explain the reported enrichment.
X2 gives the strongest test because its particles shrank relatively little while its near-edge to post-edge signal ratio rose sharply. [Sharpe et al.](https://doi.org/10.1080/02786826.2026.2759833).

## How far did the particles shrink?

Sharpe et al. nebulized waste condensate from cured-in-place pipe installation and deposited the dried particles on copper grids.
They held samples for five minutes after the temperature stabilized.
In calibration trials, the heater reached its target in 85–136 seconds and overshot once by 20 °C.
We used the corrected temperatures for the representative tracks in Figs. S2–S5.
The time axis in Fig. S1 is schematic, so it cannot support a time-integrated rate. [Supplementary Note 1](https://ndownloader.figshare.com/files/71602292#page=3).

For each of the $n$ tracks, $d_i$ is the ratio of projected diameter to its starting value.
The table gives the range of $\sum_i d_i^3/n$, the equally weighted mean of the volume fractions if each particle keeps its shape.

| Material, grid and tracks | 100 °C | 200 °C | 313 °C | 389 °C |
|---|---:|---:|---:|---:|
| X1, B1, 5 | 0.468–0.796 | 0.395–0.543 | 0.238–0.530 | 0.198–0.406 |
| X2, L9, 5 | 0.733–1.009 | 0.813–0.962 | 0.606–0.888 | 0.501–0.729 |
| X4, L6, 4 | 0.346–0.832 | 0.445–0.794 | 0.345–0.718 | 0.256–0.577 |
| X5, L2, 5 | 0.480–0.831 | 0.457–0.785 | 0.424–0.651 | 0.199–0.543 |

*Ranges reflect alternative readings of the plotted tracks and allow apparent growth. X4 spans two regions. Sampling variation across particles, fields, and installations remains unknown.*

Sharpe et al. describe early and late shrinkage.
By 100 °C, the upper bound falls below one for three materials.
For all four materials, the ranges at 313 and 389 °C overlap, leaving late shrinkage poorly constrained. [Article abstract](https://scixplorer.org/abs/2027AerST..61...71S/abstract?ads_compat=1&fromADS=true).

### Reading overlapping curves

We used the zero and unit ticks in each embedded plot to read the centers of the outermost open circles, allowing six pixels from rim to center.
These outer markers require at least one track at each extreme.
To bound the other tracks, we read separate strokes just before each marker.
Each separated stroke at a given column requires a distinct track because a straight segment crosses that column only once.
A merged stroke can hide several tracks.

At a distance $w$ times the plotted interval back toward the previous marker, the vertical coordinate is $z=(1-w)d+w d_{\rm prev}$.
We solved for $d$ while letting the previous marker value $d_{\rm prev}$ span its full range.
We widened each stroke by one pixel at both edges and let each diameter ratio vary by ±0.025, about four vertical pixels.
Any unresolved tracks can lie anywhere between the outer markers.
We intersected these bounds on the mean with the bounds from the extrema alone.
The final envelope spans three alpha thresholds (80, 128, and 170 on a 255 scale) and three offsets (9, 10, and 12 pixels, or 8, 10, and 12 at 389 °C).

Even using only the extrema, X2 exceeds X1 by at least 5.1 percentage points at 200 °C and 2.2 points at 389 °C.
With the strokes, the minimum differences are 27.0 and 9.5 points, rounded.
Doubling the diameter allowance to ±0.05 leaves a 15-point gap at 200 °C and removes the guaranteed separation at 389 °C.

### Does the largest particle retain the greatest fraction?

Segmented at half the local contrast, the largest X2 object in the montage (particle 4) measures 24.93 pixels in area-equivalent diameter before heating and 18.47 pixels afterward.
It accounts for 95% of the initial sum of cubed diameters.
The ratio of the final sum to the initial sum is 0.429, compared with an unweighted mean of 0.710 across the five individual fractions.
Several smaller objects span just a few pixels, so the montage supports a check on weighting and ordering only.

To test the ranking, we varied the segmentation threshold independently from 35% to 65% of the contrast between each particle center and its surrounding annulus.
Allowing an additional pixel on each diameter and a 2% adverse scale change gives particle 4 a final-to-initial diameter ratio of at most 0.875.
The highest final marker puts at least one particle’s diameter ratio at 0.926 or higher after the ±0.025 allowance.
If the montage and curves show the same five particles at comparable scale, at least one smaller particle retained a greater fraction of its diameter.
The guaranteed ordering disappears when the montage diameter allowance reaches 1.62 pixels.

In a single-pool model, a fraction $q$ of the volatile material survives and the stable fraction $f$ remains.
The total retained fraction is $R=f+(1-f)q$.
Suppose a smaller object retains no more of that pool than the largest, $q_S\le q_L$.
Then $f_S-f_L\ge R_S-R_L$, and $f_S\ge (R_S-R_L)/(1-R_L)$.
With $R=d^3$ and the unrounded limits, the smaller particle’s stable fraction must be at least 0.126 higher than the largest particle’s and at least 0.379.
A 1.19-fold difference in how volume per cubed diameter changes during heating would erase the ordering.
Without particle heights, the change in shape remains possible.
The compositional inference therefore depends on both the geometry and the single-pool model.

## How much post-edge signal could survive selective loss?

We digitized the blue carbon K-edge traces independently of the fitted peaks.
We divided mean plotted optical density near the C=C resonance ($W$, 284.5–285.6 eV) by the post-edge mean ($B$, 310–319 eV).
We used trapezoidal integration with interpolated endpoints.
We compare that band ratio with the graphite-referenced sp² index reported in Table S2. [Table S2 and spectra in Figs. S10–S11](https://ndownloader.figshare.com/files/71602292#page=6).

![Before-and-after spectra of X2. The heated curve has a larger peak near 285 eV. The curves nearly overlap around 307 eV after rescaling to their post-edge means.](../../../images/sharpe-graphitization/spectra.webp)

*X2 spectra from Fig. S10C and D. We divided each curve by its own post-edge mean in B. Shading marks the W, G, and B bands. G spans 305–309 eV.*

| Sample | Reported sp² index, 25 → 389 °C | Digitized W/B, 25 → 389 °C | W/B fold increase | Upper bound on B retention under removal | Smallest displayed $d^3$ at 389 °C |
|---|---:|---:|---:|---:|---:|
| X1 | 0.09 → 0.44 | 0.209 → 0.932 | 4.47 | 0.224 | 0.120 |
| X2 | 0.08 → 0.45 | 0.179 → 0.965 | 5.38 | 0.186 | 0.442 |
| X4 | 0.24 → 0.56 | 0.443 → 1.134 | 2.56 | 0.391 | 0.084 |
| X5 | 0.28 → 0.58 | 0.434 → 1.106 | 2.55 | 0.392 | 0.111 |

*The published sp² index assigns 1.00 to highly oriented pyrolytic graphite. W/B uses the two optical-density bands defined above. The final column uses the central reading of the lowest TEM marker. The available material provides no particle identifiers that link the spectra to the diameter tracks.*

Here $W_0$ and $W_1$ denote the absolute band signals before and after heating, and $B_0$ and $B_1$ denote their post-edge counterparts.
With additive absorption and nonnegative cross sections, removing unchanged components from the same field can only decrease or preserve its signal.
Thus $W_1\le W_0$.
For a measured fold increase $H=(W_1/B_1)/(W_0/B_0)$, selective loss requires

$$
B_1/B_0\le 1/H .
$$

The bound assumes a common starting inventory, stable polarization response, consistent blank correction, and no added absorbers.
The measured spectra also need to be proportional to the field-integrated signals.
For X2 the limit is 0.186.
Allowing each energy calibration to shift by 0 or ±0.1 eV and each band mean to vary by ±0.005 plotted units gives a range of 0.158–0.216 for the bound.
That range measures sensitivity to reading the plots.
Absolute carbon fractions remain undetermined.

## What could reconcile X2 with selective loss?

Only X2 has a minimum displayed $d^3$ above its bound on $B_1/B_0$.
The comparison depends on which particles contributed, how $d^3$ relates to post-edge absorption, and whether spectral processing removed a baseline.

- **Which particles contributed?** If each survivor retains at least 0.442 of its initial B, the survivors could have carried at most $0.186/0.442=0.421$ of the initial B, even if they carried all of W. If just 10% of objects vanished, the average initial B per vanished object would need to be at least about 12.4 times the survivors’ mean. Even with the wider spectral limit and a 0.025 smaller diameter ratio, vanished particles would have to account for at least 45.8% of initial B. Random whole-particle loss among particles with identical initial W/B leaves the aggregate W/B unchanged on its own.
- **Does projected diameter track absorption?** With all particles present, a fall in B per unit apparent volume to 42% of its original value is enough to erase the discrepancy. A changing height, response or composition could do that.
- **Could subtracting a baseline explain the gap?** Suppose a flat baseline contributing a fraction $p$ of the total post-edge signal was removed before plotting. Adding it back gives a total ratio of $p+(1-p)W/B$. Taking $p_0=0.382$ and $p_1=0.20$ allows B retention up to 0.507 from W alone. Requiring nonnegative loss across the digitized energies from 284.2 to 319 eV still permits 0.499. The initial value comes from a different scan series, and the heated value is a sensitivity choice. This gives a nonnegative loss spectrum whose chemical plausibility remains untested. [Related scan series](scans.md).

### Does the 307 eV feature constrain selective loss?

The fitted red graphitic-like component in X2 rises from near zero to a displayed peak height of about 0.062.
Over the full 305–309 eV band, the mean plotted optical density relative to B changes by a factor of 0.981.
Overlapping contributions can change in opposite directions.
The authors interpolated 96 measured energies to 421 points and fitted 13 peaks.
The extra points carry no independent measurements.
Testing how much of the post-edge signal belongs to the graphitic-like component requires the native channels and a fit sensitivity analysis. [Companion methods for the graphitic-like component](https://doi.org/10.1021/acs.analchem.6c04225).

Table S2 combines different heating protocols for fulvic acid, toluene aerosol, soil particles, and tar balls.
The reported sp² index declines for the soil particles.
Some spectra, including those of fulvic acid and toluene aerosol, come from earlier heated microscopy. [Earlier heated-microscopy study](https://doi.org/10.1021/acs.analchem.8b01410).

## What measurement would distinguish selective loss?

To test selective loss directly, integrate blank-corrected optical density over the same registered fields before and after heating.
An absolute increase would rule out pure removal of unchanged absorbers under the stated measurement assumptions.
Count vanished particles as zero and include residue that spread.
Test for absolute gain with an unheated repeat scan, a heated substrate blank, and matched electron exposures.
Vary polarization or control sample orientation.
Test for graphitic order with independent structural measurements, and measure any change in visible absorption separately. [Thermal-optical and structural measurements during heating](https://doi.org/10.5194/amt-14-3721-2021).

[Main heating study](index.md) · [Scan-to-scan comparison](scans.md)
