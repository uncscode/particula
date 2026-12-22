# The apparent soot fraction depends on the organic material along each ray

Each X-ray pixel integrates a column of material. The same beam can cross a soot inclusion, its organic coating and a support film. We tested the [published Soot Index](bands.md), a simpler aromatic screen and a separate oxygen measurement on [Cheng et al.'s public archive](https://doi.org/10.5281/zenodo.13798865). Only four of 192 previously marked columns passed both screens under full-peak normalization. Oxygen in the same columns could belong to a coating.

## The published average does not identify the underlying particles

[Sharpe et al., Table S1](https://doi.org/10.1021/acs.analchem.6c04225.s001) points to three tar-ball spectra from [Cheng et al.](https://doi.org/10.1038/s41467-024-54506-5). S33 corresponds by title to Cheng Figure 2c, an average of 67 selected particles. Cheng reports collection at Richland, Washington, on 5–6 September 2017. The source's Figure S5 also includes a 2018 series. We kept the years separate.

The six archived full carbon scans supplied 71 STACKLab region spectra. We divided each by its final value and compared their mean with the digitized blue Figure 2c curve at 105 energies from 280.5 to 318.2 eV. The root-mean-square difference was 0.028. Even if a different four regions dropped out at each energy to leave 67, the discrepancy could not fall below 0.017 RMS. This lower bound applies to that normalization and digitization. The identities, weighting and preprocessing of the published 67 remain uncertain. We treated individual images as separate case studies with possible source overlap.

## Most previously marked columns fall below the new index cutoff

We used scans 093, 111 and 113, the three processed fields in our selection with both archived masks and 111 carbon energies. Four objects in two of the fields contained pixels marked as soot in the archive. The original investigators did not use the later Soot Index. We treated those marks as positions to inspect, without assigning them ground-truth status.

We subtracted the pre-edge optical depth, interpolated to the four index energies and divided each spectrum by its full maximum. Among the 192 marked rays, 142 had positive signals at the four energies and cleared the graphite screen. Six of the 192 exceeded SI 0.1 before the graphite screen and four passed both tests. Substituting the nearest native energies (285.4, 288.55, 306.778 and 320.001 eV) gave seven before and four after the graphite screen. None of those seven passed SI again with adjacent energy pairs and a different pre-edge reading. These are alternative readings of one scan, with real spectral differences between channels. They cannot measure repeatability.

For the 73 marked rays of object 7 in field 093 the average spectrum gave an aromatic score of 0.371 and SI −0.084. Nearest channels gave SI −0.078. This met our prediction of an aggregate score below 0.1. The mean spectrum and the spatial count answer different questions. Four of its 73 rays exceeded the interpolated SI cutoff, two after the graphite screen. The [worked example](absorption.py) calculates the aggregate score from the archived sums.

The [patch test](maps.md) also needs care on this object. The ratio of 288.5 to 307 eV signal on the remaining rays minus that on marked rays was −0.039. The corresponding excess of graphitic curvature on marked rays was +0.054. In 1,589 blank translations the central 90% ranges were −0.078 to approximately zero and +0.027 to +0.085. A half-pixel shift of the 307 eV image could reverse either sign. Across all four objects, the two contrasts did not consistently favor the marked rays. We therefore retain the [alternative carbon budgets](#two-carbon-budgets-preserve-the-measurements-by-construction) as conditional calculations.

## A threshold that picked out particle rims lost that pattern in the second session

We developed the test on three fields from 5 September. Before opening the three from 6 September we fixed the mask, cutoff, predictions and scoring rules. The two collection dates coincide exactly with different scan sessions, August 2018 and March 2019 in the file names. Any difference could come from the aerosol, storage or instrument response.

We registered 30 selected frames in each 111-energy scan to 293.5 eV by translation, resampling counts once. We calculated optical depth as the natural logarithm of median blank counts divided by sample counts. The mask used an average optical depth above 0.22 between 292 and 295.5 eV, away from the tested energies. Connected regions needed at least 15 pixels with diagonal connections allowed. Removing one outer layer defined the interior. A pixel qualified when the carbon jump was positive and the [aromatic ratio](spectra.md) reached 0.82005. We froze this threshold using the initial graphite estimate of 2.343, before the final green-line digitization.

| Result | 5 September samples | 6 September samples |
|---|---:|---:|
| Pixels above threshold | 1,397 / 6,613 | 1,124 / 2,164 |
| Regions above threshold after summing first | 1 / 56 | 16 / 33 |
| Median ratio across our regions | 0.60 | 0.81 |
| Median ratio across STACKLab regions | 0.60 | 0.79 |
| Rim hit rate divided by interior hit rate | 2.34–3.31 | 1.04–1.21 |

We expected a rim ratio of at least two in two of the three later scans. None reached it. After seeing that failure, we moved each threshold to mark about 21.1% of pixels, the first day's overall rate. Compare the two symbols for each later scan.

![At the fixed cutoff the rim to interior ratio falls close to one for all three March scans. Matching the earlier hit rate restores ratios above two.](../../../images/sharpe-soot/sessions.webp)

*The dashed line marks equal rates. The dotted line marks the prediction of a twofold excess. The diamond thresholds were chosen after the comparison.*

With matched rates the rim ratios returned to 2.35–3.01. Thin edges can generate extreme ratios because the denominator is small. Median blank noise across the selected energies ranged from 0.031 to 0.032 optical depth in the first session and 0.049 to 0.066 in the second. We found no shared standard to separate an energy or gain shift from a change in sample composition. Matching rates shows that the location of the cutoff matters. It cannot identify the cause.

Two other predictions failed. First, adjacent readings at 278.5, the mean of 285.25 and 285.55, and 318.112 eV marked 596 of the 1,124 later positive pixels again. We had expected fewer than half. Those neighboring energies provide a sensitivity check. They do not repeat exposures at identical energies. A simulation that applied one spectrum per field plus resampled blank noise gave lower repeat rates in all three fields, so this simple noise model also falls short.

Second, we predicted that applying the threshold before or after summing each region would change which component accounted for most 870 nm absorption in at least two later fields. For this test only, all particles were dry 200 nm spheres, externally mixed, with the [reference optical constants](optics.md). Write $p$ for the marked fraction of the summed carbon jump. With soot producing $\gamma$ times the jump per volume of the host, the assumed soot volume fraction is $p/[p+\gamma(1-p)]$. At $\gamma=1$ the modeled majority changes at $p=0.0714$. The pilot crossed it in all three fields. In the later fields both estimates lay above 0.35, so none crossed it. This is a decision about the assumed allocation. It does not test Sharpe's Soot Index.

## Two thickness products agree more on soot than on the host

For the column comparisons we returned to the archived particle masks. These differ from the connected regions above. Seven processed files contain 51 masks, 27 in three full scans and 24 in four shorter scans. We call a ray *marked* when the archived `Particles/partsootT` is positive. A matching binary map also marks organic material on all 391 of these rays.

- **Product A** uses the per-particle thickness arrays in `Particles`. Organic thickness is zero on the marked rays. Treating the lengths as centimeters and using densities of 1.3 and 2.0 g/cm³ for organic material and soot reproduces the archived masses in grams. We retained small negative organic thicknesses in totals and checked clipping separately.
- **Product B** uses `Snew/ThickMap` on those same masks. Organic material and soot can share a ray. Treating lengths as micrometers with densities 1.9, 2.66 and 1.8 g/cm³ for organics, salt and soot reproduces the mass maps in femtograms and the stored organic volume fraction. We used the image extent divided by pixel count for the pixel area. Missing soot outside the marked area contributes zero.

These are interpretations checked by internal consistency. We could not establish which intermediate products the authors intended for optical calculations. In field 093, B assigns soot to 123 of A's 125 marked rays. On the same eight objects B has 0.805 times as much soot volume as A, about four times the organic volume and 3.38 times the total volume. The resulting soot fractions are 5.60% for B and 23.55% for A. In the three shorter scans with marks, B has no positive soot thickness. The [optical comparison](optics.md) tests assignments at the same particle sizes to keep the volume change separate.

## An independent oxygen edge rules out a simple oxygen-free column

We chose the comparison before reading the oxygen counts. We matched four scan pairs by grid and stage coordinates, reflected the raw vertical axis to agree with the stored carbon image and fitted separate translations from each oxygen frame to the carbon post-edge image. Every pair had a minimum registration correlation above 0.81, a shift span below 1.2 pixels and complete coverage of the selected columns.

For each set of columns we summed two optical-depth differences. The oxygen jump $O$ uses the mean at 548 and 550 eV minus the mean at 524, 526 and 528 eV. The carbon jump $C$ uses the last minus the first carbon frame. The contrast $D=(O/C)_{\rm marked}/(O/C)_{\rm rest}$ compares marked rays with all other rays in the same particles. This ratio of instrument responses is distinct from an atomic ratio.

| Carbon / oxygen scans | Marked / other rays | Contrast | Range after shifting all oxygen frames one pixel along either axis |
|---|---:|---:|---:|
| 093 / 094 | 125 / 275 | 0.755 | 0.668–0.897 |
| 097 / 095 | 18 / 138 | 1.046 | 0.634–1.288 |
| 103 / 104 | 27 / 362 | 1.020 | 0.887–1.170 |
| 107 / 106 | 154 / 231 | 1.119 | 1.034–1.162 |

Both post-edge readings gave positive contrasts on the marked rays. All four pairs stayed above the chosen 0.50 criterion for substantial oxygen. A ratio at or below 0.25 throughout would have indicated strong depletion. The small 097 aperture was especially sensitive to misalignment. In 093, adding oxygen noise from 243 translations of the entire pattern over blank regions gave a 5th–95th percentile range of 0.670–0.870.

A clean soot core under an organic coating also predicts oxygen. Even a constant oxygen column per ray gives a contrast of 0.590 in field 093 from the difference in carbon thickness alone. To test spatial leakage, we fitted a Gaussian blur and a scale to the five unmarked objects and their surroundings in 093. The predicted contrasts were 0.443 for A's organic map, 0.760 for B's and 0.908 for carbon thickness alone. Despite matching the ratio, B overpredicted the two oxygen sums by 56% and 55%. The fitted widths of 1.75–1.85 pixels absorb registration and chemical variation as well as instrumental blur. A match in this ratio cannot establish the composition of the core.

A stronger assumption illustrates the sensitivity. Give all host material one oxygen response $q$ per carbon jump. Let $W$ be either soot profile scaled to sum to the marked carbon jump and $s=-0.0327$ the independent-atom response of carbon at the oxygen edge. Blur $qC+(s-q)xW$ and solve for $q$ and the assigned share $x$ from the two oxygen sums. In 093, using the width fitted on the unmarked carbon images gives $x=0.380$ and 0.385 for A and B. Without blur both give 0.213. Half-pixel shifts of only the post-edge frames give 0.149–0.596. The highest B estimate overfills a ray. The other three fields require negative shares at the nominal alignment. We rejected a universal host response.

## Two carbon budgets preserve the measurements by construction

We selected object 7 in field 093 because it had the largest reconstructed A volume among marked objects with both a full carbon scan and paired oxygen data. Its 73 marked and 143 remaining rays give summed $(C,O)$ of $(34.987,6.681)$ and $(48.211,11.876)$. The response contrast is 0.775. Translated blank oxygen signals give a 5th–95th percentile range of 0.641–0.933. A uniform, all-organic response would give one, outside this range. The translations capture blank fluctuations alone.

The marked rays are thicker on average. We compared rays within bins of 0.05 in carbon jump, giving each group the smaller of the two counts as its total weight in each bin. This reduced the difference in mean carbon jump from 0.479 versus 0.337 to 0.478 versus 0.473. The oxygen contrast changed from 0.775 to 0.797. Using widths of 0.025, 0.05 and 0.10 with either zero or half a bin of offset gave 0.787–0.818. Thickness alone explains little of this deficit. Shifting only the oxygen post-edge frames by half a pixel moved the matched contrast to 0.673–0.949. These checks cannot exclude dose effects, image blur or differences in chemistry.

We inverted the two jumps separately for each group using [Henke atomic scattering factors](https://henke.lbl.gov/optical_constants/intro.html). Linear interpolation of $f_2$ gives cross section $2r_e\lambda f_2$ per atom. With a 35 nm pixel pitch and area $a$, the approximate relation is

$$
a\begin{pmatrix}C\\O\end{pmatrix}=
10^{-24}\,\mathrm{m^2}
\begin{pmatrix}
75.310 & -4.722\\
-2.464 & 52.101
\end{pmatrix}
\begin{pmatrix}N_{\rm C}\\N_{\rm O}\end{pmatrix}.
$$

This calculation neglects near-edge chemical structure, hydrogen attenuation and elements other than carbon and oxygen. It uses the registered sums without further blur. The 31.19 million nm³ A volume corresponds to a 390.5 nm sphere. With total atomic H/C set to one the implied mass is 27.62 fg carbon, 13.33 fg oxygen and 2.32 fg hydrogen. The implied bulk density is 1.39 g/cm³, or 0.40 g/cm³ using the larger B volume. Neither volume was independently measured in air.

Assigning no pure carbon requires the organic atomic O/C to be 0.318 on marked rays and 0.395 elsewhere. For uniform host O/C the pure carbon share of the marked carbon jump would be 0.1985. With 1,566 translations over blanks its 5th–95th percentile range was 0.059–0.319. Within the matched thickness bins the estimate fell to 0.179 with a range of 0.036–0.316. We rounded the whole-object estimate to 0.20. We subtracted $0.20\,C_{\rm marked}a/\Delta\sigma_{\rm C,C}$ atoms from the organic carbon inventory and put them into soot at 1.8 g/cm³. That moves 2.27 fg to soot and gives a volume fraction of 4.04%. Changing the carbon cross sections by ±20% moves that fraction to 3.37–5.05%. Changing only soot density to 2.0 g/cm³ gives 3.64%.

The two budgets preserve the elemental totals and reproduce the two measured jumps by algebra. They differ in the host composition required. Neither establishes that a specific optical index belongs to that material.

## The data constrain how concentrated the proposed inclusion could be

Adding the 285.4 and 306.778 eV signals to carbon thickness in a regression for oxygen made prediction 4.5% worse when we held out each quadrant in turn. With the fitted blur it improved prediction by 6.5%, short of our 10% target. A half-pixel post-edge shift reversed the improvement. The preferred location of a compact oxygen-poor patch also moved from row 19, column 6 to row 3, column 7.

We then placed the same assigned jump around each of the 73 possible marked centers, filling nearest marked rays first and sharing ties. At each location we tested the [two-energy fit](spectra.md) inside the patch at its required combustion weight and outside it at zero. We used the 90th percentile disturbance of each translated aperture. Filling rays up to 100% of their carbon jump gave no acceptable location. A 75% cap allowed seven and a 50% cap allowed 30. The oxygen-selected 75% case spreads across 23 rays with mean share 0.674 by carbon jump. The full scans still fail the reference fit. These placements test projected dilution. The physical shape of a buried core remains untested.

[Return to the study](index.md) · [Optical consequences](optics.md) · [Tables and replay](data.md)
