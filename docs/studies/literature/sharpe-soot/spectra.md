# The 307 eV peak separates the resolved references but its area depends on the fit

The fitted curves in [Sharpe et al., Figures S1–S37](https://doi.org/10.1021/acs.analchem.6c04225.s001) give two ways to check what the graphitic-like feature contributes. We can read off the component the authors drew. We can also remove it, refit the other components and ask how much of the total curve they recover. Both checks use the same published fits. Only the second asks whether a neighboring peak could carry the signal.

The [Soot Index](bands.md) was calibrated against a ratio of these fitted areas. This page asks how well the published curves constrain that comparison standard. The material labels in Table S1 group the spectra differently from a binary cutoff on the area ratio. We keep S37 separate. Table S1 uses the label “BC” for this entry, while the caption describes a tar ball. We retain the printed code without assigning it to either group. The [Richland tests](imaging.md) below use measured optical depths from a different archive.

## Fifteen of 24 brown carbon spectra pass the aromatic screen

We adapted the graphite comparison in [Fraund et al., section 2.2](https://acp.copernicus.org/articles/20/11593/2020/). For an optical depth $D$ at photon energy $E$ in eV, we used

$$
Q(E)=\frac{D(E)-D(278)}{D(320)-D(278)},\qquad
A=\frac{Q(285.4)}{Q_{\rm graphite}(285.4)}.
$$

A spectrum passes at $A\geq0.35$. The reference was highly ordered pyrolytic graphite in Figure S3. Its fitted $Q$ was 2.338. We treated S3 as a calibration, leaving eight other soot references, including heated and micronized graphite. All eight passed, as did the three mixed samples. We kept S37 separate because Table S1 labels it BC. It scored 0.133. These are counts of representative spectra. A field false-positive rate would require independently labeled pixels.

![Fifteen of 24 brown carbon references and all eight soot references pass the aromatic threshold. Among spectra with two resolved peaks, brown carbon has the smallest graphitic-to-aromatic area ratios.](../../../images/sharpe-soot/references.webp)

*Each symbol represents a fitted spectrum. Horizontal lines show independent energy shifts of up to 0.10 eV in sample and graphite. The graphite calibration and the separate BC entry are excluded. Thirteen unresolved ratios have no point in the lower panel.*

The two largest sources of ambiguity were energy alignment and how we defined the peak. A common offset from −0.30 to +0.30 eV in 0.01 eV steps gave 12–20 brown carbon and 7–8 soot passes. Within ±0.10 eV the common shift left the counts unchanged. If sample and graphite offsets varied independently over that smaller interval, 15 brown carbon spectra always passed and five more could pass. Using each curve's maximum between 284.7 and 286 eV gave 14 brown carbon passes. Moving the digitized heights by one vertical pixel in opposing directions gave 15–16. These ranges describe sensitivity to our reading choices.

We calibrated the horizontal axis of each embedded raster against 22 ticks from 278 to 320 eV, about 0.175 eV per column. At each column we took the median height of the green fit above the axis and interpolated gaps linearly. We used zero before the trace and normalized by its last visible height. Including visible blue points gave the same nominal counts. Much of the blue series is hidden by the fit.

We matched materials by name and cited source. The identifiers printed on S11 and S12 interchange plywood and polyester relative to Table S1. For S32–S37 the table matches are TB-5, TB-8, TB-9, TB-6, TB-7 and TB-4, respectively. The [input tables](data.md) preserve both identifiers.

## The published component areas leave a gap where both peaks are visible

For each filled component we traced the upper edge, integrated by trapezoids and divided the graphitic-like area near 307 eV by the aromatic area near 285.4 eV. We kept the aromatic envelope through 291 eV and the graphitic-like envelope from 295 eV. We set heights below 0.010 plotted units to zero and required a peak of at least 0.020 and five columns above 0.010. A component below this resolution remains unquantified.

Of the 24 brown carbon panels, 11 yielded both areas. Their ratios were 0.082–0.262, below the mixed samples at 0.345–0.370 and the eight soot references at 0.403–0.980. Changing the integration floor to 0.005 or 0.015 left the counts unchanged. Across those choices the highest brown carbon ratio was 0.270 and the lowest soot ratio was 0.394. The authors' fitted envelopes already embody their choices about the background. Our area ratio is a reading of those envelopes. The [journal comparison](bands.md) instead uses the authors’ fitted areas, including small features below our reading threshold.

## The cost of removing the 307 eV peak depends on the material

Page 8 of the supplement says both peaks 12 and 13 are needed to represent the soot spectra above about 295 eV. We refit the total curve at the original image columns, then omitted each peak separately and allowed the others to adjust. The vertical axis below shows the increase in root-mean-square (RMS) error above 295 eV. Compare the rust circles in the two shaded groups.

![Omitting 307 eV adds over one pixel of error in all nine soot-group curves including graphite. Omitting 301 eV more often raises error in the brown carbon group.](../../../images/sharpe-soot/omission.webp)

*Circles omit the 307 eV feature and squares omit 301 eV. Stems end at the result with wider parameter bounds. The error axis is linear to one pixel and logarithmic above it. S3 is the graphite calibration, S10–S12 are mixed and S37 carries the separate BC label.*

We chose a one-pixel increase as a check on the plotted shape. Removing 307 eV crossed that threshold in **eight of eight soot references and one of 24 brown carbon references**. The exception was S16, southern yellow pine burned under flaming conditions. The median increases were 2.24 pixels for soot and 0.30 pixels for brown carbon. Removing 301 eV crossed the threshold in four soot and 20 brown carbon references. Only four soot references required both features by this rule.

The 307 eV counts held with wider peaks and faster continuum decay. Raising the threshold to two pixels reduced the soot count to five with the original bounds and three with wider bounds. The supplement's claim about both features therefore depends on what residual one accepts. One plot pixel is a graphical tolerance and says nothing about instrument noise.

The visible blue measurement marks give weaker support for that contrast. We kept the same fits and evaluated their errors only where pure blue remained visible above 295 eV. Removing 307 eV added at least a pixel of RMS error for five of eight soot spectra and none of 24 brown carbon spectra. The wider bounds gave four and zero. Only 3–10 columns per soot panel and 2–12 per brown carbon panel supplied any blue. Several columns may belong to the same dot, and the fit obscures other dots. This check cannot replace a test on the original measurements.

## Fitting the total again can change the inferred area

We used the twelve Gaussian components and the continuum in [Table S3](https://doi.org/10.1021/acs.analchem.6c04225.s001). Each Gaussian with center $p$, height $h$ and full width at half maximum $w$ contributes $h\exp[-4\ln(2)((E-p)/w)^2]$. The continuum rises as an error function with argument $2\sqrt{\ln 2}(E-p)/w$ and decays exponentially beyond $p+w$. Its height, center, width and decay rate were adjustable.

The supplement allows manual adjustments and gives no explicit width bounds. For a repeatable stress test we bounded centers within 0.3–1.5 eV of the listed positions, depending on the feature. Widths for peaks 12 and 13 ranged from 3 to 14 and 1.5 to 10 eV. The wider test raised both maxima to 30 eV and the decay ceiling from 0.03 to 0.06 per eV. [The fitting code](../../../../studies/sharpe-soot/profiles.py) lists every bound. We initialized heights by nonnegative least squares and used bounded nonlinear least squares with analytic derivatives. The [omission test](../../../../studies/sharpe-soot/ablation.py) starts each model from multiple competing fits. All 222 selected fits in this omission test converged, three models at each of two sets of bounds for 37 panels. Convergence gives no guarantee of a unique decomposition.

A useful counterexample is the brown carbon reference S19. The plotted areas give a ratio of 0.179. Fitting its total on the 111 energies of the separate Richland scan gives 0.574, with RMS error 0.0043 in units of the carbon edge jump. The continuum decay reached its upper bound. This separate area test used 37 panels and the two Richland pixel groups. We repeated seven of these 39 spectra on an interpolated grid. For each of the 46 inputs we tried four fixed ratios and one free ratio. Four of the resulting 230 fits reached the iteration limit, all for S9. They remain flagged in the tables.

## Matching two interior readings still leaves the longer scan unexplained

We used the 73 marked pixels of [Richland object 7](imaging.md) as one aperture. We summed optical depth before forming $Q$, using the archived endpoints 278 and 320.001 eV. The two interior values were 0.867 at 285.4 eV and 1.205 at 306.778 eV. Anchoring the endpoints leaves just two independent shape measurements.

We fitted nonnegative mixtures of four combustion references (S2, S5, S8 and S9) and 21 brown carbon spectra after excluding the three Cheng panels. In one version we also allowed the spectrum of the other 143 pixels in this particle. Its composition is unknown. We required weights to sum to one and minimized the largest absolute discrepancy across selected energies. Under additive optical depth the weights represent fractions of the edge jump. A combustion-reference weight carries no direct mass calibration.

| Interior readings or scan | Zero combustion weight | 20% combustion weight | Blank disturbance, 90th percentile |
|---|---:|---:|---:|
| 285.4 and 306.778 eV | 0 | 0 | 0.048 |
| Also 288.55 eV | 0.008 | 0.037 | 0.062 |
| 98 channels from 284.5 to 320.001 eV | 0.107 | 0.119 | 0.095 |

The fits in the table allow the local spectrum. At two interior energies the zero-weight solution used 39.0% S15, 6.7% S23 and 54.3% S25. Another solution used 20.0% S2, 22.8% S15, 28.5% S25 and 28.7% local material. Interpolation to 307.0 eV still admitted both weights. Without the local spectrum, the largest exactly feasible combustion weight at the native energies fell from 26.9% to 14.3%.

Using all four index energies at the nearest native bands gives the same constraints as the middle row because the 320.001 eV endpoint is fixed by construction. A 20% weight fits within the 90th percentile blank disturbance with a local spectrum. The largest such weight was 30%. Without the local spectrum the 20% residual rose to 0.081 and the upper weight fell to 13%. Adding native bands near 301 and 315 eV to the local fit reduced the upper weight to 10.6%. The 20% residual then reached 0.075, above the 90th percentile of 0.066 but just below the 95th percentile of 0.076. These limits depend on the reference library and the chosen error tolerance.

The agreement has little diagnostic value by itself. With the reference library alone, 13 of the 19 feasible unmarked objects also admitted at least 20% combustion weight. Four other unmarked objects had no exact solution. Even the four combustion references could each be matched by mixtures of brown carbon at those two readings. On the longer scan both fits to object 7 missed by more than the 95th percentile blank disturbance of 0.105. Neither mixture describes the full spectrum adequately by that check.

We translated the complete particle aperture to 1,589 blank positions at least three dilations from particles, added the centered blank signals from the marked subset to the measured sums and repeated the normalization. For each placement we kept the largest absolute change over the selected energies. The translations overlap and omit uncertainties in the library, dose and energy calibration. After examining 95 extra channels, adding 286.75 eV lowered the maximum combustion weight to 17.9% at the corresponding 90th percentile disturbance. A +0.10 eV shift of the library raised it to 20.8%. We chose the added energy after seeing those channels, so it needs an independent test.

## A fourfold change in fitted area barely changes the total spectrum

![The outlines enclose 73 marked pixels. Two fits follow the summed spectrum closely while a narrow peak and a broad peak near 307 eV give a fourfold difference in area ratio.](../../../images/sharpe-soot/spectrum.webp)

*The map shows the jump in X-ray optical depth across the carbon edge. Each pixel is 35 nm wide. Dots are measurements. Lines are our fits with the graphitic-like to aromatic area ratio fixed at 0.20 or 0.80. Panel C expands the shaded region and isolates that component.*

We also fitted the peak model directly to the marked aperture. We tried uniform weights on the native 111 channels and on 421 cubic-spline values at 0.1 eV spacing. The latter follows the interpolation strategy in Supplementary Note 2. The associated Table S2 lists 96 original energies and begins with an inconsistent 287 to 284 eV interval. We used the archived energies. Interpolation changes the weights and adds no observations.

We started from ten fits spanning five area constraints on each grid. Releasing or fixing the last two centers and varying the continuum decay gave 30 starts for the final search on each grid. The best free ratio was 0.080 with native weights and 0.139 with spline weights. Fixing the ratio to 0.20 or 0.80 gave native RMS errors of 0.03045 and 0.03059. In the first fit, peak 13 narrowed to 1.55 eV. In the second, it broadened to 9.31 eV as the continuum decay approached zero. These area ratios and the mixture weights above are different quantities.

The two fixed curves differ by 0.0060 RMS, against a median blank disturbance of 0.0250 RMS. Adding the translated disturbances to the observed spectrum favored the larger area in 22.5% of placements. Yet if either fixed curve were the exact truth, the same perturbations would select that curve in 96–98% of placements. The difficulty is deciding which description of the underlying spectrum to trust. A direct measurement of the continuum or reference particles collected in the same session could help.

[Return to the study](index.md) · [Image alignment and carbon budgets](imaging.md) · [Tables and replay](data.md)
