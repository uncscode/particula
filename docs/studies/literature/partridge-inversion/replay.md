# Reproduce the droplet inversions and coverage tests

The [droplet study](index.md) asks when a narrower interval becomes less reliable. Start with the 192 known changes in droplet count. The data download supports the coverage check and both plots without a GPU, network connection or new simulations.

## Check the intervals and redraw the figures

Download the [seven CSV tables](../../../../website/public/study-data/partridge-inversion/figure-data.zip). In `intervals.csv`, match rows by model, channel and case. Compare `delta` with the inclusive limits `lo` and `hi`, all in droplets cm⁻³. The column `hit` records whether the most probable class was correct. In smooth bulk case 0, for example, the model correctly predicted a gain but the true gain of 80.7 cm⁻³ exceeded the upper limit of 62.7 cm⁻³. The [worked example](intervals.py) groups cases by the magnitude of the true change.

To reproduce the [coverage drop](index.md#narrower-intervals-missed-65-more-clouds), first restrict `model` to `smooth`. Split the rows by `channel` into `bulk` and `size`, then match on `case`. Check that all 192 pairs have the same `delta` on both sides. Case numbers alone are ambiguous across models. For instance, case 0 in the separate `variable` experiment has a change of −9.9 cm⁻³.

Compare the two coverage decisions for each pair. Of the 144 changes inside the bulk intervals, 77 stayed inside and 67 fell outside. Of the 48 initially missed, 46 stayed outside and two moved inside. That leaves 79 covered changes (77 + 2), a net loss of 65.

The archive SHA-256 is `d1febdd899869707bb9fa554f7cab46ca167e299e30df80fd2009871a1d3d238`.

Run these commands at the checkout root with Particula’s data dependencies and Matplotlib. The [plot script](../../../../studies/partridge-inversion/replot.py) reads the ZIP directly. The final command embeds the gallery logo in the editable illustration.

```bash
python studies/partridge-inversion/check.py
python studies/partridge-inversion/replot.py
python -m scripts.render_literature_tocs partridge-inversion
```

## Why the polluted fit changed

[Partridge et al. (2012), Tables 1–4 and Figure 7](https://acp.copernicus.org/articles/12/2823/2012/acp-12-2823-2012.pdf) supply the lognormal modes, parameter bounds, fitted values and reference correlations. Their most probable polluted number was 1,352.1 cm⁻³ for a true 1,200. Their posterior mean was 1,353.9. Our adjusted median posterior mean was 1,171 cm⁻³. We recovered the direction of compensation without recovering the number bias.

We transcribed the tabulated values and read the centers of the blue markers in Figure 7 on PDF page 13, rendered with a 1,500-pixel long edge. The bottom pixel was 345 for the upper panels and 618 for the lower ones. Subtracting the marker row from the bottom and dividing by 197 gives `figure` in `reference.csv`. All 16 readings agree with the tabulated estimates scaled to the prior range within 0.020 of that range (tolerance 0.03). Those readings check the transcription. The correlations come directly from Table 4. The authors licensed the paper under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Its PDF SHA-256 is `29de3bf457646513b9dcff217bc08f7e361a303e7ae9726ff8ad685fad3ce040`.

Our independent inversion uses Particula at 0.3 m/s. We vary accumulation-mode number, geometric mean dry radius, geometric standard deviation and soluble fraction, taking κ as 0.60 times the fraction. We spread droplets above 2 µm over 20 logarithmic diameter channels from 2 to 36 µm with a log-width of 0.08. We keep channels above 2% of the maximum count. Only three marine channels remain for four parameters, compared with eight polluted channels.

For each air mass we weighted 2,048 Sobol draws and three adaptive batches of 320 draws, accounting for the proposal densities and their truncation. The first target has no added noise. Seven more have independent 10% Gaussian errors. The likelihood assigns a standard deviation of 10% of each reading throughout. This differs from rerunning the authors’ DREAM sampler.

The polluted fit initially had a median effective sample size of only 17. Near the fit, a quadratic approximation to the three smallest channels left residual scatter of 280%, 29% and 5.6% of the target counts. Discrete particle classes crossing a cutoff can make those channels unstable. Adding the scatter in quadrature raised the median effective sample size to 262. Residuals may also include curvature missed by the approximation. The alternative fit drops channels above 5% scatter. Compare `rho`, `ess` and the two split-sample correlations in `rough.csv`.

## What the readings constrain

The extension starts at 288.15 K, 95 kPa and 99.99% relative humidity. A hypothetical ammonium nitrate reservoir would occupy 32% of final dry volume at 1,720 kg m⁻³. The retained fraction ranges from 0.08 to 0.40. Multiply salt mass by 62/80 to express nitrate mass. The remaining dry volume contains a background material with κ of 0.18, compared with 0.67 for salt. The model mixes κ by volume. The allocations describe possible final compositions. They do not track chemical exchange during ascent.

A smooth gradient changes the local salt fraction with dry diameter. The wider model multiplies this fraction below 145 nm by a tapered profile centered to conserve nitrate in that band. Each case has a matched volume-proportional control. The parcel calculation accounts for expansion and competition for water. The equilibrium CCN calculation uses a separate fine grid. In `pair.csv`, compare the three rows at each grid resolution `b`. The stress cases use contrast `a` of ±0.9, beyond the ±0.8 range in the coverage test. The columns `cc10`, `cc18`, `nd` and `n3` count CCN at the two settings and droplets above 2 and 3 µm, respectively, in cm⁻³. The nitrate column is in µg m⁻³, and water error is in kg per kg of dry air.

We added independent Gaussian errors of 0.032 in retention, 35 cm⁻³ in the 0.10% count, 0.02 in nitrate share and 50 cm⁻³ in the 0.18% count. These are assumed precisions. The `size`, `near` and `both` channels add the share, the second counter or both to the bulk readings.

The smooth model weights 351 histories. The wide model weights 1,764 combinations of seven uptake fractions, seven retentions, three size biases, four profiles and three contrasts. The zero-contrast control keeps the repeated profiles and the same grid, but restricts contrast to zero. The smooth calculation uses Particula, while the other two libraries use an independent height-coordinate solver. All three see the same 192 Particula cases. The variable-speed test uses a separate 2,048-history library and 192 new cases. Case numbers restart in that test.

We resampled the 192 paired cases 10,000 times with seed 921. The 95% interval for the change in coverage after adding the share was −41.1 to −27.1 percentage points for the smooth fit and −32.8 to −19.8 points with shifts disabled. With shifts allowed it spanned −1.0 to +4.2 points. For the CCN counter minus the share, the Brier difference was −0.140 (−0.207 to −0.074) at fixed speed and +0.034 (−0.029 to +0.095) with hidden speed. [Check the paired comparisons](../../../../studies/partridge-inversion/check.py)

## Did the wider intervals earn their width?

Coverage can improve simply because a model gives a wider range of answers. For each case with the nitrate share, we held the midpoint of the interval fixed and exchanged its half-width between the `zero` and `wide` models. Either set of midpoints covered 187 of 192 changes with the wide model’s half-widths. With the restricted half-widths, the original midpoints covered 61 and the flexible midpoints covered 64. This diagnostic tests geometry alone. The exchanged limits are artificial.

We then scored the original limits using the [90% interval score of Gneiting and Raftery (2007), equation 43](https://www.eecs.harvard.edu/cs286r/courses/fall10/papers/Gneiting07.pdf#page=12). Add the interval width to 20 times the distance from the true change to the nearest endpoint if the truth falls outside. A covered case pays only the width. Lower scores are better. Adding the nitrate share made intervals worse under both restricted fits and better when the fit allowed shifts.

| Fit at 1 m/s | Bulk | With share | Paired difference (95% interval) |
| --- | ---: | ---: | ---: |
| Smooth | 259 | 500 | +240 (+172 to +315) |
| Shifts off | 322 | 534 | +212 (+147 to +284) |
| Shifts on | 224 | 207 | −17 (−24 to −9) |

All scores are in cm⁻³. We calculated differences before rounding. These follow-up checks use the same cases and bootstrap as the coverage analysis. They describe uncertainty across the simulated cases, conditional on these particular libraries and assumed errors.

## Leaving out one salt pattern

The flexible fit still covered most changes when we removed the true pattern. Its score depended on which pattern we removed. The 113 nm cases had a smaller median absolute change (26 cm⁻³ versus 43–44 cm⁻³ for the others). In that group, the restricted fit already covered 31 of 42 changes with a mean width of 39 cm⁻³.

| True pattern | Covered when omitted | Mean width | Score when omitted | Score when retained | Score with shifts off |
| --- | ---: | ---: | ---: | ---: | ---: |
| Broad, 109–141 nm | 52/54 | 198 | 203 | 217 | 632 |
| Centered at 124 nm | 45/50 | 194 | 225 | 204 | 654 |
| Centered at 113 nm | 40/42 | 198 | 235 | 201 | 176 |
| Centered at 127 nm | 45/46 | 200 | 204 | 190 | 616 |
| All cases | 182/192 | 198 | 216 | 204 | 534 |

Widths and scores are in cm⁻³. The labels describe the profile before tapering and centering. The three bell-shaped profiles have standard deviations of 8, 5 and 4 nm, respectively. The sign of the contrast determines whether each band gains or loses salt.

We kept the same 192 cases, 1 m/s ascent and noisy bulk and nitrate-share readings. Each fit omitted 441 of 1,764 histories, including 147 zero-contrast entries, preserving the prior weights of the three contrasts. For each case, one fit excluded its true pattern. The other three each removed a different pattern. We averaged their **scores** within that case to keep the comparison at 1,323 histories per fit.

Join `profiles.csv` by `case` to the `zero` model and `size` channel in `intervals.csv` for the true change and restricted limits. Use the row with `omitted = profile` for the withheld prediction. Resampling cases as above gave a mean score penalty of 12 cm⁻³ (95% interval 3 to 26) for omitting the true pattern relative to retaining it. Against shifts off, the mean difference was −318 cm⁻³ (−399 to −241) overall and +59 cm⁻³ (−60 to +143) near 113 nm. The latter interval uses only those 42 cases. These exploratory intervals condition on four related profiles and do not describe variation across new profile families.

## How the methods shared a budget

For each of four sets of readings we split a 4,096-history library into up to eight disjoint blocks at each budget. Each history costs two parcel solves including its control. Each method had the same 90 CPU-second limit per block and reading set for fitting and prediction. Actual times varied. We scored 192 previous cases plus 256 new cases with fresh noise. The Brier score sums squared probability errors over the three outcomes before averaging cases.

The Gaussian process uses physical coordinates to predict readings and droplet changes at 4,096 fresh draws. The network instead estimates the conditional distribution of droplet change given noisy readings. We averaged two fits with 16 hidden units and three Gaussian components each, then evaluated the cumulative distribution analytically. A hybrid trained on emulator draws. Only the budget test rounds interval limits upward on a 0.5 cm⁻³ grid.

Our original decision rule compared the network with whichever conventional method had the lower mean Brier score on the **same evaluation cases**. The Gaussian process supplied 26 comparisons and direct weighting supplied two at 2,048 histories. Holding this selection fixed during resampling favors the conventional benchmark and leaves out selection uncertainty. The original results remain in `scarce_decision.csv`.

A qualifying result required a 95% interval below zero for the network minus comparator score, at least 85% coverage and no increase in missed outcome classes. We counted a class as missed if full-library weighting gave it at least 10% probability and the candidate gave it less than 5%. The full library includes the training blocks, so this checks agreement with a reference distribution. The original rule required qualifying results at adjacent budgets. No comparison met even the single-budget criteria against the selected benchmark.

The [revised figure](index.md#with-few-simulations-the-comparison-method-matters) uses a follow-up comparison against each method separately. In `fixed.csv`, group by `conventional`, `channel` and `n`. We resampled blocks and cases together 2,000 times with seed 404. These are pointwise intervals. Only two blocks remain at 2,048 histories. The network qualified in 11 of 28 comparisons with direct weighting and none with the Gaussian process. At 32 histories its Brier score beat direct weighting in all four sets, but coverage fell below 85% for the share and combined readings.

## Regenerate the simulations

Use a clean output directory. The original calculation used Particula 0.5.0 at `a80339006c07bb2b35897d1e21f7f3d9c561ac1c`, Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2, Polars 1.39.3, Matplotlib 3.10.7 and Warp 1.11.1. The [parcel script](../../../../studies/partridge-inversion/parcel.py) uses the internal CPU reference solver with size-dependent κ. Allow minutes for the matched cases and many hours for the serial libraries. The [spectral inversion](../../../../studies/partridge-inversion/inversion.py) separately requires CUDA for 6,018 spectra, originally on an RTX 5060.

From the repository root, generate the matched cases first. The next three commands generate and score the coverage and budget tests. The final command regenerates the two air-mass comparisons.

```bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
study="$PWD/studies/partridge-inversion"
mkdir parcel-replay && cd parcel-replay
python "$study/parcel.py" pair
python "$study/parcel.py" bank train test cont more wind windtest
python "$study/coverage_testbed.py"
python "$study/budget.py"
python "$study/inversion.py" --simulate
```

The [coverage calculation](../../../../studies/partridge-inversion/coverage_testbed.py) writes `intervals.csv` and `profiles.csv`. The [equal-budget calculation](../../../../studies/partridge-inversion/budget.py) writes `scarce_decision.csv` and `fixed.csv`. The inversion produces `rough.csv`. Compare the six matched rows with the corresponding columns of `pair.csv` before interpreting differences across machines.
