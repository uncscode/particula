# Can drying account for both ions?

In event 2, a clean-air model could lose enough nitrate in ten seconds in a few cases. At our 10% per-ion tolerance, it always retained too much ammonium. Keeping drops liquid for longer in a ventilated chamber allowed some cases to match both ions. This test asks whether release is possible under specified conditions. The actual inlet history remains unknown. [Return to the five-cloud comparison](index.md).

## Reconstructing the measurements

We transcribed event means from [Sellegri et al. (2003), Tables 1–6](https://acp.copernicus.org/articles/3/1509/2003/acp-3-1509-2003.pdf). Table 3 already includes the liquid water content conversion. One nmol of nitrate weighs 0.062005 µg. The [budget example](budget.py) reproduces all five published absolute nitrate losses to within 0.56 percentage points and the liquid share of liquid plus gas to within 0.36 points using rounded inputs.

The two ratios answer different questions. Equation 1 divides liquid by liquid plus gas and excludes interstitial particles. For nitric acid in events 2–4, we used the parenthetical values only to check that equation. The paper flags all three below detection. Table 2 gives typical limits of 0.42 nmol/m³ for gaseous nitric acid and 5.7 for ammonia. For liquid and particulate nitrate the limits are 0.11 and 0.35, and for ammonium they are 0.21 and 0.40. These limits use twice the blank standard deviation at reference sampling conditions. All wet and residual means for both ions exceed them. Gas measurements never enter the direct recovery ratio.

Exceeding the atmospheric detection limit does not establish analytical precision. In section 2.3 the authors report about 10% precision at ten times the chromatograph’s analytical detection limit and about 50% below twice that limit. The two limits use different blanks. Neither assigns an error to an individual event mean.

The authors report about 20% precision for liquid water content. They also describe contact freezing and melting of some wet samples, with near-complete retention expected for nitric acid and ammonia. The residue path includes a low-pressure impactor after evaporation, with sampling at 40–60% relative humidity. A difference between the final samples cannot locate loss within that sequence.

For nitrate recovery *r*, the instrument range is *r* × 0.85/1.30 to *r* × 1.15/0.70. The wet uncertainty draws partly on the collector comparison, so these extremes are sensitivity tests with shared inputs. We divide the lower endpoint by 1.06 and the upper by 0.94 to test both directions of a size mismatch. The expected enrichment of smaller drops would favor the residue inlet. Only the opposite direction brings events 1 and 4 to full recovery, from instrument maxima of 94.8% and 94.6%.

### How much could unequal timing matter?

Table 1 lists 9, 11, 10, 8 and 10 water samples for the five impactor events. Event 4 covers 15:00–20:00 on 23 February and 02:00–06:00 on 24 February. We retained the published mean for those two windows and did not interpolate across the gap. None of the five event means establishes sample-by-sample pairing. Neither instrument nor size bounds include timing.

In events 2 and 5 the wet nitrate standard deviations were 63.7 and 13.4 nmol/m³. Assuming independent samples just for illustration, reduce each wet mean by its standard deviation divided by the square root of its sample count. The combined upper recoveries rise from 54% and 57% to 69% and 82%. Twice that perturbation gives 97% and 141%. The latter exceeds full recovery. This calculation illustrates a change in weighting. It cannot estimate the actual mismatch, and successive samples may be correlated.

We can also ask what wet mean would give full recovery at the favorable instrument and size settings. Multiplying residual nitrate by 1.15/(0.70 × 0.94) gives 46.0 and 8.2 nmol/m³ for events 2 and 5. Both are within one sample standard deviation of their respective wet means of 85.6 and 14.3. That spread describes variation within a cloud. It does not establish that either collector sampled such a low mean.

### What cancels when we divide by ammonium?

For **equal molar losses**, subtract the ammonium deficit from the nitrate deficit. Lower wet nitrate and residual ammonium by a fraction *e* and raise residual nitrate and wet ammonium by the same fraction. The gap then falls by *e* times the sum of all four concentrations. In event 2 the gap closes at 23.0/200.6 (11.5%). In event 5 it closes at 2.7/40.7 (6.6%). Both losses remain positive. This test varies the four channels separately without adding the shared instrument adjustments.

For **equal fractional recovery**, the target is a ratio of one. A common gain multiplies both ions within each collector. It cancels in the nitrate-to-ammonium recovery ratio *q*. With separate channel errors, raising residual nitrate and wet ammonium while lowering wet nitrate and residual ammonium by the same fraction *e* multiplies *q* by [(1 + *e*)/(1 − *e*)]². Errors of 7.8% and 11.3% suffice to reach unity in events 2 and 5. Table 3 omits the sodium measurements needed to repeat the normalization. We subtracted the sodium-relative losses in Table 6 from 100% to obtain recoveries.

## Following the two vapors

The [ventilated model](../../../../studies/sellegri-recovery/simulate.py) uses Particula’s Fuchs–Sutugin correction for a spherical drop. The study code multiplies the surface-to-gas concentration difference (mol/m³) by that correction and by 4π times radius (m) times gas diffusivity (m²/s). We assume diffusivities of 1.2 × 10⁻⁵ and 2.1 × 10⁻⁵ m²/s for nitric acid and ammonia at 298 K. A charge balance sets acidity as each vapor leaves. The initial pH fixes the remaining nonvolatile charge. We initialize nitrogen from cloud water but use the 12.4 nmol/m³ of sulfur measured in residue for the sulfate pool. The wet measurement of 20.4 nmol/m³ may include sulfur(IV) oxidized before analysis. Treating all wet sulfur as a conserved tracer would imply 61% recovery, but the uncertain sulfur chemistry prevents an independent calibration. We treat residual sulfate as a bisulfate/sulfate buffer with second dissociation constant 0.012 mol/L.

We use Table 5 values of 22 mol/L for acid dissociation, 1.7 × 10⁻⁵ mol/L for the ammonia base constant and 58.5 mol/L/atm for ammonia solubility. The water ion product is 10⁻¹⁴ (mol/L)². Each scrambled Sobol point varies six inputs. Initial pH is uniform from 3.6 to 4.6. The following inputs vary uniformly on log scales.

- Each vapor has its own accommodation coefficient between 0.01 and 1.
- Nitric acid solubility spans 1.8–8 × 10⁵ mol/L/atm.
- Diameter squared falls by 400–1,600 µm²/s until the remaining water would hold 0.3–3 mol/L of the **initial** solutes, including balancing charge. This water floor stays fixed even if volatile material leaves.

We assign 5% of water to 6 µm drops enriched by 20% and the remainder to a lognormal water distribution centered at 13 µm with log width 0.31, truncated to 7–30 µm. Initial inventory is therefore 1.01 times the wet reference. Each cubic metre of source air supplies drops to 0.05 m³ of initially clean carrier gas. Ventilation runs throughout shrinkage and the hold. Time zero for the hold is when a 30 µm reference drop reaches its water floor.

A joint match requires both predicted recoveries divided by the respective measured recoveries to fall within 10% of **one** scale between 0.85/1.30 and 1.15/0.70. We chose the 10% allowance to test sensitivity. We selected event 2 for its large deficit, so the match counts describe these scenarios alone.

Ammonium alone can rule out a match. In event 2 its measured recovery was 26.2 / 62.5 = 0.4192. Even the largest scale and the full upward allowance permit only 0.4192 × (1.15 / 0.70) × 1.10 = 75.8% recovery. A simulation above that limit fails however closely it matches nitrate.

Passing that test still leaves the shared correction to check. Suppose a model predicts 1.20 times the measured nitrate recovery and 1.50 times the measured ammonium recovery. Nitrate allows a scale as high as 1.20 / 0.90 ≈ 1.33. Ammonium needs at least 1.50 / 1.10 ≈ 1.36. Each ion could fit on its own, but the intervals do not overlap. The scale combines the gains of the two collectors, which we assume affect both ions alike.

The [clean-air test](../../../../studies/sellegri-recovery/sink.py) holds the gas concentrations at zero and starts each size’s clock at its own water floor. With buffering, 43 of 1,536 cases reached or fell below the measured nitrate ratio after ten seconds. Minimum ammonium recovery was 86.1% with buffering and 84.2% with sulfate charge folded into the fixed background. Neither set matched both ions at the 10% tolerance. Omitting explicit sulfate changes both the balancing charge and the terminal water volume. The comparison cannot isolate buffering alone. Different clocks prevent direct comparison of drying rates between the two models. Both omit crystallization, nonideal solution activities, wall losses and thermal feedback. Each omission limits interpretation of the time required for release.

### How much does the match criterion matter?

The ten-second ventilated cases miss the joint target even at 25% tolerance. At 100 seconds the number of matches depends strongly on the tolerance. Both scripts print the counts stored in `sensitivity.csv`. Each test reuses the same draws and limits on the shared scale.

| Per-ion tolerance | Fast ventilation, 10 s | Fast ventilation, 100 s | Clean sink, 10 s without explicit sulfate | Clean sink, 10 s with sulfate |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 0 | 0 | 0 | 0 |
| 5% | 0 | 6 | 0 | 0 |
| 10% | 0 | 16 | 0 | 0 |
| 15% | 0 | 25 | 0 | 0 |
| 20% | 0 | 35 | 0 | 0 |
| 25% | 0 | 53 | 1 | 0 |

*Each ventilation column uses 320 cases and each clean-sink column uses 1,536. The tolerance applies to recovery ratios after a common correction. It differs from shifting each of four measured concentrations separately.*

## Reproduce the comparison

From a Particula 0.5.0 source checkout (library revision `5c0f1736b93735bb997ed4cf3eba86d7307ab5f4`) and its data and plotting dependencies, run these commands from the repository root. The [offline plotter](../../../../studies/sellegri-recovery/replot.py) uses only the [five compressed tables](../../../../website/public/study-data/sellegri-recovery/figure-data.zip). Rendering the gallery illustration uses the editable SVG template and packaged Particula logo.

```bash
python docs/studies/literature/sellegri-recovery/budget.py
python studies/sellegri-recovery/replot.py
python -m scripts.render_literature_tocs sellegri-recovery
```

To regenerate the model tables in your current directory, run the following separately. The ventilation calculation took about 3 minutes 23 seconds on one CPU core. Allow several more minutes for the clean sink. We used Python 3.12, NumPy 2.3.4, SciPy 1.16.2, Polars 1.39.3 and Matplotlib 3.10.7.

```bash
python studies/sellegri-recovery/simulate.py
python studies/sellegri-recovery/sink.py
```

The ventilation calculation uses 64 points per seed from 520 through 524. Doubling the six quadrature nodes and tightening the BDF relative tolerance from 10⁻⁶ to 10⁻⁷ on the first 32 pairs changed normalized outputs by less than 0.00045 and preserved all joint decisions. Liquid plus carrier plus exhaust conserved each inventory to within 5 × 10⁻¹³ of its wet reference in the main runs. For the clean sink, seeds 410, 411, 413 and 414 contribute 256 points each, and 416–419 contribute 128 each. Refining seed 416 from 12 to 24 nodes and from 10⁻⁶ to 10⁻⁸ relative tolerance changed recovery by less than 0.00048.

### Table keys and provenance

- `events.csv` contains selected numerical facts from Tables 1, 3, 4a and 6 of [Sellegri et al., Atmospheric Chemistry and Physics 3, 1509–1522](https://acp.copernicus.org/articles/3/1509/2003/). The article is available under [CC BY-NC-SA 2.5](https://creativecommons.org/licenses/by-nc-sa/2.5/). We keyed the rounded values by event and added a gas censor flag. Preserve the source attribution and license for the extract.
- `lwc` is g/m³, `T` is K and `pH` describes cloud water. In nmol/m³ air, L/R/I/G give wet, residual, interstitial particle and gas nitrate equivalents. A/B/J/H give the corresponding reduced nitrogen. S/U give wet and residual sulfur as sulfate. Rx, loss and NaLoss are published liquid share, absolute loss and sodium-relative loss in percent. Event 1 lacks the sodium result.
- `budget.csv` contains recovery fractions, nitrate bounds and molar differences in event order. `flow.csv` gives median recoveries and joint counts by replacements per second and hold duration. `sink.csv` gives nitrate threshold counts, minimum ammonium recovery and joint counts with explicit sulfate off (0) and on (1).

Archive SHA-256 is `b130a15cca237768dea44ab608d2fdfc44c10592ed09425e526679854d9c45a3`. The source PDF SHA-256 is `045723f0366c944a76cd7fd8d907e10c434ccb3f12fa7c5f44b0a2bd4443529a`.
