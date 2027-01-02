# Which formula merits a second measurement?

A formula with a large volatility contrast can guide a follow-up even when its absolute value is uncertain. For the two filters in [the main study](index.md), our first choice for chemical identification is C₇H₆O₄. For a vapor pulse we would start with an identified compound such as levoglucosan.

## A similar marker can hide different mixtures

We matched Douglas fir W1c and fiberboard F11 by elemental formula in [Dataset S1](https://doi.org/10.1073/pnas.2614944123). The apparent saturation concentrations for C₆H₁₀O₅ differ by 0.04 decade. The 44 other common carbon, hydrogen and oxygen formulas have a median absolute difference of 0.912 decade. Twenty differ by more than a decade. All 44 meet the conditional ramp check in both samples. Across the 78 sample pairs with at least ten other formulas in common, the rank correlation between marker separation and median absolute separation is −0.25. These pairs reuse the same 13 samples and are dependent.

The effective saturation concentration ($C^*$, in µg/m³) determines equilibrium partitioning. We denote the model’s $C^*$ in a fully accessible host by $K$. Lower $K$ puts more tracer in particles at the same dry organic mass concentration. For a first comparison we assumed that each heated sample’s apparent $C^*$ equals $K$.

We simulated each of the 44 other tracers independently in the [three-hour dilution](transport.md) starting at 5 µg/m³. We used unit accommodation, each formula’s molecular speed and the same $10^{-5}$ m²/s gas diffusivity.

| Scenario with equal total mass of each tracer | W1c | F11 |
|---|---:|---:|
| Initial particle fraction of total | 5.31% | 7.03% |
| Final particle fraction of total | 2.54% | 5.06% |
| Final particles per initial particle dose | 47.8% | 72.1% |

Giving every dilute tracer the same **initial particle** amount instead yields 29.4% and 31.2% retained. Maintaining equilibrium with that choice requires about 32,200 and 9,530 times the initial particle amount in vapor. Neither weighting reconstructs emissions or total smoke survival.

The apparent importance of each formula also depends on the scale. At the printed values C₁₆H₁₄O₄ ends 15.7% particulate in W1c and 98.7% in F11. Multiply both $K$ values by 0.001 and the gap falls below half a percentage point. At that multiplier C₇H₆O₄ ends 98.9% particulate in W1c and 10.1% in F11.

## Two host loadings cover a wider range of volatility scales

For each of the 45 formulas, take $K=sC^*_{298}$ in each host. We vary $s$ from 0.001 to 1 to span approximately the discrepancy between the two pure levoglucosan references. Using the same conversion for two deposits or different molecules is a sensitivity assumption.

At equilibrium define the gap as the absolute difference between the two particle fractions. Let $A$ and $B$ be the printed concentrations, $d=|\ln(B/A)|/2$ and $z=\ln(s\sqrt{AB}/M)$. The gap is

$$
\left|\frac M{M+sA}-\frac M{M+sB}\right|
=\frac{\sinh d}{\cosh d+\cosh z}.
$$

The gap peaks at $z=0$. At a specified gap the useful scales therefore form an interval in log space. We sought the highest gap for which the chosen intervals cover the full range. We checked the result by enumerating up to three formulas at all pairwise crossings and endpoints.

![Four chemical formulas have different best multipliers. For C7H6O4, loadings of 2.5 and 50 cover a wider range than one at 14.1.](../../../images/xie-matrix/choice.webp)

*Equilibrium scenarios at 298 K. The vertical axis is the absolute difference in percentage points. Left, the final organic mass in the dilute plume. Right, the dotted line marks the worst case for the better of the two outer loadings at each multiplier.*

At the final mass of 1.38 µg/m³, C₇H₆O₄ and C₁₆H₁₄O₄ together give at least 40.5 points on one formula **if both use the same multiplier**. Allow separate multipliers and this minimum shrinks to 7.9 points.

For a single identified tracer, several loadings can cover the same range of unknown scales. We constrained $M$ to 1–50 µg/m³ and centered each measurement on an equal segment of the log range, clipping to the allowed loadings. Among the 45 formulas C₇H₆O₄ gives the largest minimum gap. A single loading at 14.07 gives 46.6 points. Repeating at 2.5 and 50 gives 75.3 points on at least one loading. A third cannot improve the limiting endpoint at 50. Opposing errors of up to 0.2 or 0.5 decade on each entry reduce the two-loading result to 65.6 or 48.3 points. The calculation assumes equilibrium and unchanged host composition across loadings. It says nothing about detection limits.

Read the two-loading result by holding the multiplier fixed and comparing the loadings **at that multiplier**. In [`loading_curves.csv`](replay.md), multiply `gap` by 100 to get percentage points for C₇H₆O₄.

| Multiplier (`log_factor`) | Gap at 2.5 µg/m³ | Gap at 50 µg/m³ |
| --- | ---: | ---: |
| 0.001 (−3) | 82.5 | 19.7 |
| 1 (0) | 13.4 | 75.3 |

At the lower multiplier, the heavier loading drives both hosts toward particle retention and hides much of the contrast. At the upper multiplier the lighter loading leaves both mostly in the gas. The 75.3-point guarantee applies to the better of the two measurements at each scale. The endpoint rows illustrate why the preferred loading changes. The interval calculation above covers the scales between them.

## Different isomers could explain the 767-fold contrast

Rows 589 and 1218 give 16.07 and 12,324 µg/m³, a 767-fold contrast. The [pressure reconstruction](measurement.md) puts the corresponding peaks at 512.8 and 509.8 K. The fitted enthalpies, 96.7 and 57.9 kJ/mol, differ much more. Splitting the log contrast at the mean reciprocal peak temperature assigns 2.838 decades to the slope difference and 0.047 to peak separation. This decomposition is algebraic. We have no measured peak temperatures for this pair.

Different molecules could produce the entire scale of the contrast. [Monte et al. (2010)](https://doi.org/10.1021/je900777q) measured crystalline dihydroxybenzoic acid isomers. We fit log pressure against inverse temperature to the [NIST ThermoML records](https://trc.nist.gov/ThermoML/10.1021/je900777q.xml). The 2,3 and 3,4 isomers span 345–363 and 387–403 K in the measurements. Straight-line extrapolation to 298 K gives about 24.0 and 0.0244 µg/m³, a factor of 983. At 374 K, much closer to the measured ranges, the ratio is about 146. Crystals and subcooled liquids have different reference states. Even an approximate fusion correction for the 2,3 and 2,5 isomers, ignoring heat capacity changes, leaves a factor of about 417 at 298 K. None of these assignments is established for the two filters.

Resolve the extract against authentic isomer standards, including other structures if needed. Check recovery with a spike in each host. If different molecules dominate, stop treating this formula pair as a comparison of one molecule in two matrices.

## Delayed release predicts a split at slower heating

A single activated release step can imitate the two fitted quantities. Let $I=k_r N$, $\dot N=-k_rN$ and $k_r=A_r\exp(-E_r/RT)$. At the peak on a ramp of speed $\beta$, $k_r=\beta E_r/(RT_{\rm peak}^2)$. This [single-step peak condition](https://pmc.ncbi.nlm.nih.gov/articles/PMC7357084/) can describe release from a reservoir without specifying an equilibrium vapor pressure. [Thermal decomposition in desorption signals](https://doi.org/10.5194/acp-18-14757-2018) is one possible source.

We set the peak condition at 70 K/min and matched the fitted slope of $\ln I$ versus $1/T$ over a synthetic window 100 to 50 K below each peak. With no further adjustment the W1c and F11 peaks move to 496 and 485 K at 30 K/min. At 100 K/min both lie near 520 K. Changing the fit window to 130–70 or 70–30 K below peak leaves a roughly 10–12 K split on the slow ramp. A temperature-dependent relative sensitivity change of a factor of 2.33 over 450–490 K could itself mimic the slope difference.

If the same molecule dominates both extracts, repeat both deposits at two loadings and 30, 70 and 100 K/min. Track the same resolved peak and save the full trace. A reproducible split far outside these predictions would reject this specific release model. Agreement cannot establish its mechanism. In [Xie et al. (2024), Figure S2a](https://doi.org/10.1021/acs.analchem.4c01003.s001) the top of a different formula's broad signal, C₉H₁₀O₃, even shifts toward lower temperature at the fastest ramp. Peak selection and overlapping contributions deserve scrutiny.

## Matching pulse directions in each host tightens the ratio limits

Here $E$ and $U$ are the fractions of a particle and a gas dose found in the opposite phase at the sampling time. For a fixed, reversible two-phase system with capacity-weighted particle starts and pure gas starts, $U\le M/(M+K)\le1-E$. The equilibrium gas return probability is a lower bound on its finite-time return probability because the transient part is a sum of nonnegative weights times decaying exponentials. Detailed balance gives the other half of the inequality. Irreversible losses only decrease both cross-phase signals. Solving for $K$ gives

$$
\frac{ME}{1-E}\le K\le\frac{M(1-U)}U .
$$

We compared four pulses at 298 K with unit accommodation, 200 nm particles, a 30-minute vapor lifetime and 20-minute readout. We varied the common multiplier over 301 log-spaced values. We shifted every transfer fraction by 0.06 in the less favorable direction. This allows 0.03 for measurement error and another 0.03 for the decision interval.

* **Two loadings.** Pair uptake in W1c with release from F11 at 2.5 and 50 µg/m³. Intersect each host's limits across loadings. If the 767-fold contrast holds, the smallest lower bound on $K_F/K_W$ is only 1.15.
* **Both directions in each host.** At a single 14 µg/m³ loading, matched exchange and loss within each pair permit the stronger relation $K_F/K_W=E_FU_W/(E_WU_F)$. The smallest lower bound rises to 4.59. With a common true $K=13$, the same four measurements instead bound the ratio above by 1.95.

A common multiplicative difference in gas and particle calibration cancels in the second ratio if the doses are independently known. Shortening the vapor lifetime to ten minutes lowers the matched four-pulse lower bound at one loading to 0.53. Equality remains possible. The [accessibility counterexample](access.md) breaks both methods if initial tracer allocation is unknown. Until those checks pass, we favor the [one-sided gas-start test](experiment.md).

[Return to the study](index.md) · [Download the tables](replay.md)
