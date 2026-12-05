---
name: particula-experimental-power
description: Design aerosol experiments and interpret observations with Particula using simulation-based power, calibrated significance tests and instrument uncertainty. Use to find the precision, independent runs or measurement channels needed to distinguish competing processes.
---

# Which processes can the measurements resolve?

Start with a physical contrast and a decision someone would make from the
observations. “Can these counts detect a shift in activation at two dry sizes?”
and “Can that shift distinguish nonideal activity from size-dependent
composition?” require different null models. A measurement is informative for
a particular contrast, instrument, and design.

## Specify what competes

- Name the observable, its units, the independent experimental unit, and the
  smallest change that matters physically. Set a false-positive budget and a
  desired probability of detecting that change before examining outcomes.
- Build matched Particula runs that swap the process or parameter of interest.
  Keep initial state, forcing, numerical settings and output times comparable.
  Check numerical error against the contrast. Record which inputs are known,
  which vary between runs, and which can be fitted under each hypothesis.
- Translate each state into the quantity the instrument reports. For example,
  a DMA selects a mobility distribution, then the CCN counter imposes
  supersaturation and grows and counts droplets. Apply the same averaging,
  retrieval and filtering to simulated and observed records. A derived
  diameter and its source spectrum share information.

## Simulate the measurement and its uncertainties

For each influential error record its units, magnitude and source (calibration,
blank, replicate runs, instrument characterization or an assumed range). Record
whether a quoted value is a standard deviation, expanded uncertainty, resolution
or detection limit. Assign each error at the level where it arises:

| Source | Apply it in a simulated experiment |
| --- | --- |
| Counting noise or readout precision | Draw at the sampled volume or integration time. Use binomial activation counts for a known classified total, or model the numerator and denominator if measured separately. |
| Gain, flow, size or supersaturation calibration | Draw once per applicable calibration period and share across affected scans and channels. Sweep plausible fixed offsets when only a bias bound is known. |
| Chamber preparation or ambient variability | Draw a new realization per independent run, day or air mass. Preserve pairing, time correlation, common backgrounds and between-channel covariance. |
| Transfer width, inlet losses, lag, blanks or censoring | Apply the response before retrieval. Handle below-limit values as censored observations when appropriate. Check whether the required precision and range are attainable at the stated cadence. |

Simulate whole experiments at the proposed design. More particles per scan
reduce counting noise. Independent chamber preparations sample run variability.
A campaign-wide calibration error persists across both. Extra Monte Carlo
experiments improve the precision of the *estimated* power.

## Calibrate the decision you will actually use

1. Choose a statistic and direction, such as a paired midpoint shift or the
   improvement in weighted predictive fit when a pathway is enabled. Give each
   candidate the same opportunity to fit admissible nuisance parameters,
   including dilution, losses, initial composition and calibration. Run that
   fitting step inside every simulated experiment. Inspect whether two models
   can produce the same observations after refitting.
2. Simulate under the reference model and choose a threshold for the specified
   false-positive rate. Freeze the threshold. Evaluate it with fresh reference
   and alternative experiments using separate random streams. For a composite
   reference, check false positives across its plausible parameter range.
   An average over a nuisance distribution describes performance under that
   distribution. Test vulnerable settings separately.
3. If the analysis searches many channels, times or candidate mechanisms and
   declares success on the best one, repeat that entire search in calibration
   and evaluation. If design selection used the simulation results, confirm
   the selected design on a fresh simulation set. Preserve held-out runs,
   conditions or channels intended to test a fitted mechanism.
4. Tabulate actual counts by generating process and decision. For a binary
   rule, report false positives / all reference experiments and true positives /
   all alternative experiments (power). Include Monte Carlo uncertainty, for
   example a Wilson binomial interval for each rate conditional on the frozen
   threshold. Repeat calibration to assess threshold uncertainty when material.
   If the false-positive limit is binding, report any exceedance and evaluate
   a more conservative rule on new experiments.
   For several candidates show the confusion matrix, including unresolved or
   inadequate fits when allowed. Two poor fits give little grounds for attribution.

## Use the result for design or interpretation

**Planning an experiment.** Compare designs at the same false-positive budget
over a grid of meaningful effects, independent runs, precision, calibration,
timing and measurement combinations. Compare a baseline channel set with the
same set plus one new channel after refitting both candidates. Report the
smallest detectable effect or least demanding feasible design reaching the
power target, with its uncertainty. If none reaches it, identify the limiting
error or observationally equivalent processes and the next independent
measurement or perturbation that could separate them.

**Interpreting existing observations.** Apply the frozen retrieval, fitting
and test to the observed data. Report the physical effect and uncertainty
interval, model adequacy and held-out predictions. For an upper-tail
simulation test with exchangeable null scores, use
`(1 + number of null scores >= observed score) / (1 + number of null scores)`.
Explain how nuisance estimation or exploratory selection was handled. A small
p-value describes incompatibility with that reference model. Attribution also
requires the plausible rivals to fail discriminating predictions. Use power
for specified alternatives to describe sensitivity. An inconclusive result
leaves those rivals open. To claim practical equivalence, prespecify physical
margins and test whether the effect lies within them.

**Deliverable.** Give the instrument settings and uncertainty assumptions, a
table or curve of false positives and power versus design, the measured or
target effect in physical units, and the processes still compatible with the
observations. Label simulated experiments and observed data distinctly. Save
the Particula revision, process settings, seeds, decision rule and per-design
counts so the conclusion can be replayed.

Use the selected installation’s public `particula.experimental_design` API.
Use `predict` for the noiseless response and `simulate_experiment` to draw a
realization with run-specific and shared instrument uncertainties. Keep the
campaign and run identifiers with each result. The [Python workflow](https://uncscode.github.io/particula/guide/experimental-design/)
shows the response contract and how to fit named observations.
Pass independently generated calibration, reference and alternative scores to
`calibrate_test(calibration_scores, null_scores, alternative_scores, alpha=0.05)`.
Read the returned threshold, truth-by-decision table, false-positive rate,
power and their intervals. The [theory guide](https://uncscode.github.io/particula/theory/methods/experimental-design/)
derives the paired contrast. The [worked examples](https://uncscode.github.io/particula/studies/examples/experimental-design/)
cover activation, evaporation, collision kernels and reaction pathways.

For a runnable process-swap example, run
`../../scripts/experimental_power.py` using the selected Particula environment.
It compares two collision kernels with unknown common dilution and checks the
simulation against analytical power. The nuisance fit allows a shared loss
per run. At one size this loss can absorb the kernel difference. Two sizes
supply a within-run contrast. In the example, more runs reduce readout noise,
while tighter calibration reduces persistent differential drift. Replace its illustrative error scales
with calibration or replicate evidence for the intended experiment.

For uncertainty propagation see [JCGM 101](https://doi.org/10.59161/JCGM101-2008).
For simulation design and reporting see [Morris et al.](https://doi.org/10.1002/sim.8086).
For interpreting significance see the [ASA statement](https://doi.org/10.1080/00031305.2016.1154108).
