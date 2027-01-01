# When grouping collisions changes the large-drop tail

**Grouping eight encounters eliminated the large-drop tail in this
settling experiment.** By 1 s, 63.6% of individual-drop simulations had
produced a drop of radius at least 20 µm. None of the 256 grouped runs
did. Under a constant kernel, the same cap kept mean number within one
drop of the reference while increasing its variance from 3.33 to 27.68
drops². A check on mean number alone would miss both the spread and the
timing of large-drop formation.

## What can grow in one jump?

Start with 16 spheres of radius 10 µm and eight of radius 15.874 µm.
Call their volumes 1 and 4. In the settling case only unequal sizes can
meet. With a cap of eight, the first native statistical jump consumes
eight pairs and produces eight drops of size 5. The only remaining
encounters combine sizes 1 and 5. A second jump leaves eight identical
drops of size 6. They fall together. No sequence can reach size 8.

The standalone NumPy helper instead gives a collector several donors in
one pairing when multiplicities and the sampled intensity allow it.
A size-4 collector can reach size 6 in one step. At unit weights this
option reduces to one encounter per accepted pair. A large step still
limits how quickly a product can collide again.

## Refine both record count and step length

The blue rows show standalone runs with `multiple_collection=True`.
Initial small and large record counts were (2, 4), (4, 8) and (16, 8).
Each mode's physical count was divided equally among its records. Read
down each group to shorten the step from 0.5 to 0.125 to 0.03125 s.
The orange rows independently change `statistical_max_batch_size` in
NumPy `full_pairs`, with two 0.5 s calls throughout.

![Settling errors for all settings. Shorter steps reduce tail bias at 24 records. Grouping increases number variance and delays onset.](../../../../images/coagulation/collection-settling.png)

With six records even 32 steps gave only 30.1% onset by 1 s. With 24
records, shortening the step raised onset from 12.5% to 66.4% and mean
tail mass fraction from 0.025 to 0.218 (reference 0.224). At 32 steps
the number variance difference was −1.71 drops², with a 95% interval
of −3.19 to −0.23. That interval excludes zero but crosses the −2
tolerance. The result remains unresolved.

![Constant-kernel differences. At 24 slots and 32 steps the intervals fit the margins. Larger caps inflate variance even at small number bias.](../../../../images/coagulation/collection-constant.png)

Only **24 records at 32 steps and native cap 1** met every constant-kernel
margin. No setting cleared every settling margin. For cap 1 the sole
unresolved settling comparison was onset by 0.5 s, with a difference of
+0.073 (interval +0.013 to +0.133). Every larger cap failed at least one
check under each law.

For these whole-count cohorts, cap 1 samples the individual-pair process
directly. We therefore expect no grouping bias, although the saved runs
leave the early onset comparison unresolved. Use cap 1 as the native
baseline and start standalone refinement at 24 records and 32 steps.
Increase replication for borderline intervals and test a finer step before using
a new kernel or population. These results establish no universal cutoff.

## Spectrum, onset and work

Spectra give mean **numbers per box** at 1 s in volume classes 1, 2–3,
4–7 and ≥8. Onset entries are cumulative probabilities at 0.5 and 1 s.
The remainder after 1 s is right-censored. Tail presence persists under
pure coalescence, so observations identify the interval of first passage.

| Law and method | Spectrum | Onset | Mean mergers | Mean jumps | ms/run |
| --- | --- | --- | ---: | ---: | ---: |
| Constant, individual | 4.26 / 1.82 / 4.77 / 1.63 | .703 / .936 | 11.52 | 11.52 | 0.36 |
| Constant, 24 records × 32 steps | 4.43 / 1.88 / 4.72 / 1.62 | .688 / .938 | 11.35 | — | 23.38 |
| Constant, cap 8 | 3.73 / 2.21 / 5.07 / 1.53 | .219 / .410 | 11.45 | 1.87 | 4.54 |
| Constant, cap 1 | 4.33 / 1.75 / 4.71 / 1.63 | .734 / .934 | 11.59 | 11.59 | 5.32 |
| Settling, individual | 7.27 / 0 / 6.13 / 0.81 | .247 / .636 | 9.79 | 9.79 | 0.25 |
| Settling, 24 records × 32 steps | 7.17 / 0 / 6.20 / 0.85 | .234 / .664 | 9.78 | — | 23.29 |
| Settling, cap 8 | 8.13 / 0 / 8 / 0 | 0 / 0 | 7.88 | 0.98 | 4.19 |
| Settling, cap 4 | 7.89 / 0 / 7.25 / 0.45 | .023 / .113 | 8.41 | 2.10 | 4.16 |
| Settling, cap 2 | 7.29 / 0 / 6.61 / 0.68 | .113 / .340 | 9.42 | 4.71 | 4.26 |
| Settling, cap 1 | 7.02 / 0 / 6.04 / 0.82 | .320 / .680 | 10.12 | 10.12 | 4.72 |

Number loss counts physical mergers. Native jumps consume two random
tickets each, plus at most one unused waiting draw per call. Standalone
work is measured in steps because the helper returns no pairing counter.
Cap 8 cut mean settling jumps from 10.12 to 0.98, while mean wall time
fell only from 4.72 to 4.19 ms. Timings include setup and diagnostics on
a shared Ryzen AI 9 HX 370 CPU, with one worker, sequential arms and no
warmup. Use jump counts to interpret work. Timing differences can include
contention and startup costs.

## Independent reference and decision rule

The closed box holds 48 small-drop volumes at 1,000 kg/m³ in
4.7947625312 × 10⁻¹⁰ m³ of air. Each unordered physical pair has constant
rate 0.08 s⁻¹ or geometric cross section times absolute settling-speed
difference divided by box volume. The prescribed speed is 0.012 m/s times
squared radius in units of 10 µm. The initial unlike rate thus matches
the constant rate. This synthetic test assumes unit capture and no fallout.

The independent direct simulation enumerates distinct individual pairs,
draws an exponential wait at their summed rate and selects one pair in
proportion to rate. It adds integer volumes and recomputes rates using
the cubed sum of dimensionless radii times their absolute difference,
normalized to the initial pair. Memorylessness allows a fresh wait at
each observation. The standalone kernel grid includes every integer
volume through 48. Native runs use a custom material kernel, two exact
initial rows and room for 24 products. These comparisons isolate the
samplers from atmospheric drag or efficiency parameterizations.

The [frozen protocol](https://github.com/uncscode/particula/blob/main/studies/collection-ensemble/protocol.md)
sets margins of one drop for mean number, 0.75 per spectral class,
2 drops² for number variance, 0.08 for tail mass fraction and 0.12 for
each onset probability. Each setting has 256 independent histories
against 2,048 per reference law. The estimated bias is the difference
from the reference. Each approximate 95% interval adds and subtracts
1.96 times the quadrature sum of independent standard errors. Variance
uses the sample fourth central moment. An interval wholly within its
margin passes, one entirely outside fails and overlap leaves the result
unresolved. Comparisons share a reference and intervals are pointwise.
Normal errors can understate uncertainty near zero, especially with no
observed successes. The cap-8 settling exclusion also follows exactly
from the possible pairs. All 10,752 runs passed inventory checks.

## Replay

From the repository root with the development environment active, run
the following commands. The second command alone rebuilds both figures
and the [full table](https://github.com/uncscode/particula/blob/main/studies/collection-ensemble/summary.csv)
from the [compressed seed rows](https://github.com/uncscode/particula/tree/main/studies/collection-ensemble).
The first command replaces those rows, including machine-dependent times.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -m scripts.coagulation_validation.collection
python -m scripts.coagulation_validation.collection_report
python -m pytest -q -Werror scripts/tests/collection_ensemble_test.py
```

The saved run used checkout Particula 0.6.0, Python 3.12.12, NumPy 2.3.4,
SciPy 1.16.2 and Matplotlib 3.10.7. Seeds start at 28540000 and advance
by 10000 per arm in protocol order. In the table, `sd-2-8` means two
small-mode records plus four large-mode records at eight steps per
second. `cdf1` and `cdf2` denote the two observation times. The short CI
check compares the reference to the constant-rate death chain with
rate 0.08 × N(N−1)/2, exercises each cap and verifies repeated collection.
