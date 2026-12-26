# Can large samples replace the bootstrap in scoring?

At the [planned sizes](four_hour.md#time-without-the-four-hour-limit) the
bootstrap would take most of the run. This check asks whether
[large-sample intervals](large_sample.py) give the same answers. Archived
development paths only. No held-out draws and no scientific decision.

## Method and criteria fixed before comparison

Keep the 896 terms, metrics, limits, whole-path pairing, shared reference
and two-sided tail of 0.025/896. Replace the resampled percentiles with
the signed point ± z × standard error, z = 4.0299. First-order error
propagation covers the reference uncertainty in both the difference and
the allowance. Keep the holds for small, constant and sparse columns.

Treat the archived paths as the known population. They are 2,063 reference
paths and 807 paths in each of six candidate cells, with four variants.
Drawing n paths from them is the bootstrap of a sample with exactly those
proportions. This makes the target sizes affordable without the scorer.

1. **Same quantities.** At the archived sizes, match every signed point of
   the packed CUDA scorer within 1e-10. Report endpoint differences from
   2,000,001 draws. These small sizes are diagnostic only.
2. **Same endpoints at target size.** Use 393,904 reference paths and the
   [estimated cell sizes](four_hour.md#why-the-paths-increased). Require
   every endpoint to lie inside the simulated quantile's rank bracket,
   widened by 2% of that term's limit. Brackets have simultaneous 99%
   confidence over 1,792 ends. Exclude only terms held for zero or sparse
   spread, and list them.
3. **Coverage.** In fresh simulated comparisons, require simultaneous
   coverage of at least 95% at the lower 99% confidence limit. Repeat at a
   tenth and a hundredth of the target sizes to find where it fails.

Any miss rejects the replacement. Do not tune z, the limits or the
criteria afterwards. Passing would support review of this method for
these populations. The finer candidate levels need the same check once
their paths exist.

## Results

The archive comparison met its three criteria on 25 December 2026.
Independent review found that the interval results cover only **585 of
896 terms**. Adoption remains on hold.

**Same quantities.** Every point matched the CUDA scorer within 1.8e-13,
and the small-sample and sparse flags agreed. This run did not compare
all constant and collapsed flags. At 2,063 and 807 paths, the median
endpoint gap was 1.3% of the half-width and the largest was 43%. The
method is therefore not a substitute at small sizes.

**Endpoint tolerance.** One million simulated comparisons at the target sizes
gave no misses, using ranks 8 and 56 as the bracket. The largest gap to
the simulated percentile was 3.4% of a limit, including simulation noise.
A separate estimate from the third moments puts the systematic shift
below 0.1% of a limit. For 110 of the 585 terms the predicted half-width
is smaller than the 2% tolerance itself. Passing this check alone cannot
establish equivalent widths or identical decisions near a limit.

**Coverage across the 585 unheld terms.** Each row uses 60,000 fresh comparisons. The requirement is
a lower bound of 95%.

| Share of target sizes | Simultaneous coverage | Lower 99% bound |
| ---: | ---: | ---: |
| 1 | 98.90% | 98.80% |
| 1/10 | 98.88% | 98.78% |
| 1/100 | 97.54% | 97.38% |

At 1/100 the loss is concentrated in rare collision outcomes. The worst
single end, reference C_15 under halved collision hazard, missed 182
times as often as its nominal tail. Only 164 of 2,063 archived paths
change that metric, and its skewness is 19. Use this method near the
target sizes only.

The 311 held terms never vary in the archives. They include 140 from five
joint bins that no path reached and 171 other zero paired shifts.
A larger sample may expose outcomes absent from the archives. Ten observed
changes alone cannot establish adequate tail coverage for those terms.

## Independent review and limits on adoption

The CPU recheck verified the frozen reference logs and candidate ledger,
paired path IDs and group separation. Screening constant raw and paired
columns and collapsed analytic intervals left the same 311 holds. The
revised CUDA flag comparison and the additional endpoint gap relative to
half-width have not been rerun.

Before scoring new paths, predeclare and test a support or skewness rule
against rare changes, including outcomes absent from this pilot. Define
how to hold decisions near a limit. Validate actual success flags, IDs,
metric ranges and sample sizes at the intended scale. The existing CUDA
validator caps groups at 350,000 paths. Repeat coverage on the finished
candidate at the finer levels and reassess the timing budget. No held-out
data were used here.

**Cost.** Accumulating 393,904 reference paths took 3.2 s on one CPU core,
and 580,425 candidate paths took 2.2 s. All seven groups should take under
half a minute. The current bootstrap would need an estimated 18–44 hours.

**Limits of this check.** The archived paths stand in for the population.
Rarer or larger outcomes than those 2,063 and 807 paths contain could
widen the skewness. Recompute the third-moment shift on the real samples
before relying on their intervals.

## Reproduce

Run each part from the repository root with `studies/sd-g5` on
`PYTHONPATH`. The private S2 run requires its original sibling `run.sha256`.

```sh
python studies/sd-g5/large_sample_check.py scorer S2_RUN CANDIDATE_RUN
python studies/sd-g5/large_sample_check.py ends S2_RUN CANDIDATE_RUN
python studies/sd-g5/large_sample_check.py coverage S2_RUN CANDIDATE_RUN 0 60000
```
