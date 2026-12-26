# G5d7 decision under a four-hour limit

**The four-hour design fails the budget check.** Reference and candidate work alone
need about **8.5 h** at the updated sizes, before any scoring or output.
The smaller original reference size still needs 6.3 h. This replaces only
the one-hour limit in the [earlier decision](admission.md) with 14,400 s,
including waiting, setup, cleanup and termination grace. Tolerances, the
family of 896 intervals and the chamber are unchanged. The decision uses
archived data only. A later [batch-size
diagnostic](#larger-batches-and-finer-steps) suggests that the simulation
could be much cheaper. Scoring is then the largest cost.

This is a planning rejection of the current design on one RTX 5060. It
is no runtime floor and says nothing about physical accuracy.

## Updated estimate

| Seconds | Updated reference | Original reference |
| --- | ---: | ---: |
| Reference paths | 393,904 | 220,575 |
| Four reference schedules | 12,527 | 7,017 |
| Six candidate cells, four variants each | 17,960 | 15,439 |
| Historical overhead with grace | 180 | 180 |
| Balance before scoring and output | **−16,267** | **−8,236** |

Reference batches and overhead use the [S2 bounds](timing_s2_results.md).
Candidate dispatches use the [24 validated limits](candidate_io_results.md),
each twice the slowest fit plus 10 ms. Those limits were checked on single
dispatches. Sustained candidate cost, weighted boxes and rollback remain
unmeasured.

Removing the timing margins does not change the decision. At the fit
medians the updated case takes about 16,400 s. The original case takes
about 11,700 s, leaving 2,700 s. Scoring that reference with just 128
paths per cell has a conditional estimate of 7,120 s, or about 4,750 s
without its margin. Real cells would hold thousands of times more rows.

## Why the paths increased

**Reference.** The 220,575 came from 32 pilot paths. The 2,063 distinct
S2 baseline paths ended with one, two, three and four survivors 1,068,
887, 106 and 2 times. Their mean is 1.5356 and sample SD 0.5979. The same
formula then gives 393,904 paths, with a bootstrap 95% range of
375,500–412,800. S2 deliberately left sizing unchanged. This is a new
planning estimate and no held-out evidence.

**Candidate refinements.** Every paired refinement must fit within a
quarter of its limit. On 807 paired development paths per cell, halving
the collision step changed the survivor count on 38–45% of paths. The
paired spread therefore exceeds the spread of the count itself. Halving
the whole cycle gave identical count changes on every path.

| Order, cycles | Paths per variant | Seconds for four variants |
| --- | ---: | ---: |
| CG 128 | 580,425 | 2,333 |
| CG 256 | 447,730 | 3,119 |
| GC 128 | 553,388 | 2,172 |
| GC 256 | 460,629 | 3,246 |
| GCG 128 | 489,363 | 2,536 |
| GCG 256 | 496,241 | 4,555 |

The reference and all six cells also exceed the scorer's cap of 350,000
paths per group.

## A second problem that more paths cannot fix

Splitting each growth call in two systematically lowers gross uptake and
release, by far more than the sampling error. Shifts and simultaneous half-widths
are in units of the quarter limit, using the S2 mean of uptake plus
release. An entire interval must lie within ±1.

| Order | 128 cycles | 256 cycles |
| --- | ---: | ---: |
| CG | −5.52 ± 0.12 | −1.006 ± 0.015 |
| GC | −5.73 ± 0.01 | −1.017 ± 0.010 |
| GCG | −1.011 ± 0.014 | −0.438 ± 0.006 |

CG and GC miss clearly at 128 cycles. Only GCG at 256 passes. Both
levels must pass, so these orders need finer steps. The half-widths omit
uncertainty in the scale (standard error 0.57%). This timing prototype
may differ from a production candidate.

## Larger batches and finer steps

A short development run on December 25, 2026 raised the prototype's input
limits to 8,192 paths and 1,024 cycles in memory. It left the physics and
audits unchanged. The runner is not part of the study suite. Other jobs
shared the CPU, so these times are diagnostic and bound nothing.

| CG 256 baseline, paths per batch | Total ms per path, two repeats |
| ---: | ---: |
| 128 | 0.544 / 0.578 |
| 1,024 | 0.191 / 0.160 |
| 8,192 | 0.180 / 0.235 |

Totals include ticket generation, CUDA work, download and audits. Host
tickets and audits now take over half of each large batch.

On 1,024 fresh pairs per row, halving the growth step gave these uptake
shifts in quarter limits. Release was not summarized separately.

| Order | 512 cycles | 1,024 cycles |
| --- | ---: | ---: |
| CG | −0.436 ± 0.005 | −0.208 ± 0.002 |
| GC | −0.439 ± 0.005 | −0.206 ± 0.003 |
| GCG | −0.206 ± 0.002 | Not run |

CG and GC at 512 and 1,024 cycles, with GCG at 256 and 512, would meet
this limit. Collision refinements at the new levels remain unmeasured.

## Time without the four-hour limit

These are rough planning ranges for 450,000–580,000 paths per cell at the
finer levels.

| Work | Hours |
| --- | ---: |
| Reference, medians to S2 bounds | 2.2–3.5 |
| Candidate at 8,192 paths per batch, no margin | 2.1–3.7 |
| Current bootstrap scoring | 18–44 |

Scoring scales the [measured dense rate](../../docs/studies/validation/coagulation/native-sampling/index.md)
by total paths. The lower end applies the S4 sparse to dense ratio.
Candidate refinements change more columns than that sparse fixture, so
expect a value inside the range. The scorer also needs a higher group cap
and device memory limit.

At these sizes [large-sample intervals](large_sample.md) could reduce
scoring to under a minute. Independent review found that the coverage
check applies to only 585 of 896 terms. Adoption remains on hold. A direct calculation of the reference
mean or coupled refinement tickets could reduce the path counts too.
Neither has been tested.

Standalone CPU tests cover condensation and coagulation separately.
A comparison still needs the coupled candidate. The prototype cannot
qualify it. The [five structurally empty
bins](admission.md#proposal-for-review-only) also need resolving. Keep the
scientific limits independent of the clock.

## Reproduce

From the checkout root, with no device or private files:

```sh
python -Werror studies/sd-g5/four_hour.py
python -m pytest -q -Werror --no-cov studies/sd-g5/four_hour_test.py
```

Pass the closed S2 and candidate run directories, in that order, to
recompute every count, shift and limit from the archived endpoints. This
also checks each candidate archive against its recorded SHA-256. The S2
ledger digest begins `0148f649ce25` and the candidate ledger
`75055ff29912`. The batch-size diagnostic used IDs 180,000,000–180,023,815
under prefix `0x47354C44`. That allocation is closed.
