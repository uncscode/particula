# Faster CUDA scoring still leaves the one-hour comparison on hold

At 52,176 reference paths, the median time for 1,536 draws fell from
196.54 to **120.89 ms**. The [optimized scorer](scoring_modes.md) also
finished the separate 8,193-draw check in **0.502 s** against a 0.779 s
prediction. Even so, giving scoring every remaining second would allow
6.285 ms per tile. The fastest of the 54 full tiles after heap fill in
that check took 7.264 ms.

**Both marginal cases remain unpriced. Reject both simultaneous cases.**
No scenario supports starting the comparison. The [frozen rule](timing_s2.md)
rejects a case when validated mandatory wet work alone exceeds 3,600 s.
The short scoring projections are conditional and cannot establish a
lower bound or a sustained rate. The six candidate cells, their actual
sizes and refinements, and remaining output still lack cost bounds.

## One-hour budget

Projected seconds use the 256-path bounds below, counting each partial
batch as full. R includes base, tighter growth, tighter hazard and the
extra grid observation once each. The balance is 3,600 − 179.728 − R.
The last column shows a separate conditional estimate for 35,840,001
draws at exactly the indicated reference size and six 128-path fixtures.
Round only after computing the totals.

| Scenario | Paths | Batches | Base | R | Balance | Conditional scoring |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CUDA marginal | 52,176 | 204 | 332 | 1,661 | 1,760 | 3,152 |
| Original marginal | 75,560 | 296 | 481 | 2,409 | 1,011 | 4,515 |
| CUDA simultaneous | 220,575 | 862 | 1,402 | 7,017 | −3,596 | 20,380 |
| Original simultaneous | 319,433 | 1,248 | 2,029 | 10,159 | −6,738 | 33,812 |

Scoring alone would need at least 20,367 or 35,456 draws/s in the
marginal balances, before candidate and output costs. At 75,560 paths
the allowance is 3.610 ms per tile. The fastest full tile after fill
across its fits and checks took 10.710 ms. Even the sums of wet medians
without the margin imply 4,503 and 6,520 s for the simultaneous cases.

Recomputing all 32 sample SDs and quarter allowances from the
[CUDA screen](precision_results.md) again made number limiting at
SD 0.4825587044 and quarter allowance 0.004140625 for families 1 and
896. Keep the [original sizes](report.md) and five unresolved zero-spread
bins (mixed through 12 nm and A-only and B-only in 15–16 nm and above
16 nm). These timing observations do not update variance or sizing.

## Synthetic scoring

Triples here and below give median / slowest / sample SD in seconds
over three repeats. The ratio divides the separate
[idle-window reference scorer](timing_idle_results.md) fit median by
the new one. These are different runs and streams. The
[paired development pilot](scoring_modes.md) contributes no timings
to the estimates. All 12 excluded 1,681-draw calls met their predictions.

| Paths | 1,536 draws | Ratio | 1,681 limit | 1,681 observed |
| ---: | ---: | ---: | ---: | ---: |
| 52,176 | 0.12089 / 0.12093 / 0.00007 | 1.63× | 0.20448 | 0.13058 / 0.13350 / 0.00194 |
| 75,560 | 0.17077 / 0.17089 / 0.00027 | 1.66× | 0.28874 | 0.18484 / 0.18852 / 0.00225 |
| 220,575 | 0.69744 / 0.69748 / 0.00141 | 1.35× | 1.19307 | 0.75185 / 0.75735 / 0.00324 |
| 319,433 | 1.12443 / 1.12551 / 0.00140 | 1.24× | 1.93072 | 1.24078 / 1.24120 / 0.01459 |

The [runner](timing_cuda.py) checked 458 synchronized receipts across
26 calls including warmup. Each had one raw point check, one check of
seven preparation launches, a retain check per tile and final selection.
There were 47,054 replicates, 6,908,045,680 selections and 15,920 path
chunks. All 380 tiles used at most 128 rows and 4,096 paths per chunk.
The 257-draw warmup and final 8,193-draw check each ended with one row.
The 1,681 checks each ended with 17 rows.

Times below are milliseconds. Setup and the interval within it from
raw point check to preparation check are fit medians. That interval
includes point readback, validation and preparation. Fixed, fill and
later are **separate maxima** across fits. Fixed includes setup, final
selection, downloads, diagnostics, logging results, checks and cleanup.
Fill covers the first ten tiles. Later is the slowest full tile after
fill. Each fit has only two such tiles. The estimator charges 1.5 times
the sum of fixed, fill and one later cost per remaining tile, including
a partial tail. Setup and its subdivisions carry no additional charge.

| Paths | Workspace MB | Setup | Readback and preparation | Fixed | Fill | Later |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 52,176 | 82.44 | 23.450 | 0.366 | 32.517 | 73.782 | 7.506 |
| 75,560 | 107.20 | 32.818 | 0.468 | 42.003 | 107.494 | 10.749 |
| 220,575 | 260.77 | 93.616 | 1.189 | 116.415 | 484.876 | 48.522 |
| 319,433 | 365.46 | 132.562 | 1.598 | 161.473 | 803.661 | 80.503 |

The excluded 65-tile check took 0.50222 s against 0.77867 s predicted.
Fixed work took 33.564 ms and fill took 73.743 ms. The 54 subsequent
full tiles took 7.290 / 7.402 / 0.033 ms and the final row took 0.570 ms.
This short dyadic workload cannot establish heap costs on other data
or over 280,001 tiles. No candidate, held-out or full bootstrap run
took place.

## Wet work and checks

The [four schedules](timing_b2.md) achieved 49.00 sets/s at the sum
of their 256-path medians (5.224 s), compared with 48.56 previously.
One set covers all four schedules for one ID. Bounds use 1.5 times
each slowest 256 fit, giving 31.45 sets/s. Inclusive times cover tickets
once, guards, transfers, synchronization, archive I/O, replay,
observation and comparisons.

| Schedule | 32 | 128 | 256 | Bound |
| --- | ---: | ---: | ---: | ---: |
| Base | 0.650 / 0.686 / 0.025 | 0.830 / 0.860 / 0.024 | 1.061 / 1.084 / 0.030 | 1.6261 |
| Growth | 1.291 / 1.363 / 0.046 | 1.555 / 1.595 / 0.065 | 1.745 / 1.770 / 0.022 | 2.6556 |
| Hazard | 0.682 / 0.700 / 0.018 | 0.889 / 0.891 / 0.036 | 1.055 / 1.168 / 0.066 | 1.7515 |
| Grid | 0.909 / 0.916 / 0.008 | 1.090 / 1.248 / 0.095 | 1.364 / 1.404 / 0.026 | 2.1067 |

All excluded full calls and tails fit one bound each. All pairs fit
twice the bound. The slowest fresh base call exceeded the slowest fit
by 37.6%, so the margin mattered.

| Schedule | Fresh 256 | Tail of 13 | 269 limit | 269 observed |
| --- | ---: | ---: | ---: | ---: |
| Base | 1.167 / 1.492 / 0.239 | 0.590 / 0.615 / 0.051 | 3.2523 | 1.783 / 2.082 / 0.270 |
| Growth | 2.072 / 2.130 / 0.212 | 1.195 / 1.238 / 0.103 | 5.3111 | 3.267 / 3.369 / 0.315 |
| Hazard | 1.181 / 1.281 / 0.081 | 0.607 / 0.624 / 0.049 | 3.5031 | 1.788 / 1.905 / 0.126 |
| Grid | 1.404 / 1.538 / 0.086 | 0.658 / 0.867 / 0.125 | 4.2134 | 2.062 / 2.405 / 0.211 |

All 68 primary calls used optimized dispatch. Each schedule completed
2,063 wet IDs including warmup, with 5,084 jumps and 1,068 / 887 / 106 / 2
endpoints with one / two / three / four survivors. The 768 fit paths
split 404 / 316 / 48 / 0. The first 32 IDs of the first fit
(101,000,489–101,000,520) matched reference dispatch on all 464 named
flight records, frames and 32 endpoint metrics per path. Pairing covers
only the first block. Maximum relative event shift across schedules was
below 1.783e-9 and the largest batch shift was below 8.797e-7 of its
quarter allowance. These checks cannot establish physical accuracy.

## Accounting and replay

One host RTX 5060 on cuda:0 ran with driver 620.85.02, CUDA Toolkit
12.9, Warp 1.11.1, Python 3.12.12, NumPy 2.3.4 and SciPy 1.16.2.
The CUDA-required suite passed all 565 tests. A separate compute process
was visible at suite exit. The external gate then took 377.231 s with
75 idle samples, ending with all heavy slots free. Only this slot was
busy on entry. No competing compute process was observed during timing.
Samples cannot ensure exclusive access. Setup through cleanup took
514.152 s. There were no failed timing attempts or replacement inputs.
The Warp pool peaked at 1,040,795,664 bytes, host RSS at 1,200,588 KiB
and sampled free device memory stayed at or above 8,011,579,392 bytes.

The admitted evaluation took 136.559 s including 0.037 s admission,
86.289 s primary wet calls and 14.312 s scoring calls. Residual time
of 35.920 s includes the 20.689 s matched checks, fixture construction
and hashing, imports, gaps and cleanup. Private caches started empty.
Optimized wet compilation (15.496 s), matched reference compilation
(17.286 s) and both scoring module loads (0.432 and 0.113 s) are
already in controls, residual and warmup respectively. Using unrounded
inputs, overhead is 30 s admission allowance plus 1.5 times residual,
controls (17.076 s) and combined warmup (3.489 s), plus 60 s reserve
and 5 s grace. External waiting is separate.

Freeze `4227169a1021aaf59f533655854dc53d19ab59d0` precedes measurement.
Offline checks reproduced the input hashes, tickets, matched records,
stage counts and budget arithmetic. Both completed historical budgets
replayed byte for byte and both contention stops were refused. For
[offline replay](timing_s2.md#launch-and-stop) use elapsed
136.5585160255432 and admission 0.03692913055419922 seconds.
Private ledger SHA-256 is
`0148f649ce253b0be6f871b822cc3ba4597adceee8a7d5f0f3af809695a18462`.
The sorted 145-file checksum list has SHA-256
`2f11c3e25b2534f87b9a1e7a9f0eb176f91601471a23dc1d22d09e66d58ef6a1`.
