# The four wet reference schedules exceed one hour

**Reject the proposed comparison on this implementation and GPU.**
Even the smallest scenario needs an estimated **8,879 s** for the
reference and its three perturbations. Using the four median times
without the safety margin still gives 5,784 s. The [protocol](timing.md)
requires a stop here. No candidate, held-out paths, full bootstrap or
scientific score ran.

## What fits in 3,600 seconds?

Times are seconds, rounded after calculation. Each row shares one
reference across the six order and level cells. R includes the baseline
once. Remaining time subtracts R and 143.52 s of overhead. The last
column adds a **conditional synthetic** scoring projection to those two
costs. Candidate work, any extra output and a defensible long-run
scoring bound remain unpriced. The marginal rows assume the same
cohort for all four schedules. In both simultaneous rows, the baseline
alone exceeds 3,600 s.

| Source and sizing | Paths | Batches per schedule | Base | R | Remaining | With synthetic scoring |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CUDA marginal | 52,176 | 1,631 | 1,598 | 8,879 | −5,423 | 14,831 |
| Original marginal | 75,560 | 2,362 | 2,315 | 12,859 | −9,402 | 21,235 |
| CUDA simultaneous | 220,575 | 6,893 | 6,756 | 37,526 | −34,069 | 66,394 |
| Original simultaneous | 319,433 | 9,983 | 9,784 | 54,348 | −50,891 | 97,401 |

The [previous CUDA screen](precision_results.md) supplies the means
and SDs, separately from the [original 32 paths](report.md). Applying
`max(128, ceil((z × SD / quarter)²))` to all 32 CUDA columns, with
upper normal probabilities 0.025 and 0.025/896, makes number limiting.
Its SD is 0.4825587044 and its quarter allowance is 0.004140625.
The 16 nm count CDF needs 35,782 or 151,268, area 6,332 or 26,766,
second moment 6,418 or 27,132 and release 7,750 or 32,762. The five
zero-SD bins (mixed through 12 nm, A-only and B-only in 15–16 nm and
above 16 nm) remain unresolved despite the arithmetic floor of 128.
These plug-in scenarios establish neither sufficiency nor coverage.
Timing paths do not update the pilot estimates.

Even with all post-overhead time available for reference, the four
rows require 15.10, 21.86, 63.81 and 92.42 complete four-solve sets/s.
The 32-path medians imply 9.02 sets/s, the conservative model 5.88.
There is no candidate allowance. A useful next experiment would first
require a separately reviewed change to reference throughput or study
design and a new paired batch prediction check. Candidate timing alone
cannot close the deficit. This result concerns the current 32-path
dispatch and audited workload. It gives no device-wide speed limit.

## Synchronized wet timings

Entries with three numbers are median / slowest / sample SD over three
fresh repetitions, in seconds. The prediction charges the 13-path tail
as another full 32. The 45-path check tests scheduling a 32-path call
and a 13-path call. It does not test a larger device batch or sustained
throughput. All four checks fit without refitting.

| Schedule | 16 | 32 | Median paths/s at 32 | 45 prediction | 45 observed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | .581 / .603 / .014 | .650 / .653 / .043 | 49.23 | 1.960 | 1.266 / 1.287 / .042 |
| Growth | 1.169 / 1.230 / .037 | 1.290 / 1.294 / .084 | 24.82 | 3.883 | 2.544 / 2.593 / .096 |
| Hazard | .629 / .655 / .017 | .700 / .713 / .046 | 45.73 | 2.139 | 1.332 / 1.343 / .024 |
| Grid | .831 / .861 / .072 | .907 / .969 / .121 | 35.28 | 2.906 | 1.653 / 1.685 / .132 |

The 1.5 × slowest batch costs are 0.98006, 1.94144, 1.06938 and
1.45317 s. Inner [paths](cuda_path.py) medians at 32 were 0.5793,
1.2210, 0.6286 and 0.8333 s including copies and built-in audit.
Packing, [device observation](metrics_gpu.py) and comparison took
0.92–0.94 ms at the median. Both are already inside each inclusive
time. For 32 paths the main path upload is 6,912 bytes plus the clock
grid, with a 55,296-byte flight download (69,120 with the extra clock).
Observation adds 5,120 bytes up and 8,320 down. The 32 × 16,384
provisional segments occupy 130,023,424 bytes. No larger batch was
assumed to have the same performance.

All 287 fresh wet IDs including warmup completed on all schedules.
Each schedule had 699 jumps and 139, 134 and 14 endpoints with one,
two and three survivors respectively. The 96 fit paths at size 32
split 51, 43 and 2. All four zero-kernel controls retained four members.
No refusal, replacement, changed pair, clock side, count, bin or
ambiguous radius occurred. The following totals exclude controls.

| Schedule | Accepted growth steps / attempts | Provisional steps / attempts | Clock trials | Root iterations |
| --- | ---: | ---: | ---: | ---: |
| Base | 869,879 / 875,504 | 1,003,562 / 1,008,548 | 1,139,015 | 1,398 |
| Growth | 1,858,156 / 1,865,946 | 2,151,597 / 2,158,633 | 2,443,521 | 1,398 |
| Hazard | 869,879 / 875,504 | 1,003,562 / 1,008,548 | 1,201,432 | 1,398 |
| Grid | 905,528 / 911,153 | 964,235 / 969,115 | 1,225,276 | 1,398 |

Across 4,231 wet frames the largest absolute film and vapor residuals
against U − E were 4.054e-35 and 1.717e-36 kg or less. Minimum tie,
motion and origin clearances exceeded 9.816e-4 integrated hazard.
Visited selection boundaries cleared 3.523e-4 in probability and
events cleared both clocks by at least 2.170e-4 s. Maximum relative
event shift was 1.824e-9 or less. No absolute batch mean shift exceeded
7.557e-7 of its quarter allowance. Replay checks internal consistency.
It cannot rule out shared solver bias or rare failures in a longer run.

## Synthetic scoring at the proposed table sizes

Each row uses six additional groups of 128, each with four variants.
These are floor-sized fixtures. The inputs model no candidate spread.
The [scorer](scoring_gpu.py) performed 6,474,275,488 path selections
across 14,685 path chunks in 25 independent calls including warmup.
The 38,861 synthetic replicates are disjoint across calls. Never combine
them for inference. At each fixed table size, the 1,536-draw fit uses
12 full tiles. The independent 1,681-draw check uses a fresh table of
the same size and 13 full tiles plus 17 rows. All four predictions
covered the slowest short check. This leaves long-run behavior open.

| Reference paths | 1,536 draws (s) | Median draws/s | 1,681 prediction (s) | 1,681 observed (s) |
| ---: | ---: | ---: | ---: | ---: |
| 52,176 | .19985 / .20136 / .00165 | 7,686 | .34372 | .21510 / .21626 / .00236 |
| 75,560 | .27758 / .27933 / .00103 | 5,534 | .47782 | .30192 / .30384 / .00229 |
| 220,575 | .93247 / .93286 / .00030 | 1,647 | 1.60529 | 1.01087 / 1.01103 / .00068 |
| 319,433 | 1.38784 / 1.38895 / .00545 | 1,107 | 2.39141 | 1.49766 / 1.49798 / .00057 |

Below, fixed, fill and later tile are separate maxima in milliseconds.
The conditional cost in seconds is 1.5 times fixed plus the ten-tile
fill plus 279,991 later tiles, with the factor applied to the entire
sum. Tables and workspace are decimal MB. Workspace includes the
uploaded tables, tiled scratch, both heaps and small-array allowance.

| Paths | Table / workspace MB | Fixed ms | Fill ms | Later tile ms | Conditional seconds |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 52,176 | 54.21 / 82.44 | 36.32 | 137.51 | 13.828 | 5,808 |
| 75,560 | 78.16 / 107.20 | 43.48 | 196.66 | 19.602 | 8,233 |
| 220,575 | 226.66 / 260.77 | 112.21 | 684.42 | 68.392 | 28,725 |
| 319,433 | 327.89 / 365.46 | 164.98 | 1,020.64 | 102.164 | 42,909 |

Median setup through the first point check ranged from 26.69 to
138.96 ms. Median finish after the last retain through synchronized
return, including final selection and downloads, ranged from 5.51 to
6.36 ms. Fixed cost also includes result logging and checks. Index
generation, random gathers, reductions, contrasts, heap operations
and stage synchronization all ran. No kernel-only rate was substituted.
The 257-draw warmup cannot price the larger tables. Cache residency was
not instrumented. Only two fully post-fill tiles per fit were sampled.
Replacement patterns, contention and sustained clocks can change.
The 50% planning margin provides no statistical guarantee.
[35,840,001 draws](scoring.md) have a conditional rank bound only.
The long-run scenarios above play no role in rejecting the reference.

## Accounting and reproduction

The single evaluation took 89.807 s from before admission through
cleanup. Admission took 0.036 s, all wet calls 58.814 s and all scoring
calls 17.917 s. The residual was 13.040 s. Controls including first
compilation used 15.902 s, wet and scoring warmup together 3.402 s.
These are subsets of the timed calls. Cold Warp module loads were
14.498 s for paths, 0.287 for observation, 0.201 for reductions and
0.444 for scoring. The overhead charge is
`30 + 1.5 × (13.040 + 15.902 + 3.402) + 60 + 5` seconds, including
a full admission wait, reserve and kill grace. All other pilot repeats
are replaced by the modeled workloads.

Run on Linux x86-64, RTX 5060 cuda:0 (sm_120), driver 620.85.02,
Warp 1.11.1 with CUDA Toolkit 12.9 and default release settings,
binary64, Python 3.12.12 (Clang 20.1.4), NumPy 2.3.4 and SciPy 1.16.2.
Warp memory pooling was enabled. Peak pool use was 358,226,240 bytes,
host process peak RSS 1,179,628 KiB. Between calls at least
8,013,676,544 device bytes were free. These snapshots and pool usage
exclude transient non-pool peaks. Scratch had 123 GiB free. No other
compute process was seen. GPU utilization was zero before and after
the job, temperatures 41 and 54 °C. No continuous load trace was taken.

The timing run used the [runner](timing_cuda.py), [budget](timing_budget.py),
tests and protocol at freeze `e5657713e0c8ee9792c7ed3c9228e942c908f598`.
All 454 local study checks passed at that revision with CUDA required.
The private ledger has SHA-256
`0b17a12a1c1b838ba8ef0e77de8290e77ab752081a68b8393382ff2455b28110`.
The SHA-256 of `run.sha256`, the run-file checksum list sorted by path, is
`27183c5b6560e3fd8af8b5f437df4291653516ca8048afc5de32e7050126d70d`.
An offline audit rechecked ticket generation, all archive hashes,
IDs, status, counters and timing arithmetic.

### Offline checks after the freeze

The reader now checks the manifest, attempt order, scoring counters,
tile dimensions, workspace, rank fields and diagnostic flags. The
nonoverlapping call totals must fit inside the recorded completion
time, which must fit inside outer elapsed time less admission. The
220 s guard runs between calls, before the completion timestamp.
All 31 focused tests passed, including altered journals. Reading the
original ledger reproduced the budget byte for byte. The measured
workload, estimator and decision rule are unchanged. No timing run
was repeated.

From the root run `G5_REQUIRE_CUDA=1 python -m pytest -q -s -x -Werror
--no-cov studies/sd-g5/*_test.py` under the [resource limits](timing.md).
For a separately authorized reproduction, set the Warp and CUDA
cache directories to new scratch paths inside the wrapper. Record
wall times immediately before admission, on entry and after cleanup.
Run `python -Werror studies/sd-g5/timing_cuda.py "$NEW_DIRECTORY"` once.
For offline reporting append outer elapsed seconds and admission seconds
as two more arguments after the directory. Verify private checksums
first. A replay cannot supply independent evidence.
