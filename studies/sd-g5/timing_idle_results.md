# Larger wet batches shorten the reference, but the comparison stays on hold

The four wet schedules on an RTX 5060 reached **48.56 complete sets/s**
at the 256-path medians, up from [9.02 at 32](timing_results.md), a
5.38× increase. A set includes all four schedules for one ID.
The conservative rate rose from 5.88 to 31.09 sets/s. These compare
separate timing runs on fresh inputs, including host checks and I/O.
The [first](timing_b2_results.md) and [second](timing_quiet_results.md)
contention stops remain closed. Only the independent
[idle-window evaluation](timing_idle.md) contributes to the new estimates.

## One-hour decision

**Reject both simultaneous scenarios.** The reference alone exceeds
3,600 s, even using medians without the margin (4,544 and 6,579 s).
Both marginal scenarios leave time, but the full cost remains **unpriced**.
The [decision rule](timing_b2.md#prediction-and-decision) labels a size
`infeasible` when the validated mandatory reference schedules alone
exceed the hour at 1.5 times their slowest fit times. This is a planning
rule for this implementation. It does not establish a minimum runtime.
`unpriced` means the full cost is unresolved. No scenario qualifies
for a precision run.

All costs below are projected seconds, rounded after calculation.
R includes the baseline once plus tighter growth, tighter hazard and
the extra observation. Each tail costs one full batch. Remaining time
is 3,600 − 175.44 overhead − R. Candidate cells, sustained scoring and
remaining output must share any positive balance. The balance assumes
uninterrupted GPU access after admission. Idle checks cannot reserve it.

| Sizing | Paths | Batches per schedule | Previous R | New baseline | New R | Remaining |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CUDA marginal | 52,176 | 204 | 8,879 | 330 | 1,680 | 1,745 |
| Original marginal | 75,560 | 296 | 12,859 | 479 | 2,437 | 987 |
| CUDA simultaneous | 220,575 | 862 | 37,526 | 1,396 | 7,098 | −3,674 |
| Original simultaneous | 319,433 | 1,248 | 54,348 | 2,021 | 10,277 | −6,852 |

Recomputing all 32 sample SDs and quarter allowances from the
[archived CUDA screen](precision_results.md) again made number limiting
(SD 0.4825587044, quarter 0.004140625, families 1 and 896).
Keep the [original sizes](report.md) separate. The five zero-spread
bins remain unresolved, covering mixed through 12 nm and A-only and
B-only in 15–16 nm and above 16 nm. No timing inputs update sizing.

## Measured wet work

Triples throughout are median / slowest / sample SD in seconds over
three repetitions. The [runner](timing_cuda.py) used optimized mode
in 32-thread blocks for all 68 primary calls. Inclusive times cover
tickets once, guards, transfers, synchronization, archive I/O, replay,
observation and comparisons. Only the 256-path fits determined the bounds.

| Schedule | 32 | 128 | 256 | Median paths/s at 256 |
| --- | ---: | ---: | ---: | ---: |
| Base | 0.680 / 0.685 / 0.018 | 0.862 / 0.904 / 0.040 | 1.036 / 1.080 / 0.046 | 247.15 |
| Growth | 1.347 / 1.381 / 0.045 | 1.531 / 1.563 / 0.022 | 1.783 / 1.852 / 0.089 | 143.62 |
| Hazard | 0.685 / 0.703 / 0.013 | 0.843 / 0.875 / 0.020 | 1.089 / 1.125 / 0.038 | 235.08 |
| Grid | 0.895 / 0.926 / 0.066 | 1.153 / 1.176 / 0.016 | 1.364 / 1.432 / 0.043 | 187.67 |

All excluded calls fit the [predeclared rule](timing_b2.md#prediction-and-decision).
Each fresh full and partial call took less than 1.5 × slowest fit. Each
pair took less than twice that bound. Summaries use paired totals.
The slowest fresh 256-path call exceeded the slowest fit by 0.7–2.5%
on each schedule. These checks cover only short runs.

| Schedule | Bound | Fresh 256 | Tail of 13 | 269 prediction | 269 observed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 1.6198 | 1.053 / 1.088 / 0.025 | 0.565 / 0.583 / 0.010 | 3.2395 | 1.622 / 1.653 / 0.019 |
| Growth | 2.7783 | 1.816 / 1.866 / 0.072 | 1.135 / 1.174 / 0.024 | 5.5567 | 2.951 / 2.994 / 0.049 |
| Hazard | 1.6881 | 1.123 / 1.154 / 0.046 | 0.595 / 0.598 / 0.015 | 3.3762 | 1.718 / 1.751 / 0.060 |
| Grid | 2.1483 | 1.362 / 1.464 / 0.059 | 0.837 / 0.906 / 0.121 | 4.2965 | 2.267 / 2.300 / 0.147 |

At 256 paths the four inclusive medians sum to 5.271 s. The corresponding
medians for `paths()` and observation sum to 4.000 s and 0.016 s.
The inclusive timers also cover host work such as resource checks,
archive I/O and replay. The medians need not add up exactly.

All 2,063 wet IDs per schedule completed including warmup. Each schedule
had 5,082 jumps and 1,054 / 911 / 98 endpoints with one / two / three
survivors. The 768 primary fit paths split 388 / 348 / 32. All controls kept
four members. On IDs 91,000,489–91,000,520, reference and optimized
mode agreed exactly on 464 flight records by named field, 464 frames
and all 32 endpoint metrics. These IDs cover only the first of eight
CUDA blocks in the first 256-path fit per schedule. Other blocks and
the 13-path tail had no paired reference check in this run. See the
[separate batch tests](cuda_batch_test.py) for multi-block coverage.
The matched calls ran between primary calls, outside fit timers.
Reference compilation could affect later cache and thermal conditions.

| Schedule | Growth steps / attempts | Provisional steps / attempts | Clock trials | Root iterations |
| --- | ---: | ---: | ---: | ---: |
| Base | 6,299,328 / 6,340,030 | 7,234,807 / 7,270,373 | 8,175,635 | 10,164 |
| Growth | 13,452,852 / 13,509,359 | 15,510,951 / 15,561,636 | 17,539,628 | 10,164 |
| Hazard | 6,299,328 / 6,340,030 | 7,234,807 / 7,270,373 | 8,596,274 | 10,164 |
| Grid | 6,543,427 / 6,584,300 | 6,928,328 / 6,963,094 | 8,798,028 | 10,164 |

Across 30,643 primary wet frames, absolute film and vapor residuals
against U − E stayed below 4.387e-35 and 1.764e-36 kg. Hazard clearances
exceeded 2.112e-4, visited probability boundaries cleared 2.055e-6 and
events cleared both clocks by over 3.697e-5 s. No changed pair, clock
side, count or bin occurred. Maximum relative event shift was below
1.983e-9 and maximum batch mean shift below 7.767e-7 of its quarter
allowance. These checks cannot detect shared solver bias.

## Synthetic scoring

The [CUDA workload](scoring.md) made 6,474,275,488 selections in 14,685
chunks across 25 calls including warmup. The 38,861 replicates used
disjoint counters. All four independent checks fit. Each shape used
six synthetic groups with four variants each. The 128 paths per group
are the minimum. Actual candidate cells may require larger tables.
No candidate ran.

| Reference paths | 1,536 draws | Median draws/s | 1,681 prediction | 1,681 observed |
| ---: | ---: | ---: | ---: | ---: |
| 52,176 | 0.19654 / 0.19773 / 0.00111 | 7,815 | 0.34008 | 0.21314 / 0.21445 / 0.00182 |
| 75,560 | 0.28380 / 0.28393 / 0.00017 | 5,412 | 0.48726 | 0.30550 / 0.30589 / 0.00064 |
| 220,575 | 0.93954 / 0.94047 / 0.00150 | 1,635 | 1.61708 | 1.03275 / 1.04223 / 0.00888 |
| 319,433 | 1.38874 / 1.38876 / 0.00111 | 1,106 | 2.39068 | 1.50680 / 1.52032 / 0.00825 |

The last column below projects 35,840,001 draws **conditionally** using
1.5 times the sum of the separate maxima for fixed cost, ten fill tiles
and 279,991 later tiles. Fixed work includes transfers, point calculations,
final heap sorting, quantiles and checks. Tiles include random draws,
gathers, reductions, contrasts, retention and synchronization.

| Paths | Workspace MB | Fixed ms | Fill ms | Later tile ms | Conditional seconds |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 52,176 | 82.44 | 35.410 | 136.518 | 13.698 | 5,753 |
| 75,560 | 107.20 | 47.388 | 198.606 | 19.712 | 8,279 |
| 220,575 | 260.77 | 117.516 | 685.952 | 68.647 | 28,832 |
| 319,433 | 365.46 | 163.522 | 1,021.407 | 102.214 | 42,930 |

Giving scoring all remaining marginal time would require at least
20,542 or 36,307 draws/s (rounded up to whole draws). Across 280,001
tiles that allows just 6.23 or 3.53 ms per tile on average. Even the
fastest full 128-draw tiles after filling the heaps took 13.45 and
19.58 ms respectively across the fits and checks.

Each fit sampled only two full tiles after filling the heaps. These
short checks cannot validate sustained performance. Tile times rose
with path count, but the timers do not isolate individual kernels.
A useful next measurement would time index generation, gathers and
reductions separately from heap updates at 52,176 paths, then check
sustained rates with representative inputs. Actual cell costs and
output bounds remain open. No full resampling or held-out evaluation ran.

## Accounting and evidence

The external availability gate took 348.104 s including a 0.413 s
deferral before Python when a second heavy slot became busy. A fresh
91.727 s idle interval ended with all four slots free. Both entry checks
saw only this job and an idle GPU. Elapsed time from the start of the
availability gate through cleanup was 484.893 s, or 575.132 s including
setup from the initial resource check. The model excludes the external wait.

The admitted evaluation took 136.499 s including 0.043 s admission,
86.198 s of primary calls and 18.081 s of scoring. The residual 32.177 s
includes 20.706 s of pilot-only matched checks that the model charges
once with the overhead margin. Controls took 18.309 s and combined
warmup 3.142 s within the primary and scoring totals. Optimized and
reference path module loads of 16.577 and 16.913 s are already in controls
and matched checks respectively. Overhead is
`30 + 1.5 × (32.177 + 18.309 + 3.142) + 60 + 5` s using rounded inputs.

On Linux x86-64, RTX 5060 cuda:0, driver 620.85.02, Warp 1.11.1,
CUDA Toolkit 12.9, Python 3.12.12, NumPy 2.3.4 and SciPy 1.16.2, the Warp
pool peaked at 1,040,795,664 bytes. Host peak RSS reached 1,199,556 KiB.
At least 8,011,579,392 device bytes were free at recorded checks. These
samples exclude transient peaks outside the pool. Private caches started
empty. No competing GPU process was observed during the admitted run.

Freeze `2301438d76ae71c6d72db1da739ec19a0c54d1f9` added the allocation
and command option to the [previous freeze](timing_quiet_results.md#evidence).
The launch gate reused the 514 CUDA-required passes at that earlier
freeze for the unchanged computation. The full suite was not rerun
for the new command option.
All 71 focused timing tests passed for this allocation. The original
budget replay matched byte for byte. Both incomplete ledgers were refused.

Offline checks verified all archive hashes, tickets, counters, matched
outputs and budget arithmetic. For [offline replay](timing_idle.md), use
elapsed 136.49906587600708 and admission 0.04301190376281738 seconds.
Private ledger SHA-256 is
`9009e5d36a56d60370ec908c564584cf4e463a50739c15c565f0df0a037f6482`.
The sorted 145-file run checksum list has SHA-256
`18b1eb4df63d0f9d31e1fc9cd4c8807a27006df8a3c62628ed123066147623fa`.
