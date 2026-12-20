# CUDA contention stopped the 256-path timing run

**No new budget is available.** The [B2 protocol](timing_b2.md) requires
a stop if another compute process appears. The guard detected two CUDA
process IDs before the third 256-path grid call. The runner stopped
before dispatch with 7,888,764,928 device bytes free and 84.155 s on
its internal clock. The [reader](timing_cuda.py) rejected the incomplete
ledger. There was no retry, replacement or continuation.

The single admitted evaluation took 86.467 s through wrapper cleanup,
including 0.040 s for admission. A prior availability check found a busy
device and deferred before admission. At entry the RTX 5060 on cuda:0
showed zero utilization and no compute processes. The checks were
snapshots. They cannot establish when the competing process started
or how much the earlier timings were affected.

## What completed

There were 43 of 68 planned optimized calls. The control, warmup, 32
and 128 ramps and first two 256 repetitions completed on all schedules.
Only baseline, tighter growth and tighter hazard completed in the third
256 repetition. Those schedules reached ID 71,001,256, grid reached
71,001,000. Retain the entire allocation as reserved.

| Completed work | Calls | Path records | Flight records and corresponding frames |
| --- | ---: | ---: | ---: |
| Optimized, including four controls | 43 | 4,772 | 17,656 |
| Matched reference subset | 4 | 128 | 488 |

On each schedule, IDs 71,000,489–71,000,520 from the first 256 fit
matched reference mode exactly on named flight fields, frames and all
32 endpoint metrics. All completed calls passed their numerical checks.
The largest relative event shift was below 1.763e-9 and the largest
batch mean shift below 1.039e-6 of its quarter allowance. These checks
cover only the retained prefix.

Optimized calls totaled 61.565 s including the 17.366 s cold path module
load. The separate checks took 22.063 s including an 18.443 s reference
module load. The highest recorded Warp pool use was 1,040,795,664 bytes.
This excludes non-pool memory. None of these partial measurements enters
a prediction or throughput estimate.

No 269-path check or synthetic scoring call ran. All eight predictions
remain untested. Recomputing the [archived sizing](precision_results.md)
reproduced 52,176 and 220,575 paths with five unresolved zero-spread
bins. Neither these nor the original 75,560 and 319,433 scenarios have
a validated B2 reference cost or remaining time. Candidate and full
output costs also remain unknown. Keep the [original decision](timing_results.md)
scoped to its 32-path dispatch. No held-out paths, candidate simulation,
precision qualification or scientific score resulted.

## Evidence

The [runner](timing_cuda.py), protocol and tests were frozen at
`83ec538f50651d9ad670819117459208ab5489bf`. All 502 study tests passed
with CUDA required before measurement. The host used Linux x86-64,
driver 620.85.02, Warp 1.11.1, CUDA Toolkit 12.9, Python 3.12.12,
NumPy 2.3.4 and SciPy 1.16.2. Both caches started empty.

Offline checks verified the attempt order, tickets, 47 journal and
archive pairs, statuses, stage markers and cross-mode agreement. The
original ledger still reproduced its budget byte for byte. SHA-256
of the private failed ledger is
`fa70e47093876e5fb776af19c4a8c6a811adce8e5284d33816c43e3536f032e6`.
The sorted 95-file run checksum list has SHA-256
`1ad51d01f9e32fe54c1cfd347ffc9329645d46fca18880ede47ec2c7db88f02c`.
