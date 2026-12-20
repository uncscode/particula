# Timing the four-member wet comparison on CUDA

This protocol precedes the timing run. Keep [the chamber](design.md),
[solver and decision margins](precision.md), [verified path cap](cuda_path.py)
and [tiled analysis](scoring.md) unchanged. No candidate, held-out data,
precision claim or scientific score. Never pool timing inputs with pilots.

## Matrix and stops

Use [the ledger](timing_budget.py) in order, on one idle RTX 5060,
cuda:0, binary64, one thread per numerical library. Start with empty
Warp and CUDA disk caches. Run the local study suite first, requiring
CUDA. Use one foreground heavy slot, a 30 s admission wait and an outer
300 s timeout plus 5 s kill grace from before admission. Stop between
calls at 220 s inside the runner, under 2 GiB free device memory, under
12 GiB available host RAM, on competing compute processes, resource
pressure or stalled work. Require 10 GiB scratch at admission. Record
versions, device load, memory, allocator high water and source hashes.
Flush attempts before launch. Keep all private logs, attempted ranges,
tickets, results, refusals and flight archives with checksums. Stop on
the first failed audit, solver failure, incomplete, duplicated or
nonfinite record. No retries or replacements.

- Start at 52,600,000 with one zero-kernel control per schedule using
  three literal (1, 0) tickets. Then warm eight wet paths, fit three
  fresh repetitions each of 16 and 32 and check three of 45 (32 + 13).
  Consume consecutive IDs through 52,600,287. Use PCG64 seeded by
  [0x47353657, ID], drawing Exp(1) then U[0,1) three times. Pair only
  base, tighter growth, tighter hazard and extra observation within
  each batch. Require both one and two survivors represented across
  the three 32-path fits. Never enlarge the 33-path solver limit.
- Run the original synchronized dispatch and reopen the hashed flights.
  Require status, IDs, tickets, accepted steps, clock and root counts,
  stage completion, event, margin, phase and frame replay checks.
  Preserve comparisons through the first differing race. Require the
  same pair, clock classifications, count and bins, relative event
  time shifts ≤2e-7 and each batch mean shift ≤¼ allowance. Pack each
  audited final frame with unit multiplicities and zero padding for
  [observe](metrics_gpu.py). Keep its 16-spacing veto. Check all 32
  metrics against the pilot observer, exact discrete count shares and
  number, film gain within 2e-36 kg, otherwise relative error ≤5e-14.
- Size only from the archived [CUDA screen](precision_results.md).
  For each metric use its CUDA sample SD and quarter allowance in
  [required](feasibility.py) with families 1 and 896, floor 128. Use
  the largest once, 52,176 and 220,575 respectively. Keep the five
  unresolved zero-spread bins and [original scenarios](report.md) of
  75,560 and 319,433. Assume equal counts for all reference variants.
  Six independent cells have four variants each at the **floor** of
  128 paths per cell. Candidate variance and actual counts are unknown.
- Separately time [workload](scoring_gpu.py) on deterministic synthetic
  4 × 32 tables, one row per whole path. Use namespace 0x47353646,
  consecutive IDs from 53,000,000 in group order without reuse. Use
  the dyadic 256-row pattern in [the runner](timing_cuda.py) to check
  all raw and paired point means and extrema using a tiny period.
  Use Philox prefix 0x47353642, contiguous disjoint replicate ranges
  starting at zero, all seven group keys. Warm 257 draws at 128 paths
  each. At each of the four exact reference sizes in ascending order,
  fit three 1,536-draw calls and check three independent 1,681-draw
  calls. Use 128 × 4,096 tiles, including the 17-draw tail. Require
  all stage guards, correct chunks, indices, workspace and finite
  noncollapsed synthetic quantiles. No literal indices or dense grids.

## Elapsed-time model

Report median, slowest and sample SD in seconds. Synchronize before
and after work. Charge the inclusive wet batch once, including guards,
tickets once at baseline, transfers, journal I/O, independent audits,
observation and paired comparisons. The inner paths time and observer
time are diagnostics only. Use **1.5 × slowest** 32-path repeat per
schedule, allowing 50% for load variation and prediction error. Check
each schedule against twice its bound at 45. Charge every tail as full.

For each table size, timestamp existing synchronized stage checks after
points and each retain. Charge once for validation, upload, point work,
final heap sort, selection, transfers, diagnostic output, checks and
cleanup outside these tile intervals. Charge the first ten tiles once
(including first tile allocation and filling 1,201 slots per tail).
Use the slowest subsequent full tile for every remaining tile. Each
tile includes index generation, reductions, contrasts, retention,
launch and synchronization overhead. Sum the separate maxima over fit
repeats and multiply by 1.5. Check at 14 tiles. Show the conditional
280,001-tile scenario only for that exact table shape. This short
saturated sample cannot bound long-run or different-data heap costs.
No extrapolation from a smaller cached table.

Exclude prediction checks from fitting. A check above its prediction
invalidates that estimate without refitting. Check the slowest of the
three repeats. Use the following once-only accounting in seconds.

```text
O = max(30, observed admission) + 1.5 × (residual + controls + warmup)
    + 60 reserve + 5 termination grace
R = ceil(N / 32) × sum(four wet schedule bounds)
T = O + R + six cells with their refinements + scoring + remaining output
```

Residual is outer elapsed less admission and all timed calls, including
imports, remaining setup, synthetic construction, between-call gaps and
shutdown. Cold compilation stays in controls and warmup. Reusing the
entire measured residual as overhead retains pilot-only work. Full
output, candidate and long-run bounds still require separate evidence.
Report 3,600 − O − R for missing work. Reject when even a validated
necessary reference component exceeds 3,600 s. Otherwise hold as
unpriced wherever a necessary bound is missing. No admission from
these timings. A different solver, batch regime, estimator, hardware,
family or precision requirement needs a new decision.
