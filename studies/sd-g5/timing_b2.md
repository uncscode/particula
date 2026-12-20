# Timing 256 wet paths per CUDA batch

Does the [larger dispatch](cuda_path.md#batch-more-paths-on-cuda) leave
time for the rest of the four-member comparison? This second protocol
(`g5d6-b2`) keeps the [original timing rules](timing.md) except for the
explicit changes below. Keep the [32-path results](timing_results.md)
separate. No candidate simulation, held-out data or precision decision.

## One evaluation

Use [the ledger](timing_budget.py) in order. Require the full study suite
on CUDA first. On one idle RTX 5060, use cuda:0, fp64, one numerical
thread and empty private Warp and CUDA caches. Start the 300 s timeout
plus 5 s kill grace before admission to a foreground heavy slot with
a 30 s wait. Retain the 220 s internal guard. Require 10 GiB scratch at
entry, over 12 GiB available RAM and over 2 GiB free GPU memory between
calls, plus the optimized workspace check before allocation. Stop on
contention, missing progress, resource pressure or any numerical,
archive or execution failure. Keep every attempt and failure. No retry,
replacement, pooling or fallback.

1. Use `algorithm_mode="optimized"` for every primary dispatch, including
   controls, warmup and tails. Use 32-thread blocks and at most 256 paths.
   Start with one literal zero-kernel control at ID 71,000,000. Warm eight
   wet paths, then run three fresh repetitions each of 32, 128, **256**
   and 269 (256 + 13). Consume consecutive IDs through 71,002,063. Draw
   Exp(1) then uniform three times from PCG64([0x47354257, ID]). Pair
   each batch across baseline, tighter growth, tighter hazard and grid.
   Require one and two survivors represented across the three 256 fits.
2. Keep the original synchronized inclusive timers, archive reopening,
   stage, status, work, phase, selection, margin, event, bin and
   quarter-allowance checks and all 32 GPU endpoint comparisons. For
   each schedule of the first 256 fit, **after** its timer, run the first
   32 IDs and identical tickets with `algorithm_mode="reference"`.
   Audit and reopen those flights separately. Require exact agreement
   by ID on named fields (ignore padding), frames and all GPU metrics.
   Time these checks separately and retain them once in residual overhead,
   including any separate compilation. They supply no rate estimate.
3. Use synthetic IDs from 72,000,000 through 76,025,791 under 0x47354246
   and Philox prefix 0x47354252 with disjoint replicate ranges from zero.
   Retain the [same synthetic work](scoring.md), 257-draw warmup and
   three 1,536-draw fits plus three fresh 1,681-draw checks at **each**
   of 52,176, 75,560, 220,575 and 319,433 reference paths. Keep six
   128-path fixture groups, four variants each, and 128 × 4,096 tiles.
   Include uploads, random draws, reductions, heap operations, quantiles,
   downloads and validation. Never run the full 35,840,001 draws here.

## Prediction and decision

Only the 256 repeats determine wet bounds. Use 1.5 × slowest per
schedule. Require every excluded 269 pair within twice its bound and
each fresh full and tail call within one bound. Charge every tail as
full. Use the [original scoring estimator](timing.md#elapsed-time-model)
at each exact shape, with separate maxima for fixed work, ten fill
tiles and one later tile. Check the slowest 14-tile observation.
Retain any missed prediction and invalidate its estimate without
refitting or choosing another batch size. Long-run scoring stays
conditional even on success.

Recompute the two CUDA sizes from the archived [screen](precision_results.md)
and retain both original sizes and all unresolved bins. For each N use
`R = ceil(N / 256) × sum(four schedule bounds)`. Keep the original
overhead O including admission, cold setup, controls, warmup, residual,
reserve and grace once. Report baseline separately and 3,600 − O − R
only with all four valid predictions. Reject if validated mandatory
reference schedules alone exceed 3,600 s, even if another prediction
failed. Otherwise mark unpriced. Candidate work, full output and sustained
scoring lack bounds. No case can authorize a score.

For a separately authorized measurement use
`python -Werror studies/sd-g5/timing_cuda.py --b2 NEW_DIRECTORY` from the
root under the limits above. For offline replay verify checksums, then
append elapsed and admission seconds as in the
[original instructions](timing_results.md#offline-checks-after-the-freeze).
Omit `--b2` for the original ledger only.
