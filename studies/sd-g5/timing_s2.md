# Time the optimized CUDA scorer with the wet reference

This is one independent timing evaluation. Keep the
[idle-window gate](timing_idle.md), [B2 matrix and decision](timing_b2.md)
and [original audits and accounting](timing.md). Only this opt-in ledger
uses [optimized scoring](scoring_modes.md). Keep every earlier allocation
closed, including unused ranges. Never pool, refit, replace or retry.

## Frozen inputs and order

1. Select `--s2` for [measurement and replay](timing_cuda.py). Use
   cuda:0 and binary64. Request `algorithm_mode="optimized"` for every
   primary wet and scoring call. Pair base, growth, hazard and grid as
   in B2. Use the literal control at 101,000,000 and consecutive wet IDs
   101,000,001–101,002,063 with PCG64([0x47354F57, ID]). Keep the three
   exponential / uniform pairs per ID. Warm eight, then run three repeats
   each of 32, 128, 256 and 269 (256 + 13). Compare the first 32 lanes of
   each schedule's first 256 fit to explicit reference dispatch with the
   same tickets after closing that primary timer. Require the B2 exact
   named-field, frame and endpoint checks. Keep the survivor mix gate.
2. Use consecutive synthetic IDs 102,000,000–106,078,735 in namespace
   0x47354F46. The dyadic tables depend on ID, variant and metric.
   Use Philox prefix 0x47354F52, all seven group keys, contiguous
   replicate ranges starting at zero through 47,053 inclusive and
   128 × 4,096 tiles. Warm 257 draws at 128 paths per group. In order
   use 52,176, 75,560, 220,575 and 319,433 reference paths with six
   128-path fixture groups, four variants each. For each shape run
   three 1,536-draw fits followed by three fresh 1,681-draw checks.
3. Last, check 8,193 draws once at 52,176 starting at synthetic ID
   106,025,792 and replicate 38,861. Keep ten fill tiles, **54** later
   full tiles and the one-row tail. This call and all other checks
   supply no fit observations.

## Clocks and decision

Use synchronized host `perf_counter` seconds. Keep inclusive B2 wet
timers and the first-fit matched checks in residual overhead. Record
each scoring call's SHA-256 of manifest, IDs, success flags and values
in group order during fixture construction outside the timer. Keep
construction and hashing in residual. Log every scoring receipt after
the synchronized device check has required exact counter equality.
Require raw points, then seven preparations, then one retain per tile
with all path chunks, then selection. Setup ends **after preparation**.
It includes raw point readback, validation, uploads and preparation
checks. Tile intervals end at successive retains. Finish includes
selection, downloads and final diagnostics through synchronized return.
The inclusive timer also covers logging results, the synthetic oracle,
cleanup and synchronization. Compute fixed work as inclusive minus all
tile intervals. Do not add setup or finish again.

Use only 256 fits for wet bounds. Test every excluded full and tail
call and pair against [B2 limits](timing_b2.md#prediction-and-decision).
For scoring, use separate maxima across the three fits of fixed work,
sum of the first ten tiles, and slowest later full tile. At T tiles
predict 1.5 × (fixed + fill + (T − 10) × later). Check each 14-tile
total (including 17 final rows) and the extra 65-tile total against
the corresponding limit. A miss invalidates that shape's projection.
Report every miss. Even on success, 280,001 tiles at the exact shape
are conditional. Compare inclusive fit medians to the separate
[idle-window results](timing_idle_results.md) descriptively.

Use the [original overhead](timing.md#elapsed-time-model) once and
charge each wet tail as full. Report baseline and all four schedules
for each archived size, withholding invalid estimates. Reject if the
sum of validated mandatory wet bounds alone exceeds 3,600 s after
scaling. Otherwise leave unpriced. No candidate or held-out paths,
full bootstrap, output bound, inference or admission.

## Launch and stop

Require a clean committed freeze and verified hashes. Run the full study
suite first with `G5_REQUIRE_CUDA=1` in a separate foreground heavy slot
with a 480 s timeout and 5 s kill grace including admission. Require
all tests to pass without skips. Use one numerical thread. For timing,
limit setup through cleanup to 3,300 s plus 5 s grace. Log availability
separately for at most 2,400 s including light admission. Sample every
five seconds in a foreground light slot. Require 90 continuous seconds
of RTX 5060 samples at 0% utilization with no compute processes and
all four heavy slots free at admission. Recheck immediately outside and
inside the heavy slot (only this job busy). Defer a prelaunch race
within the availability limit. Use empty private Warp and CUDA caches.

Start a 300 s timeout plus 5 s kill grace before heavy admission with
a 30 s wait. From the checkout root invoke
`python -Werror -u studies/sd-g5/timing_cuda.py --s2 NEW_DIRECTORY`.
Keep the 220 s internal guard, scratch, RAM, device memory, workspace,
contention and numerical stops from B2. Retain all attempted ranges,
archives, failures and resource logs. Once Python starts any failure is
terminal. For offline replay verify hashes and append elapsed and
admission seconds to the command using the completed directory. Use
wall seconds from just before heavy admission through wrapper cleanup,
with admission ending at slot entry. Exclude external availability.
