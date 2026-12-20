# Where does the candidate spend its wall time?

One independent diagnostic uses the [audited candidate](candidate_cuda.py)
at `d35b352`. The [previous rejection](candidate_results.md) stands. Its
allocation and the new allocation each close permanently on first use.
No pooling, replacement, retry, refit, scoring, held-out draws or long
run. This checks timing at one shape. It cannot establish physical
accuracy, production cost or an overnight budget.

## Isolate archive handling first

From the repository root use
`python -Werror studies/sd-g5/candidate_archive.py OLD_RUN NEW_DIRECTORY`
in a light slot. Preload the verified arrays from the missed batch 074
and large fit 009 once. Alternate them 12 times each, preserving every
new archive. Time only the [archive routine](candidate_archive.py).
No simulation or GPU. The old post-download interval also included work
outside that routine. A fresh copy cannot identify the historical cause.

## Freeze before the CUDA matrix

Use the [original work and pairing](candidate_timing.md) with separate C
and G stages, including the current replay of accepted slots and cores.
Independently require exactly one count per requested path and a scalar
stage total, all equal to scheduled collision passes plus four times the
number of growth calls. Keep the one- and two-survivor fit gate.

Reserve 130,000,000–139,999,999 including unused IDs. Translate the
[original matrix](candidate_timing.py) by 20,000,000. Start with the
literal one-merge, zero-flux control at 130,100,000, then eight warm
GCG 256 cycle-refinement paths from 131,000,000 with prefix 0x47354A57.
For CG, GC, GCG each at 128 then 256 cycles, cell i = 0…5 starts at
132,000,000 + 10,000 i. Share only the common pass prefix across the
four variants within the same cell and repetition. Keep PCG64 permutation
and ticket construction. In repetition, cell, variant order run

1. Three 128-path fits per setting at offsets 0, 128, 256 (0x47354A43).
2. Three excluded 128-path calls at 384, 525, 666 (0x47354A54).
3. Their three 13-path tails at 512, 653, 794 (0x47354A54).

Use inclusive wall nanoseconds. Freeze each setting's limit at **twice
its slowest fit plus 10 ms**. Require every excluded full and tail at or
below that limit and every matching sum at or below twice the limit.
**Any miss rejects extrapolation.** Continue after timing misses alone
to observe all 72 full, 72 tail and 72 pair checks. Log every miss.
Any correctness, archive, resource or execution fault stops immediately.
Preserve partial evidence. Completion describes coverage only.

## Accounting

Use synchronized host monotonic clocks. From the first attempt log
through final synchronization charge the following disjoint intervals.

* Endpoint includes ticket generation, upload, CUDA stages, download,
  audits, metrics and synchronization. This is wall time, not kernel time.
* Write includes exclusive creation, uncompressed NPZ and close. Read
  the bytes, then compute SHA-256 separately. Reopen and decode, keeping
  both member loads per field as before. Subtract the timed name, value
  and dtype comparisons from this interval. Decode includes byte-buffer
  release, loop overhead and close. No fsync or cache eviction.
* Logging includes both flushed attempt and return writes. Cleanup
  includes releasing results and the original draws, then synchronizing.
  The remainder includes path construction, receipt preparation and
  timer gaps. Require the partition to sum to the inclusive interval.
* Record process CPU time around the inclusive timer and cyclic GC
  callback timestamps and generations with GC enabled. Record the
  archive call window. These observations overlap wall time. Do not
  add them to it or infer a cause from coincidence.

Separately report external admission, cold control, warmup, matrix,
and remaining elapsed time through wrapper cleanup. This last interval
includes imports, resource samples, closed-timer and decision logs,
GC event output and teardown.

## Execution limits

Verify clean committed sources and hashes. Use one numerical thread,
fp64 and empty private caches on the host RTX 5060, cuda:0. Require the
whole study suite with G5_REQUIRE_CUDA=1, warnings as errors and zero
skips first (480 s plus 5 s grace including heavy admission). Serialize
each GPU evaluation with the shared lock (600 s wait) inside its external
timeout. Follow [S2 admission](timing_s2.md#launch-and-stop), including
90 s of idle samples, no heavy jobs before admission and only this job
inside. Check contention, memory and disk between dispatches. Sampling
cannot ensure exclusivity. Keep the 220 s internal and 300 s external
measurement limits, 5 s kill grace and 3,300 s overall timeout including
the lock and availability. The one-use command from the checkout root
with the checkout on PYTHONPATH is
`python -Werror -u studies/sd-g5/candidate_io.py NEW_DIRECTORY`.
