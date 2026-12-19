# Cost of two dry observations in eight boxes

For which tested pairs does the same work give matching outputs, and
what did each implementation cost on this host? Use the [paired dry
design](paired.md) without changing the physics, the package, the two
clocks or the six settings. Eligibility applies only within a setting
and to the observed paths. [Earlier accuracy evidence](results.md)
concerns CUDA means at 20 and 40 s for this finite box. Keep the signed
bias and simultaneous limits separate from timing variation and the
precision of the new sample. Do not infer equal population errors,
cost at an arbitrary error target, a ranking across settings or a default.

## Fixed order and streams

Use eight new boxes per side from [fresh](../sd-g6/time_paths.py),
8,192 members per box, alternating pure slots, same IDs in ascending
order and PCG64 seed vectors `[0x47324201, 2, weight, passes, id]`.
Index settings j from zero in weight order 1, 2, 4 with 32 then 64
passes per weight. Reserve all eight IDs beginning at
`26000000 + 1000*j + 8*r`, including failures. These ranges exclude
G2, G3, G6, optimization, smoke and the previous dry studies through
[the paired design](paired.py). No pilot or extension.

1. One cold pair at (1, 32), r = 0, NumPy first. Fresh Python process
   per backend, CUDA driver disk cache disabled and empty private Warp
   cache for the first compilation. Leave OS file caches alone.
2. In one other process using that Warp cache, warm each setting once
   (r = 1) in forward order, CUDA first for even j, NumPy first for odd j.
3. Four measured rounds r = 2 through 5, forward on even rounds,
   reverse on odd. NumPy first for even j + r, CUDA first otherwise.
   Use adjacent serial attempts, one numerical thread, no concurrent
   batches. All 31 pairs undergo the same checks. Only the last 24
   enter warm summaries.

## Boundaries

Use monotonic wall nanoseconds. Cold starts just before the parent
launches each child and includes interpreter startup, study imports,
backend initialization and checks, and first use including compilation.
Warm starts after initialization, just before fresh construction.
Time through return of both clocks and all 30 grouped host observables
per box per clock. Include owner checks, status, event and loss
accounting, all state setup, transfers, snapshots, synchronization
and resident closure. Pause only for the initial input fingerprints
on both sides. Exclude subsequent audit, persistence, process teardown
and admission. Record the pause, inclusive interval, net time, and
overall launcher seconds separately.

- NumPy uses the private G3 `_start` and `_advance` serially per box
  with 40/passes seconds per pass. Count nonzero transfers and sum
  debits returned by the owner. Keep its native checks. Omit the
  separate NumPy schedule and per-pair decision audit in paired.py.
- Use the actual optimized `open_resident_batch` on cuda:0, default
  4,096 lattice and passes × (2 × slots + 256) words per box. Follow
  the two segments of `run_resident_batch` with both status readbacks
  and snapshot downloads. Request reconstructed PCG64 dictionaries at
  both clocks, including the extra midpoint read for equal outputs.
  Synchronize the device explicitly. Keep each returned boundary in
  memory before advancing to the next.

Report Linux process maximum RSS in KiB after the timed work. It can
include startup and previous work, including audits in the shared warm
process. Record requested device array bytes once per batch (the same
total repeats in every status) and raw host pool payload separately.
Neither gives peak VRAM. Do not infer incremental memory from RSS.

## Checks and reporting

Flush the schedule and each attempt before work. Save actual snapshots,
statuses, RNG and timed reductions after timing, including completed
boundaries on handled errors. Abrupt termination can lose buffered data.
Validate the actual outputs before proceeding to the next pair.

Require unchanged matching input hashes, ordered IDs, identity, mode,
schedule, pool, clocks and [snapshot checks](dry_checks.py). Require
exact ordered fp64 state, exact cumulative events and member loss,
exact grouped reductions including structural zeros, valid G2 support
and advancing cursors with matching PCG64 core and full state including
cache at each clock. Apply the [paired](paired.py) inventory, progression
and activity criteria including separate 2 × 10⁻¹² relative limits on
each species and material volume. Record signed status differences.
No claim about every transient decision. Stop on the first error,
incomplete work, runtime drift or mismatch. Preserve partial evidence
and elapsed time. No retries, fallback, exclusions or comparison from
an incomplete study.

Publish one row per pair with order, timings, resources and cumulative
events and losses summed once across the eight matched boxes at each
clock. For each setting report warm medians and ranges, also for paired
NumPy/CUDA time ratios. Show cold separately and retain warm-ups.
Describe particle-number sampling precision as sample SD divided by
√32 for the 32 distinct measured warm boxes at each clock, counting
each ID once. Use the sums and sums of squared losses to reproduce it.
No timing confidence interval or new population score.

## Reproduction outside CI

Use a clean committed Linux checkout, the [pinned runtime](collection.md)
and the selected Python and dev-run on PATH. From the root, only on
explicit request, run the following with an unused output directory.

```bash
dev-run status
mkdir -p .artifacts
studies/sd-resident/cost.sh .artifacts/dry-cost
```

One 600 s timeout plus 5 s termination margin covers admission (up to
60 s), setup, execution and analysis. Require a zero exit receipt,
a fresh compilation in the log, successful checksum verification and
a complete CSV. Keep raw files local. Reusing these IDs is a replay.
