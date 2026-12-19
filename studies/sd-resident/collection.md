# Collect dry Brownian observations

Run only on explicit request, outside CI. The two modes write separate
[journals](README.md). Neither runs inference.

- **Smoke** checks the plumbing using one direct path (24000000) and eight
  weight-one, 64-pass boxes (24000001–24000008). These IDs are reserved for
  development and the scorer rejects them.
- **Replay** reuses the original resident study streams. It supplies no new
  independent evidence. Keep every attempted ID, including failures. Stop
  on any error. Never retry selected paths, combine partial runs, substitute
  boxes or pool repeated samples.

## Fixed design

Use the [G2 dry box and observables](../sd-g2/protocol.md). Start with 4,096
pure A spheres of radius 10 nm and 4,096 pure B spheres of radius 20 nm.
Both are neutral at 1,400 kg/m³. The closed air volume is 8.192 × 10⁻¹⁰ m³
at 293 K and 101325 Pa. Only Brownian collection operates. Retain both the
20 s and 40 s observations from each path, with PCG64 seed vector
`[0x47324201, 2, weight, passes, id]`.

1. Replay 1,024 continuous-time individual paths on CPU with (0, 0) and
   IDs 21000000–21001023. The unchanged [individual wrapper](../sd-g6/time_paths.py)
   calls [finite_box.simulate](../sd-g2/finite_box.py), checks both integer
   tag inventories at each clock and counts channel selections. Check the
   final count debit against that event count.
2. In weight order 1, 2, 4, run 32 then 64 passes of 40/passes seconds.
   For zero-based setting j use 256 IDs from `22000000 + 1000 * j`, in
   32 consecutive batches of eight. Start with alternating pure slots.
   Call the private [run_resident_batch](../../particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py)
   in optimized mode on cuda:0 with the default lattice and random pools.
   Keep the two original segments. There is no pilot or 16-pass arm.

The [scorer](README.md) owns all statistical decisions and G2 tolerances.
These two clocks in this box give no validation for wet processes, other
devices, longer runs or performance.

## Run from the checkout root

Use a Linux Git checkout with the [pinned inputs](dry_collect.py) clean.
The package tree, G2 study, G6 wrapper and offline scorer must match the
pinned Git objects. For replay, use a reviewed revision that contains
the launcher, collector and snapshot checks. The worker rejects local
changes to these files and records their Git object IDs. Smoke allows
development edits and records the actual file hashes in either case.

The launcher requires Bash, GNU coreutils and the external `dev-run`
resource wrapper on PATH. Select the Python environment on PATH first.
Use CPython 3.12.12, NumPy 2.3.4, the checkout's Particula 0.5.0 with GPU
dependencies, Warp 1.11.1, CUDA toolkit 12.9 and driver API 13.5 on an
RTX 5060 (sm_120) at cuda:0. Keep one numerical thread. Verify the CUDA
doctor exits successfully with the named device and synchronized sum 256.

```bash
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
dev-run status
timeout -k 5s 120s dev-run heavy --wait 60 -- bash -ec '
    export WARP_CACHE_PATH="$TMPDIR/warp" CUDA_CACHE_DISABLE=1
    exec python -B plugins/particula-helper/scripts/doctor.py --verify-cuda
'
```

Choose a new output directory with an existing parent. Run the launcher
directly. It acquires one heavy slot and wraps admission through worker
exit, including compilation, transfers and synchronization, in a single
420 s timeout with a 5 s kill margin. Admission waits at most 60 s.
There is no device fallback. An admission deferral (exit 75) before
any work may be relaunched later in a new directory. For a startup
failure, confirm from the log and audit that the worker stopped before
the first `attempt` record. A missing audit alone cannot establish this.
Only after confirming a pre-attempt failure may you relaunch in a fresh
directory. Keep all evidence from the failed start. Never resume a partial
cohort.

```bash
mkdir -p .artifacts
studies/sd-resident/collect.sh smoke .artifacts/dry-smoke
```

For a separately requested **full replay**, use the following command.
It runs all 2,560 paths in one bounded job.

```bash
mkdir -p .artifacts
studies/sd-resident/collect.sh replay .artifacts/dry-replay
```

## Inspect the record

Require exit zero, an `exit` file containing 0 and a published
`smoke.jsonl` or `replay.jsonl`. Confirm its SHA-256 and row count (9 or
2,560) against the last record of `audit.jsonl`. Preserve the command,
log and audit with the journal. A timeout or abrupt stop can leave an
unfinished audit. Treat missing or mismatched evidence as failure.
Never score `pending`, the audit, or a smoke. Only pass the complete
`.artifacts/dry-replay/replay.jsonl` to the [offline scorer](README.md).

The audit identifies Git source objects, collector hashes, runtime and
device. Attempts flush before each direct path or batch. Observations
include both reductions and separate diagnostics. Every path needs at
least ten events and 1% loss by 40 s. After synchronization, compare
ordered caller input hashes and check returned IDs, clocks, mode, random
pool cursors and the final PCG64 core state. This does not audit every
ticket or cached half-word.

At each resident clock reconcile exact number debit, integer composition,
both tag totals, active and free slots, species mass and material volume.
The snapshot supplies zero charge by construction. Checking this field
only confirms the inspection format. Relative drift must stay within 2 × 10⁻¹²
independently for each species and volume in both snapshot and status.
Retain the ordered state hash, cumulative events and loss, active and
effective slot counts, largest weight and status including batch array bytes.

Device guards remain active. The two snapshots cannot independently
measure within-segment extrema, per-pass admission bounds or probabilities,
unequal-weight events, omitted same-slot intensity or peak device memory.

## Verify a replay against the original record

Use an independently verified copy of the original resident study journals.
First verify the [archive manifest and contents](results.md#offline-regeneration).
These are the original SHA-256 digests for the two inputs and score.

```text
2dde5be28bdede4807dcab7551da0ae1bdd8ec2e219dea2ce8c07fa0956c45e3  direct/rows.jsonl
30c06621d47d1e17d45cf6c1b7c2deb07c90c12548717ba1f52fd12baa20517f  cuda/rows.jsonl
1959edce0f942d27ac01dbdafc5562d5adceb235734be8d78f43ad8ee3f7895f  cuda/score.json
```

Compare by arm and trajectory ID in the declared order. Require all 2,560
paths exactly once. Compare both 30-field observations exactly at both
clocks, along with direct event counts. For each CUDA path compare both
ordered snapshot digests (original `checks[].hash` against the audit's
`checks.snapshots[].sha256`) and the complete corresponding `status`
objects, including counters and RNG cursors. Then compare the offline
score with the original analysis, including every signed difference,
simultaneous width and reference width.

Preserve the first differing ID, clock and field. Any mismatch fails
exact reproduction even if both analyses meet the physical limits.
Without the original journals, report path-level reproduction as
unverified. Agreement with aggregate tables alone cannot establish it.
