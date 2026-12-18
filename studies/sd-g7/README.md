# Reusing checked inventories in the Brownian window

The first question in the [dry timing protocol](../sd-g6/timing.md) was
where the private window spends time. Both the NumPy and CUDA paths
checked the particle inventory twice at every pass boundary. The
outgoing state had already passed the same checks that the next step
applied to its input.

## Profile before the change

The [probe](inspect_cost.py) measured elapsed host time on the original
package at `853f7929e8f4e27f32b4af6ce566d4268522fcfb`. It warmed each
[eligible setting](../sd-g3/README.md) on stream 1024 and instrumented
stream 1025. Each column covers six complete 40 s windows, 288 passes
in total, including initialization and snapshots at 20 and 40 s.

| Calls timed on the host | CUDA (ms) | NumPy (ms) |
| --- | ---: | ---: |
| Whole loop | 1,108.8 | 945.9 |
| State validation and inventory | 685.6 | 660.3 |
| Checkpoint digest | 62.7 | 61.0 |
| Brownian transport helper | 35.1 | 30.1 |
| Group bounds | 39.4 | 34.0 |
| Admission | 10.3 | 8.8 |
| Pair update including backend-specific work | 138.7 | 38.5 |

Times include callees and instrument overhead. Across the CUDA passes,
launch calls took 14.9 ms, explicit synchronization 10.8 ms and the
two state readbacks 23.8 ms. These are **inside** the 138.7 ms, which
also includes allocation, uploads and diagnostic readback. The residual
includes host matching and bookkeeping. The probe does not isolate
random draws, all copies or pure device execution. An additional
cProfile run on just weight 1 at 64 passes spent 275 ms in CUDA
synchronization alone. Shared host and GPU load can change the split.
These figures motivated testing a common host change.

## Safety boundary

Only the [private window](../../particula/dynamics/coagulation/particle_resolved_step/_brownian_window.py)
uses the previous validated count, two species masses and material
volume. The values come from the same exact integer and compensated
sums as before. Initialization validates a detached copy. Each completed
pass checks a new candidate, including neutrality, exact count debit,
single-pass conservation and cumulative drift, before it can become
the next checkpoint. Every subsequent input verifies the digest covering
the totals, ordered particle bytes, stream, clock, box and runtime.
Inspection returns separate arrays. A failed batch publishes nothing.

This relies on trusted, immutable, in-memory checkpoints. The private
checkpoint layout and checksum change. Start a new window after changing
code. There is no conversion of old objects, public disk format or
device-loss recovery here. The sampling law, CUDA kernel, package
defaults and [physical evidence](../sd-g2/report.md) are unchanged.

## Comparison design

Run both implementations on the same host. The script extracts only
the original package from Git into temporary storage. Both use the
same study code. In block 0 run original then candidate for IDs 1026
and 1027. Reverse implementation order for block 1 using 1028 and
1029. Each block runs CUDA then NumPy in each process, with one numeric
thread and CUDA pooling off. Before timing a setting, replay IDs 1024,
1025 and the two block IDs. A fresh inventory from each snapshot checks
the candidate cache. Compare digests between implementations **within**
each backend. Each digest includes the initial checkpoint and every
subsequent ordered payload, stream, clock, identity, pair schedule,
ticket, bound, rate, probability and debit.

Time separate uninstrumented paths on the two block IDs from new box
construction to both detached observations and the 40 s stop. These
checks exclude process startup, compilation, fingerprinting, file I/O
and the reduction to physical observables. The final common-observable
cost study has a separate scope. Keep a shared optimization only if
both backends pass replay and the sum of the twelve elapsed paths per
backend falls in each order. This screen does not estimate a general
speedup.

## Decision

**Keep the validated totals.** The [raw records](results/) cover
48 paired timings. Each row below sums 12 fresh paths on one backend.
The reduction is one minus the ratio of the two sums.

| Backend | First implementation | IDs | Original (s) | Cached (s) | Reduction |
| --- | --- | --- | ---: | ---: | ---: |
| CUDA | Original | 1026–1027 | 4.2073 | 3.2106 | 23.7% |
| CUDA | Cached | 1028–1029 | 3.8912 | 3.2331 | 16.9% |
| NumPy | Original | 1026–1027 | 2.2115 | 1.3412 | 39.4% |
| NumPy | Cached | 1028–1029 | 1.9528 | 1.4025 | 28.2% |

The sums fell in all four comparisons. One CUDA path, weight 1 at
32 passes on ID 1029, rose from 328.0 to 329.3 ms. Four IDs per
setting on a shared machine give a limited engineering check. They
do not establish a stable percentage improvement or a ranking between
backends.

All 72 distinct trajectories (six IDs, six settings, two backends)
matched the original on their own backend. The candidate also matched
the six frozen G3 paths per backend, including continuation at 20 s.
The archive run checked legacy CPU restart, box reordering, rollback
and retry after partial readback on a healthy CUDA context. A supplied
CPU schedule test rejected a change to each cached field and a small
mass gain that the cumulative drift limit alone would have missed.
The G2 mean comparison and its step bias still apply only within the
original dry case. These runs add no physical qualification.

## Reproduction

Use a clone with the original commit available. The reduction needs
only the standard library. From the repository root, run

```bash
python -I -B studies/sd-g7/reduce_cost.py studies/sd-g7/results
```

The four JSON files record one elapsed time in seconds per row and
four digests in the order 1024, 1025, then both block IDs. The two rows
for each setting repeat the same four checks. The reducer requires
complete, matched blocks before printing any timings.

The optional commands below require the [G3 runtime](../sd-g3/README.md)
and an active project environment. Here the host used Python 3.12.12,
NumPy 2.3.4, Warp 1.11.1 and a GeForce RTX 5060 on `cuda:0`. The
replay command uses the published fingerprints. The original validation
also checked a local sealed archive of per-pass records and an earlier
CPU restart fixture, which are outside this checkout.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
study="$PWD/studies"
git archive 853f7929e8f4e27f32b4af6ce566d4268522fcfb particula | tar -xf - -C "$work"
(
    cd "$work"
    PYTHONPATH="$PWD:$study/sd-g3" WARP_CACHE_PATH="$work/profile-cache" \
        python -B -Werror "$study/sd-g7/inspect_cost.py"
)
PYTHONPATH="$PWD" WARP_CACHE_PATH="$work/replay-cache" \
    python -B -Werror studies/sd-g3/replay.py
bash studies/sd-g7/paired.sh "$work/records"
cat "$work/records/paired.csv"
```

Use a separate temporary directory for each run. The comparison keeps
the raw records there and refuses to overwrite an existing destination.
Elapsed times depend on concurrent use and cache state.
