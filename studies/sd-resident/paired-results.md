# NumPy and resident CUDA agreed at both dry observation times

All 48 paired paths completed once. At 20 and 40 s, all 96 comparisons
matched on ordered slot bytes, cumulative events, member loss and the
PCG64 core implied by the resident cursor. All 2,880 host-reduced
observable values matched bit for bit. This follows from applying the
same host reduction to matching snapshots. CUDA minus NumPy was zero
for every observable and every reported A mass, B mass and material volume.
The maximum measured relative inventory drift was zero on each side
at fp64 precision.

All 48 full final generator states matched, including 22 with a pending
32-bit half-word. The resident midpoint cache was unobserved. No boundary
discrepancy triggered a diagnostic replay. The resident implementation
looks up transport by integer volume, while NumPy computes it from the
particle state. Rounding can affect a decision near the acceptance
threshold. The resident segments exposed no individual pairings,
probabilities or decisions, so the boundary checks cannot establish
that every intermediate decision agreed.

## Work observed

Each row sums eight boxes, once per matched pair. Totals accumulate
from initialization. A selected collision can remove several physical
members when both slots represent more than one.

| Initial weight | Passes | Events at 20 s | Members lost at 20 s | Events at 40 s | Members lost at 40 s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 13,114 | 13,114 | 21,984 | 21,984 |
| 1 | 64 | 13,073 | 13,073 | 22,003 | 22,003 |
| 2 | 32 | 7,948 | 13,257 | 14,964 | 22,232 |
| 2 | 64 | 7,892 | 13,124 | 14,799 | 21,961 |
| 4 | 32 | 4,035 | 13,324 | 7,633 | 22,206 |
| 4 | 64 | 4,023 | 13,360 | 7,487 | 21,901 |

## What this tells us about the bias

Switching from CUDA to NumPy left every observed particle number
unchanged on these 48 streams. This gives no evidence of a CUDA-specific
shortfall on these paths. The [finite-box comparison](results.md) used
different streams and measured CUDA means only. It found 40 s particle
number shortfalls of 11.99 to 23.35 members per box across the six
settings. All 360 intervals met their limits, and 231 excluded zero.
These comparisons share a reference and include overlapping fields.

The cause of that bias remains open. The paired study supplies no
independent estimate of NumPy mean error or guarantee of agreement
on other paths. A cost comparison needs fresh workloads, evidence
supporting its accuracy assumptions and separate reporting of sampling
precision and systematic bias.

## Check a replay

The [protocol and runner](paired.md) were committed before measurement
at `da357472c66725f1251bbce00840abf51e09d484` on base
`8f12708eaad7ff9e524f022e636cedf8d372ee81`. The package tree was
`0c72e5114e1800bd8ff2e5e6800774ab1f33205b`. The host used CPython
3.12.12, NumPy 2.3.4, Particula 0.5.0, Warp 1.11.1, CUDA toolkit 12.9
and driver API 13.5 on GeForce RTX 5060 (sm_120, cuda:0). All six
optimized batches synchronized. There were no retries or exclusions.

The original journal is local. Its SHA-256 was
`76a73786bdfe6e599172a281588c04fed61e35abc3b37e6556ae8f191778f6cf`.
After checking the receipt and first two records for source and runtime
identity, compare the remaining attempt and observation records across
revisions using the same serialization. The digest includes runtime
identifiers and host reductions that can depend on the BLAS build.
Expect exact reproduction only on the measured host and software stack.
From the replay output directory
run `tail -n +3 pairs.jsonl | sha256sum`. The expected digest is
`a8ea721d26a3c95468befaf4089557971f5fd75fde8997c3d1c288860f54eae3`.
A different digest needs investigation even if the totals agree.
To reconstruct the table, group the 96 records containing `clock` by
`arm` and `clock`, summing `numpy.events` and `numpy.loss`. Confirm the
same sums for `cuda.status.total_events` and `cuda.status.total_loss`.
