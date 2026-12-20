# All 72 fresh batches and their tails met the timing limits

The [independent diagnostic](candidate_io.md) recorded **zero misses**
in 72 full calls, 72 tails and 72 pair sums. The slowest full call used
72.05% of its limit. The largest fractions for a tail and a pair were
47.72% and 48.96%. The [earlier rejection](candidate_results.md) stands.
These are short dispatches on one machine. They establish no sustained
throughput, overnight cost, physical accuracy or convergence.

## A long collection overlapped the slowest archive

Call 81 ran CG at 256 cycles with cycle refinement, first excluded
repetition, IDs 132,010,384–132,010,511. It took **211.213 ms** against
293.128 ms, including 122.138 ms through the synchronized endpoint and
88.816 ms in archive handling. The next longest matrix archive took
14.493 ms. Process CPU time for call 81 was 210.818 ms.

Writing and closing took 3.022 ms, reading bytes 0.270 ms, hashing
1.984 ms, reopening and decoding 83.235 ms and comparisons 0.305 ms.
A generation-2 cyclic garbage collection started 5.709 ms into the
archive call and ended at 83.172 ms. Its **77.463 ms** overlap is
already included in wall time. All other observed collection overlaps
with matrix calls were below 0.186 ms. These timestamps show coincidence.
They cannot assign the entire delay to collection or recover the cause
of the previous miss.

## The saved payload did not reproduce the long interval

The [previous miss](candidate_results.md) included 80.340 ms after
synchronized download and checks. Before any new simulation, the
[offline diagnostic](candidate_archive.py) loaded that saved payload
and a large fit once, then alternated 12 new copies of each. All 24
archives reproduced the original bytes. Times below are median / maximum
wall milliseconds. Each total uses the actual round trip.

| Work | Missed batch 074, 1,237,132 bytes | Fit 009, 4,776,076 bytes |
| --- | ---: | ---: |
| Write and close | 1.071 / 1.128 | 2.922 / 3.810 |
| Read bytes | 0.045 / 0.161 | 0.190 / 0.905 |
| SHA-256 | 0.534 / 0.566 | 2.069 / 3.019 |
| Reopen and decode | 1.889 / 2.539 | 5.548 / 7.226 |
| Compare | 0.075 / 0.104 | 0.213 / 0.316 |
| Total | 3.607 / 4.360 | 10.894 / 13.633 |

Reopening and decoding took the largest median share, including the
second member load for dtype. Immediate reads can hit the page cache.
Close does not guarantee durable storage. The old interval also included
logging, cleanup and synchronization. Neither these copies nor the old
timestamps identify the cause of that delay. CPU and cyclic GC timing
were added only for the new CUDA run.

## Inclusive wall time

The 216 measured calls took 17.241 s across fits (6.386 s), fresh
full calls (6.450 s) and tails (4.405 s). Archive handling accounted
for 1.198 s (6.95%). The table gives disjoint wall milliseconds across
all settings. The endpoint includes host work, the separate coagulation
and condensation stages, transfers and audits. Process CPU time summed
to 17.183 s and overlaps these intervals.

| Interval | Sum | Median | Maximum |
| --- | ---: | ---: | ---: |
| Synchronized endpoint | 16003.113 | 67.412 | 172.017 |
| NPZ write and close | 315.869 | 1.618 | 3.189 |
| Read bytes | 25.297 | 0.103 | 0.407 |
| SHA-256 | 171.170 | 0.872 | 2.031 |
| Reopen and decode | 665.940 | 3.010 | 83.235 |
| Compare | 19.566 | 0.077 | 0.360 |
| Attempt and return logs | 14.142 | 0.062 | 0.397 |
| Cleanup and synchronization | 6.829 | 0.025 | 0.091 |
| Other work inside timer | 18.634 | 0.080 | 0.149 |

## Each setting passed its own checks

Times are inclusive milliseconds. Fits show median / maximum / sample
SD for three 128-path dispatches. Each maximum in the last three
columns comes from three excluded repetitions. Apply the single limit
to each 128-path call and each 13-path tail, and twice that limit to
each matched sum. The 24 medians sum to 2.120 s and the 24 single
limits to 4.648 s for one 128-path dispatch per setting. No larger
workload was tested. GCG splits growth across the collision step.
The growth and collision variants double only that process's calls.
Cycle refinement doubles the cycle count.

| Order, cycles, variant | Fits | Limit | Full max | Tail max | Pair max |
| --- | ---: | ---: | ---: | ---: | ---: |
| CG 128 base | 41.828 / 43.215 / 2.274 | 96.429 | 41.672 | 27.391 | 69.063 |
| CG 128 collision | 61.614 / 64.664 / 3.994 | 139.327 | 61.992 | 29.515 | 90.980 |
| CG 128 growth | 49.599 / 53.913 / 2.850 | 117.826 | 49.955 | 45.224 | 94.084 |
| CG 128 cycle | 71.720 / 75.386 / 3.231 | 160.771 | 74.040 | 49.395 | 120.980 |
| CG 256 base | 70.137 / 72.421 / 1.809 | 154.843 | 71.715 | 46.095 | 116.246 |
| CG 256 collision | 110.152 / 121.154 / 6.858 | 252.308 | 115.651 | 61.295 | 173.286 |
| CG 256 growth | 90.301 / 90.678 / 0.949 | 191.357 | 90.880 | 79.081 | 166.861 |
| CG 256 cycle | 130.694 / 141.564 / 7.747 | 293.128 | 211.213 | 81.935 | 287.058 |
| GC 128 base | 40.220 / 42.224 / 1.388 | 94.448 | 41.812 | 26.544 | 68.172 |
| GC 128 collision | 59.418 / 60.266 / 1.350 | 130.533 | 63.841 | 30.267 | 91.587 |
| GC 128 growth | 50.617 / 51.416 / 0.565 | 112.831 | 61.307 | 42.724 | 104.031 |
| GC 128 cycle | 72.835 / 77.205 / 3.399 | 164.410 | 75.529 | 47.964 | 123.493 |
| GC 256 base | 71.611 / 74.545 / 2.542 | 159.090 | 73.540 | 48.852 | 120.623 |
| GC 256 collision | 115.580 / 120.022 / 2.792 | 250.044 | 120.246 | 62.700 | 182.946 |
| GC 256 growth | 95.098 / 98.532 / 2.285 | 207.063 | 104.703 | 75.264 | 175.887 |
| GC 256 cycle | 137.787 / 137.896 / 0.233 | 285.792 | 137.540 | 80.276 | 214.194 |
| GCG 128 base | 51.823 / 56.586 / 2.912 | 123.171 | 52.532 | 44.108 | 96.640 |
| GCG 128 collision | 72.440 / 75.106 / 3.098 | 160.212 | 68.466 | 46.818 | 115.284 |
| GCG 128 growth | 77.769 / 81.679 / 2.506 | 173.358 | 81.052 | 82.723 | 160.447 |
| GCG 128 cycle | 96.815 / 98.209 / 2.801 | 206.419 | 95.723 | 74.532 | 170.255 |
| GCG 256 base | 91.491 / 93.900 / 2.717 | 197.800 | 93.350 | 78.661 | 172.011 |
| GCG 256 collision | 137.045 / 137.546 / 6.740 | 285.093 | 138.784 | 87.122 | 223.060 |
| GCG 256 growth | 149.028 / 154.129 / 3.807 | 318.257 | 157.754 | 144.389 | 299.054 |
| GCG 256 cycle | 174.234 / 181.811 / 5.420 | 373.622 | 180.385 | 174.675 | 355.060 |

## Evidence and limits

The [runner](candidate_io.py) and protocol were frozen at
`dce1d508e49c2d5cdfb7b1189fbcd3604043d1ed`. The CUDA-required study
suite passed 595 tests with zero skips, including a four-live-slot
fixture where only the second pair merges. The host RTX 5060 ran
on cuda:0 with driver 620.85.02, CUDA Toolkit 12.9, Warp 1.11.1,
Python 3.12.12, NumPy 2.3.4 and the 0.5.0 checkout. The environment's
installed distribution metadata still says 0.2.14. The source check
confirmed imports from this checkout. Fast math was off and floating
point fusion enabled.

Availability took 91.923 s across 19 samples. All four heavy slots
were free at admission. Only this job was observed in the heavy slots
during measurement. No competing compute process was sampled. Sampling
cannot guarantee exclusivity. The 37.584 s from heavy request through
cleanup included 0.044 s admission, 3.264 s control, 0.141 s warmup,
17.241 s matrix and 16.895 s remaining work including startup, resource
checks between calls and teardown. Peak host RSS was 661,320 KiB and
the Warp pool peaked at 4,839,432 bytes. Sampled free device memory
stayed at or above 8,015,773,696 bytes.

Offline checks verified all 218 archive hashes (410,791,536 bytes),
regenerated tickets, reconstructed surviving slots and core identities,
checked phase budgets and scheduled stage lengths, and reproduced every
limit and check. The 19,368 measured path executions include shared
streams across variants. Survivor counts were 10,176 / 8,364 / 812 / 16
at one through four, respectively. No replacement, refit, held-out
draw, scoring or overnight work occurred. The allocation is closed.

The private timing ledger SHA-256 is
`75055ff29912769fb313ce0b076c42614456c2c8a616e6735b9bdfa06728364c`.
The sorted checksum lists for the ledger and archives have SHA-256
`3dca7e1f7bd2a533088140a112fb87c3556a18a8df3fe0d14cf97c1190afaae6`
for CUDA and
`6db80f7e5a89ada54d8fea448b5051f3127ee090f3f6aaca54380b55d337cd81`
for offline copies.
