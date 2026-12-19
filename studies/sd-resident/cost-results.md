# Cold and warm costs for eight dry boxes

**Starting from a fresh process, the first eight boxes took 2.783 s
on NumPy and 14.017 s on resident CUDA** at weight one and 32 passes.
This was a single pair, NumPy first. Warp started with an empty cache
and reported 11.202 s loading and compiling the resident module.
The first CUDA warm-up in the next process took 6.563 s, including
5.605 s for a module load that Warp marked as cached.

The [launcher](cost.sh) pointed Python at an empty private bytecode
cache (`PYTHONPYCACHEPREFIX`). Both cold processes ran with `-B`,
which prevented cache writes. Both timings therefore include compiling
imported Python source. We did not isolate that cost.

The CUDA driver disk cache was disabled throughout
(`CUDA_CACHE_DISABLE=1`). The second CUDA process reused Warp's cache.
With these driver and toolkit versions, Warp defaults to PTX, which
the driver compiles for the GPU. We did not time that step separately
or measure startup with normal Python and CUDA caching.
After Warp printed its startup banner, the [runtime setup](../sd-g6/time_paths.py)
disabled Warp's device memory pool in both CUDA processes. All CUDA
timings include batch allocation and closure with this setting. The
PCG64 random word pools kept their default sizes.

**After warm-up, CUDA took less wall time in all 24 measured pairs.**
Each pair ran the same eight fresh IDs to 40 s and returned the same
results at 20 and 40 s. Each setting has four pairs, two starting with
each backend. Values are medians [minimum, maximum] for the entire
eight-box workload. The last column summarizes the four individual
ratios within a row.

| Weight | Passes | NumPy (ms) | Resident CUDA (ms) | NumPy time / CUDA time |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 970.18 [906.51, 988.12] | 83.42 [80.44, 135.90] | 11.63 [6.67, 12.28] |
| 1 | 64 | 1862.23 [1809.18, 1939.31] | 138.13 [134.05, 200.64] | 13.70 [9.02, 14.01] |
| 2 | 32 | 548.49 [531.84, 612.11] | 47.53 [47.38, 49.70] | 11.56 [11.19, 12.32] |
| 2 | 64 | 1074.40 [1059.97, 1165.40] | 84.76 [83.74, 199.04] | 12.63 [5.86, 12.75] |
| 4 | 32 | 343.49 [334.71, 354.40] | 28.74 [28.31, 29.33] | 11.97 [11.55, 12.33] |
| 4 | 64 | 653.02 [635.57, 671.27] | 49.32 [48.95, 50.01] | 13.19 [12.98, 13.54] |

Just before launch, three of four heavy job slots were occupied.
The GPU showed 0% utilization and no active compute processes at that
check. We did not control load, clocks or temperature during the run.
In the [measurements](costs.csv), round 4 was the slowest for NumPy
in five of six settings and among the two slowest for CUDA in all six.
At weight two and 64 passes that round took 199.04 ms on CUDA, over
twice the median, and gave the smallest time ratio (5.86). At weight
one, CUDA took longest in round 5 for 32 passes and round 3 for 64.
The data cannot identify the cause. Four pairs per setting give little
information about tail latency. Within each setting, backend order
switched with round direction, so the two effects cannot be separated.

Comparisons include fresh state, native owner checks, transfers,
both snapshots, synchronization, event counts,
RNG states and common host reductions under the [protocol](cost.md).
NumPy ran one box at a time. CUDA ran one batch in two segments. This
comparison cannot separate batching, implementation and hardware effects.

## What matched

All 31 pairs completed once, including startup and six warm-ups. No
failures, retries or exclusions occurred. On 248 distinct IDs, the 496
paired observations matched on ordered state bytes, cumulative events,
member loss and all 14,880 host-reduced values. Full reconstructed
PCG64 states matched NumPy at both clocks, with pending half-words on
129 paths at 20 s and 120 at 40 s. The maximum measured relative
inventory drift and maximum absolute status differences were zero at
fp64 precision. Boundary checks cannot see every intermediate pairing
or threshold decision. The [earlier paired check](paired-results.md)
used other streams and a separate NumPy pass audit.

Counting each of the 192 measured warm paths once, cumulative events
and members lost were 201,108 and 316,616 at 20 s, then 354,477 and
527,009 at 40 s. One event can remove multiple represented members.

## Sampling precision and bias

The table gives descriptive standard errors of mean particle number
in members per box, using 32 measured warm IDs per setting. Observations
at the two times share paths. The backends share both inputs and outputs.
Neither doubles the sample size.

| Weight | Passes | SE at 20 s | SE at 40 s |
| ---: | ---: | ---: | ---: |
| 1 | 32 | 5.49 | 5.26 |
| 1 | 64 | 5.82 | 7.21 |
| 2 | 32 | 7.69 | 6.26 |
| 2 | 64 | 6.80 | 7.71 |
| 4 | 32 | 10.99 | 10.97 |
| 4 | 64 | 10.67 | 8.96 |

The [independent finite-box comparison](results.md) scored CUDA means
on different IDs. All 360 simultaneous intervals met their limits,
yet at 40 s all six particle-number intervals lay below zero, with
estimated shortfalls of 11.99 to 23.35 members per box. The standard
errors above estimate the sampling uncertainty of each setting's mean.
They do not measure or explain the bias against the reference. We have
no independent NumPy mean score. The time ratios apply only to matched
outputs within each tested setting. They cannot establish cost at
equal absolute accuracy, justify a different tolerance or choose a
backend, weight or schedule for general use.

## Resources

At the end of each cold measurement, Linux reported process maximum
RSS of 119,348 KiB for NumPy and 746,328 KiB for CUDA. The shared
process reached 719,060 KiB. The warm readings include earlier work
and cannot isolate either backend. Device peak memory was unmeasured.

| Weight | Passes | Requested device array bytes | Host raw pool bytes |
| ---: | ---: | ---: | ---: |
| 1 | 32 | 44481960 | 34078720 |
| 1 | 64 | 78560680 | 68157440 |
| 2 | 32 | 22986152 | 17301504 |
| 2 | 64 | 40287656 | 34603008 |
| 4 | 32 | 12238248 | 8912896 |
| 4 | 64 | 21151144 | 17825792 |

The resident status repeats the batch's requested device array size
on each box. Count it once, excluding allocator and runtime overhead.
The host pool payload is eight boxes × eight bytes × passes ×
(2 × slots + 256), where slots = 8192 / weight.

## Reproduce and inspect

The [runner](dry_cost.py), [launcher](cost.sh) and [protocol](cost.md)
were committed at `a07980a12026d38ee99f252e5f6ed2e8c5e7cddb` before
measurement on base `c3830f69753dd3a70e808ae533ed34ba98819f6d`.
The package tree was `0c72e5114e1800bd8ff2e5e6800774ab1f33205b`.
The Linux host used a Ryzen AI 9 HX 370, GeForce RTX 5060 (sm_120,
cuda:0), CPython 3.12.12, NumPy 2.3.4, Particula 0.5.0, Warp 1.11.1,
CUDA toolkit 12.9 and driver API 13.5. The launcher recorded 59 s
including admission, startup, audits and output.

To recalculate from [costs.csv](costs.csv), keep round 0 for cold
and round 1 for warm-up. Group rounds 2–5 by weight and passes.
`start_id` begins eight consecutive IDs. `first` identifies the
backend run first. Divide each time in ns by 10⁶ for ms. Divide
`numpy_ns` by `cuda_ns` before taking the median and range.
For each clock, sum its four `loss` entries to get L
and the corresponding `loss_sq` values to get Q, the sum of squared
per-box losses. Since number is 8192 minus loss, its standard error
is √((Q − L²/32) / (31 × 32)).

The local manifest covering the audit, timing records, raw arrays
and CSV had SHA-256
`97f5aa885c6928f393c6e27ddb4605eb73e9267085b32fb3176382c19f6aaf90`.
The published CSV had SHA-256
`e712e00e824ddac6f749b72c63c572ee8387bbc8ef728fb454694516853a9a9e`.
On replay check the schedule, work and agreement gates. Times, RSS
and digests incorporating measurements will vary.
