# CARMA ran faster for two estimates of collected water

For the same two mean gains, the statistical GPU calculation took 10.9 times as long as the fastest qualifying CARMA pair. At closely matched errors it took 6.0 times as long. These ratios measure the cost of getting two answers on this workstation. CARMA resolved an evolving vertical column. Particula sampled many individual paths through a prescribed cloud.

## The fastest coarse run missed the target by 116%

We specified the [timing test](../../../../website/public/study-data/zhu-drizzle/replay.zip) before measuring runtimes. Both release means had to lie within 3% of 23.687 and 47.374 mg/m², the geometric single-collector limits for a start inside and above. We used the largest absolute percentage difference of the two means. This screen describes the observed estimates. It does not bound the error in an unknown population mean.

Compare the two middle CARMA rows. A shorter step nearly doubled the runtime but brought the largest error close to Particula’s. The smallest grid spacing cost more and did less well on this measure.

| Calculation | Best (s) | Median (s) | Range (s) | Largest error |
|---|---:|---:|---:|---:|
| CARMA 100 m, 600 s | 0.0038 | 0.0044 | 0.0038–0.0045 | 115.69% |
| CARMA 12.5 m, 15 s | 0.325 | 0.374 | 0.325–0.425 | 2.52% |
| CARMA 12.5 m, 7.5 s | 0.592 | 0.654 | 0.592–0.669 | 0.47% |
| CARMA 6.25 m, 7.5 s | 1.110 | 1.223 | 1.110–1.403 | 1.49% |
| Particula, 1,024 paths | 3.558 | 3.947 | 3.558–5.782 | 0.44% |

*Five trials after warm-up. Each CARMA time sums two one-hour columns.
One Particula batch estimates both releases.*

To check the comparison, open `timing/results/trials.csv` in the
[timing tables](../../../../website/public/study-data/zhu-drizzle/figure-data.zip).
Exclude the warm-up (`rep = 0`) and keep the CARMA cases ending in
`3600` alongside `Particula`. The rows ending in `720` stop early.
For `CARMA 12.5/15 3600`, the inside gain of 23.0908 mg/m² falls about
2.52% short of its target. The above gain of 47.5349 mg/m² is only
0.34% high. The larger miss sets `max_error_pct`, so the pair qualifies.

Take the smallest `total_s` for each qualifying case. Dividing the GPU
time by the CPU time gives 3.558 / 0.325 ≈ 10.9 for the fastest pair
and 3.558 / 0.592 ≈ 6.0 for the pair with similar errors. The
`best_s_ratio` column in `timing/results/timing.csv` divides in the
opposite direction. Its 0.091 means the fastest qualifying CARMA pair
took about 9% of the Particula time.

The paper’s separate settling test did not provide these timings. We used [our controlled collision setup](methods.md) with 19 CARMA bins, zero wind and fixed geometric cross sections. Particula started every call at 50 µm radius. A collector could grow during that call. Its mass gain counted even when we reset its radius. Unlike the native CARMA runs on the [main page](index.md), the controlled runs held fall speeds and the collision kernel fixed in CARMA. They can still change the number of collectors through allocation of collision products to bins.

## The extra simulation time in CARMA increased its cost

The last possible geometric encounter is at 200 m divided by 0.285 m/s, about 702 s. Particula stops at the end of contact. CARMA keeps moving the particles. Stopping the 12.5 m, 15 s pair at 720 s reduced its best time from 0.325 to 0.073 s. The gains at 720 s were 23.09 and 47.43 mg/m², compared with 23.09 and 47.53 at an hour. The small change is consistent with residual numerical overlap. The shorter run cannot supply a full hour of column evolution.

## Setup and host checks explain only part of the elapsed time

The median initialization times were 0.737 s for the GPU batch and 0.019 s for the fastest qualifying CARMA pair. The median times in their update loops were 3.158 and 0.356 s respectively. We computed medians separately, so they need not add to the median total.

In a follow-up we reset the cohorts with device copies and inspected the final state instead of reading masses and counts after every call. All 1,024,000 capture counts matched the original history. In five alternating pairs the median fell from 5.75 to 5.73 s. The workstation was shared and slower during this comparison. That difference provides little evidence that per-step host inspections explain the overall gap.

## Reproduce the timings

We used an AMD Ryzen AI 9 HX 370 with one CPU thread for CARMA, GNU Fortran 16.2.1 at `-O3` without fast math, and an NVIDIA GeForce RTX 5060 on `cuda:0` with Warp 1.11.1. The statistical driver uses Python and CUDA together. Each trial initializes new model state. Order alternates across repetitions. The clock includes initialization, transfer, integration, runtime checks and calculation of the two gains. It excludes process startup, imports, compilation, CUDA context creation and output files. The drivers use monotonic wall clocks with device synchronization at the GPU boundaries.

The benchmark selected `sampler="full_pairs"` and the `sedimentation_sp2016` collision mechanism. It inherited `algorithm_mode="optimized"` from the [Particula solver at the tested revision](https://github.com/uncscode/particula/blob/8b1b9dfdd46348a1e9b5161d1df0f34d590825d1/particula/gpu/statistical_coagulation.py#L265-L288). This setting controls how the solver evaluates collision rates. Both versions of the host checks used that same mode. We did not time `algorithm_mode="reference"`, so the comparison cannot tell us how much time the optimized mode saved.

The [tables](../../../../website/public/study-data/zhu-drizzle/figure-data.zip) include all timings in seconds. In `timing/results/trials.csv`, case labels give grid spacing in meters, timestep and duration in seconds. Replicate zero is the warm-up. The separate `lean.csv` has unpaired runs. Use `alternate.csv` for the paired diagnostic. Timings repeat the same keys to hold work fixed. They give no independent estimate of sampling uncertainty. These runs do not measure acceleration of the same algorithm across devices or throughput for many atmospheric columns.

Follow the [replay instructions](methods.md) and run `bash reproduce.sh timing` from the extracted archive.
