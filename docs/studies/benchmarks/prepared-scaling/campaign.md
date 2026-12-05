# Measured cost and accuracy of prepared simulations

The timing and reference checks below come from the same RTX 5060 campaign. Each result retains its workload, synchronization boundary and machine context.

## Machine and executable provenance

- NVIDIA GeForce RTX 5060, 8,151 MiB reported device memory, architecture `sm_120`.
- NVIDIA driver 615.78.08; Warp 1.11.1 built with CUDA toolkit 12.9, reporting
  CUDA driver compatibility 13.4.
- Python 3.12.12; AMD Ryzen AI 9 HX 370 CPU.
- CUDA target `cuda:0`, float64 scientific state. Warp CPU is separately
  parameterized regression evidence and is never reported as GPU performance.
- Campaign executable revision `464738b14`.
  The source digest covers library and study Python files; test and documentation
  edits are outside that digest. Each result retains its own revision, digest,
  input-state hash, hardware/runtime information and dirty-tree indicator.

The [downloadable scaling report](gpu_scaling_results.py)
contains only small point/line/bar series and displayed provenance text (about
34 kB). Full timing repetitions, validation diagnostics, raw histories, profiler
traces and subprocess logs remain local artifacts. Particle states and image
arrays are not included in downloadable data; rerun the scripts to regenerate
them.

## Measured cost of residency

These medians cover three timesteps on this machine. The NumPy and prepared
CUDA cases share physical inputs and pass the separate full-array parity check.
Fresh time includes preparation, work and download; resident time starts after
preparation. Compilation and context startup are warmed in both measurements.

| Workload | NumPy resident | Prepared CUDA resident | NumPy fresh | Prepared CUDA fresh |
| --- | ---: | ---: | ---: | ---: |
| One box, 1,048,576 particles, condensation + dilution | 2.197 s | 0.0672 s | 2.200 s | 0.777 s |
| 1,024 boxes × 1,024 particles, condensation + dilution | 6.982 s | 0.0698 s | 6.986 s | 0.160 s |
| One box, 1,048,576 particles, dilution | 0.0643 s | 0.000529 s | 0.0674 s | 0.686 s |

The one-box condensation case is about 33 times faster for resident work and
2.8 times faster for a fresh run. Pure dilution illustrates the opposite
end-to-end tradeoff: its very short device computation does not repay preparation
and transfer costs in this three-step run. Keeping state resident matters.
These ratios describe the current implementations and workloads, not universal
GPU speedups. The downloadable report keeps the plotted median and minimum–maximum spread.

For one Brownian step at 16,384 particles per box, the retained previous CUDA
implementation measured 161.556 s and prepared CUDA 0.1378 s (about 1,172 times
faster). All four CUDA modes produced the same final-state hash. This compares
two GPU implementations, not GPU against CPU, and retains quadratic pair work.
The complete old-code case took 1,620.8 s, including three warmups and seven
samples, within its forty-minute allowance.

Timing workloads use fixed coarse steps to stress execution and inventory
accounting. They establish cost and parity, not timestep-converged physical
predictions. The refined histories below provide separate scientific evidence.

## Scientific acceptance

- Particle scaling reaches 1,048,576 active particles in one box for
  condensation/dilution. Box scaling reaches 1,024 boxes of 1,024 slots.
- Brownian comparisons cover 128 through 16,384 particles per box. Pair work
  remains quadratic; bounded scratch is not a linear-complexity claim.
- Four-material/five-gas cases cover 25%, 75% and 100% active occupancy.
- Heterogeneous boxes vary temperature, pressure, volume, composition and gas.
  The forcing study records actual external vapor exchange before checking
  per-box/per-material inventories. Both histories require timestep refinement:
  6,000 steps of 1 microsecond versus 12,000 steps of 0.5 microsecond,
  preserving duration and forcing times; each particle's final total mass
  changes by less than 1% and each box's final water vapor by less than 0.1%.
  The separate illustrated runs measured maximum particle-mass changes of
  0.126% (heterogeneous boxes) and 0.084% (forcing), with per-box/material
  inventory relative errors below 4.1e-14.
- Sixteen stream seeds share one initial aerosol. Ensemble spread is not a
  confidence interval; each realization must conserve mass and charge and
  exhibit intended nonzero coagulation.
- The 1,572,864-active-particle lifecycle checks all five process families,
  independent process source/sink ledgers, detached snapshots, and exact
  captured/ordinary/checkpoint-resumed continuation.
- The longer cyclic chamber tutorial applies repeated unit-count source pulses
  and temperature/vapor schedules, then repeats its second half from a checkpoint.
  It omits weight-changing sinks to retain equal-count Brownian compatibility.
  It is a deliberately refreshed illustration, not a timestep-converged chamber
  prediction.

## Profiling findings and limits

Nsight Systems identified the previous million-slot condensation bottleneck:
serial finalized-transfer reduction accounted for about 79.6% of total traced
kernel time and candidate reduction for another 14.5%. Their combined cost was
about 10.91 seconds for one four-substep call. The implementation now uses
fixed-size chunk reductions for large arrays, retaining bounded rounded-transfer
correction and inventory checks. Reduction grouping changes floating-point
roundoff, so numerical and conservation tests accompany the optimization.

In the optimized trace, preparation's population validation consumed about
0.679 seconds and 96.8% of traced kernel time; stepping kernels together took
roughly 22 milliseconds. This identifies remaining setup cost. Trace timing is
not substituted for the independent repeated benchmark measurements.

Nsight Compute was attempted, but the driver rejected access to performance
counters with `ERR_NVGPUCTRPERM`. System security settings were not changed.
Hardware-counter occupancy/bandwidth evidence is therefore unavailable; Nsight
Systems timing and kernel attribution remain available. Runtime and timing
methodology follow the version-matched
[Warp runtime](https://nvidia.github.io/warp/v1.11/user_guide/runtime.html) and
[profiling documentation](https://nvidia.github.io/warp/v1.11/deep_dive/profiling.html).

## Condensation reduction crossover

In the closed water case from [issue #1828](https://github.com/uncscode/particula/issues/1828),
one box with 2,048 slots completed in **72.43 ms with chunked summation**
and **241.27 ms with serial summation** (3.33×). The RTX 5060 benefits from
parallel summation well before the historical 4,096-slot cutoff.

![Single-box condensation timings. Serial GPU summation is fastest at 32 slots. At 2,048 slots and above, chunked GPU summation has the lowest minimum. All 32 chunked trials at 2,048 slots finished before the fastest serial trial.](../../../images/gpu/condensation-reductions-1828.png)

The left panel compares the fastest of 32 complete runs at each measured
size. Both axes use logarithmic scales, so equal vertical distances represent
equal timing ratios. At 4,095 slots the old default chose serial summation
(471.88 ms). Adding one slot switched it to chunked summation (77.23 ms).
The revised default uses chunked summation at both sizes, taking 77.98 and
77.23 ms respectively.

The right panel holds the workload at 2,048 slots and sorts each mode’s trials
from fastest to slowest. Even the slowest chunked trial (163.5 ms) finished
before the fastest serial trial (241.3 ms). The minimum answers how quickly
this machine completed the workload. The median describes a typical trial,
and the slower runs pull the mean upward.

Each box held a truncated lognormal distribution of wet radii (40–500 nm,
140 nm median before truncation, geometric standard deviation 1.42).
Every stored particle began with unit multiplicity. Scaling the box volume
with slot count held initial number density at 10⁹ m⁻³. Heat-corrected water
condensation ran for 0.2 s at 298.15 K from 1.8% supersaturation, using 32
captured outer steps and 128 physical updates. Every trial rebuilt its inputs
and included preparation, capture, synchronized advancement, download, wet-size
calculation and cleanup. The comparison against 128 matched NumPy updates ran
outside the timer.

The table reports the **fastest of 32 complete trials** in milliseconds.
Each shape and mode received one warm-up. The two modes ran in seeded random
order within each round on one RTX 5060 (driver 615.78.08, Ryzen AI 9 HX 370,
Warp 1.11.1, Python 3.12.12, NumPy 2.3.4). Previous and revised columns use
the measured mode selected by each policy on identical input. Rows where both
policies select the same mode share the same samples.

| Boxes | Slots/box | Previous → revised mode | Previous min (ms) | Revised min (ms) | Revised median (ms) | Revised mean (ms) |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 32 | serial → serial | 13.08 | 13.08 | 13.81 | 14.86 |
| 1 | 384 | serial → serial | 54.84 | 54.84 | 55.70 | 56.36 |
| 1 | 511 | serial → serial | 69.37 | 69.37 | 69.99 | 70.06 |
| 1 | 512 | serial → chunked | 69.53 | 68.34 | 70.20 | 84.08 |
| 1 | 513 | serial → chunked | 69.94 | 69.11 | 72.07 | 82.15 |
| 1 | 2,048 | serial → chunked | 241.27 | 72.43 | 73.12 | 85.29 |
| 1 | 4,095 | serial → chunked | 471.88 | 77.98 | 81.16 | 99.89 |
| 1 | 4,096 | chunked → chunked | 77.23 | 77.23 | 82.38 | 92.42 |
| 1 | 16,384 | chunked → chunked | 108.30 | 108.30 | 110.07 | 120.83 |
| 8 | 513 | serial → serial | 79.05 | 79.05 | 79.73 | 86.26 |
| 8 | 639 | serial → serial | 96.25 | 96.25 | 103.71 | 130.87 |
| 8 | 640 | serial → chunked | 86.20 | 71.89 | 72.59 | 79.85 |
| 8 | 641 | serial → chunked | 96.47 | 84.20 | 88.02 | 99.01 |
| 8 | 2,048 | serial → chunked | 261.91 | 82.47 | 87.63 | 106.51 |

Near 512 slots the two minima were within 2% for a single box. With eight
boxes, neighboring slot counts gave different results. Serial won at 513 slots per box, while chunking
won at 639, 640 and 641. The 640-slot batched cutoff is a conservative
choice. It leaves some speed available just below the cutoff. For one gas
lane the revised default uses 512 slots for one box and 640 slots for two
through eight boxes. Other shapes retain the 4,096-slot rule pending
measurements. Use the [fixed-workload tuner](../../../guide/gpu/prepared.md#tune-condensation-for-a-fixed-workload)
to measure the two modes on another device or simulation.

Across these trials, the maximum absolute CPU/CUDA wet-diameter discrepancy
was **1.13e-14 µm** and the largest relative closed-box water residual
was **8.88e-16**. Every run checked per-slot wet diameters and populations, gas
concentration, the wet-size count fraction, and per-box water balance.

The matched native NumPy runs showed a smoother size dependence on this CPU.
Minimum complete times at 511, 512 and 513 slots were 82.04, 83.88 and
83.59 ms. At 4,095 and 4,096 slots they were 129.10 and 132.05 ms.
At 2,048 slots the CPU took 105.71 ms, between the two GPU modes. The CPU
samples use the same single-box construction, 128 matched updates and final
observations. Each call to `run(slots, 1, "cpu", "cpu")` was measured with
`timeit.Timer.timeit(number=1)`. The eight sizes ran in shuffled order
(seed 1828) for one warm-up and 32 measured rounds. These observations
support a substantial fixed cost plus growth with particle count for this case.

### Kernel profiles

Each entry below is the sum of kernel durations in milliseconds from a
separate Nsight Systems 2026.3.2 graph-node trace of the warmed 32-step
advance. Proposal sums include the chunk-finishing kernel. Reconciliation
includes all transfer sums, finishing kernels and corrections. The totals
also include transport and all other kernels in the advance.

| Boxes | Slots/box | Serial proposals | Serial reconciliation | Serial total | Chunked proposals | Chunked reconciliation | Chunked total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 511 | 26.7 | 32.4 | 67.2 | 11.0 | 42.6 | 59.9 |
| 1 | 512 | 24.4 | 29.9 | 61.7 | 10.8 | 42.1 | 59.2 |
| 1 | 513 | 24.5 | 30.0 | 61.9 | 10.9 | 42.5 | 59.7 |
| 1 | 2,048 | 97.4 | 119.0 | 232.7 | 11.4 | 44.8 | 62.5 |
| 1 | 16,384 | 820.0 | 1094.7 | 2028.3 | 31.9 | 141.1 | 199.9 |
| 8 | 639 | 37.9 | 41.1 | 87.2 | 14.9 | 52.0 | 73.7 |
| 8 | 640 | 31.1 | 38.2 | 77.6 | 11.5 | 43.9 | 61.9 |
| 8 | 641 | 58.2 | 116.1 | 182.5 | 14.8 | 51.7 | 73.4 |

The [timing samples and per-kernel profiles](https://github.com/uncscode/particula/blob/main/docs/data/gpu/condensation-reductions-1828.json)
record the measurements, sample counts and CPU comparisons. The worktree
started at `774da88de9`. Run the following from the checkout with a CUDA-enabled
Python environment to reproduce the two timing sweeps and one isolated trace.
Replace the box count, slot count and mode to reproduce the other profiles.
To redraw the figure from the saved trials, run
`python -m scripts.gpu_studies.condensation_reduction_figure` from the checkout.

```bash
export OPENBLAS_NUM_THREADS=1
python -m scripts.gpu_studies.condensation_reductions --boxes 1 8 \
  --slots 32 384 511 512 513 640 2048 4095 4096 16384 --output timings.json
python -m scripts.gpu_studies.condensation_reductions --boxes 2 8 \
  --slots 639 641 --output neighbors.json
nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
  --output=water-2048-chunked python -m scripts.gpu_studies.condensation_reductions \
  --boxes 1 --slots 2048 --trace chunked
nsys stats --report cuda_gpu_kern_sum water-2048-chunked.sqlite
```
