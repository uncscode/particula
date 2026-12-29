# Measured cost and accuracy of prepared simulations

The timing and reference checks below come from the same RTX 5060 campaign. Each result retains its workload, synchronization boundary and machine context.

To repeat the original comparison, use the [pinned campaign commands](qualification.md#reproduce-the-campaign).
To measure the current code on your hardware, follow the
[CPU and GPU profiling walkthrough](../../../guide/gpu/prepared.md#profile-and-plot-timings-on-your-own-machine).

## Machine and executable provenance

- NVIDIA GeForce RTX 5060, 8,151 MiB reported device memory, architecture `sm_120`.
- NVIDIA driver 615.78.08; Warp 1.11.1 built with CUDA toolkit 12.9, reporting
  CUDA driver compatibility 13.4.
- Python 3.12.12; AMD Ryzen AI 9 HX 370 CPU.
- CUDA target `cuda:0`, float64 scientific state. Warp CPU is separately
  parameterized regression evidence and is never reported as GPU performance.
- Campaign executable revision [`464738b14`](https://github.com/uncscode/particula/tree/464738b147526193709ba206e51c9b946d375494).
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
These ratios describe the measured implementations and workloads. The
downloadable report keeps the plotted median and minimum–maximum spread.

For one Brownian step in one box of 16,384 particles, the RTX 5060
[resident medians](https://github.com/uncscode/particula/blob/255fa651f912a6ce9a64a8e807a5aa20d43e85bd/docs/data/gpu/rtx5060.json#L1401-L1450)
were 161.555709 s for legacy CUDA and 0.137832 s for prepared CUDA.
Their ratio (about **1,172×**) compares two GPU implementations at
`464738b14`. The legacy selector ran once for the full step. Prepared CUDA
parallelized particle property calculations and the search for the highest
pair collision rate. Both modes selected collision pairs sequentially within
each box. The [later substep replay method](qualification.md#brownian-substep-replay)
has no timing result in this campaign.

All four CUDA modes produced the same final aerosol state hash. Pair work
remained quadratic. The complete legacy case took 1,620.8 s, including three
warmups and seven samples, within its forty-minute allowance.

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

The [timing samples and per-kernel profiles (ZIP)](../../../../website/public/study-data/prepared-scaling/particle-scaling.zip)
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

## Coagulation alone and with condensation

On the RTX 5060, the best pair-search width depended on particle capacity.
For one box of 4,096 slots, widening the lane cap from 4,096 to 16,384 cut
minimum elapsed time by **20% for Brownian coagulation** and **14% for
condensation followed by coagulation**. At 256 slots the 4,096-lane cap already
covered all available work groups. The two settings control different
operations. Coagulation splits the search for the largest collision rate
among lanes, then combines the partial maxima. Condensation can sum vapor
transfers serially or in chunks. The graph compares both choices at 2,048
slots per box, keeping the number of physical boxes fixed within each panel.

![At 2,048 slots per box, 16,384 pair-search lanes gave the shortest runs with one and four boxes. Coupled runs were faster with chunked condensation.](../../../images/gpu/coagulation-work-splits-1830.png)

Each table row compares the **historical baseline** (4,096-lane cap with automatic
condensation) with the **fastest measured combination**. Times are
milliseconds for the complete simulation. The minimum, median and mean in the
last three columns describe the same winning candidate’s 32 runs. A typical
or average run can take appreciably longer than its minimum.

| Workload | Boxes × slots/box | Winning lane cap | Condensation | Baseline min (ms) | Tuned min (ms) | Tuned median (ms) | Tuned mean (ms) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Coagulation | 1 × 256 | 4,096 | — | 4.55 | 4.55 | 5.02 | 5.50 |
| Coupled | 1 × 256 | 4,096 | serial | 18.20 | 18.20 | 20.02 | 32.35 |
| Coagulation | 1 × 512 | 4,096 | — | 6.32 | 6.32 | 7.00 | 8.13 |
| Coupled | 1 × 512 | 4,096 | serial | 27.89 | 27.09 | 28.98 | 43.63 |
| Coagulation | 1 × 2,048 | 16,384 | — | 24.02 | 23.14 | 25.11 | 34.70 |
| Coupled | 1 × 2,048 | 16,384 | chunked | 46.51 | 45.63 | 50.63 | 71.11 |
| Coagulation | 1 × 4,096 | 16,384 | — | 71.18 | 57.06 | 58.06 | 73.20 |
| Coupled | 1 × 4,096 | 16,384 | chunked | 95.10 | 81.66 | 101.61 | 118.25 |
| Coagulation | 4 × 1,024 | 4,096 | — | 17.33 | 17.33 | 18.70 | 25.95 |
| Coupled | 4 × 1,024 | 4,096 | chunked | 41.17 | 41.17 | 50.24 | 63.99 |
| Coagulation | 4 × 2,048 | 16,384 | — | 48.40 | 43.07 | 46.29 | 65.27 |
| Coupled | 4 × 2,048 | 16,384 | chunked | 75.22 | 69.56 | 70.33 | 80.85 |

These measurements informed the prepared CUDA default for fixed-step
Brownian runs. For one through four boxes, preparation selects 16,384 lanes
from 2,048 slots per box upward. The 4,096-lane cap was faster at the smaller
1 × 512 and 4 × 1,024 shapes. A follow-up on the same RTX 5060 compared just these two caps for Brownian
coagulation, with one warm-up and eight measured eight-step runs per cap.
At 2,048 slots per box, widening the cap reduced the minimum from 35.41 to
29.80 ms for two boxes and from 36.98 to 36.26 ms for three. For one box of
8,192 slots, the minimum fell from 229.62 to 176.77 ms. For larger capacities
or different GPUs, use the tuner to check the production workload.

### Workload and timing boundaries

The initial water population had a median radius of 140 nm, geometric standard
deviation 1.42 and radius limits of 40–500 nm. Each slot initially represented
one droplet. Box volumes set the number density to 5 × 10¹⁴ m⁻³. The coupled
case used closed water vapor at 298.15 K, 101,325 Pa and initial saturation
ratio 1.018. The accommodation coefficient of 0.001 was chosen to exercise
both vapor exchange and collisions over this short benchmark. Each run advanced
eight 0.01 s steps, with condensation first in every coupled step.

Each measurement included preparing a fresh simulation, recording a CUDA
graph, advancing all eight steps, downloading the final state and closing the
simulation. Each distinct configuration had one warm-up and 32 measured trials,
shuffled within each round with seed 1828. All simulations used root seed 41.
The timer synchronized the device at both boundaries. Output validation ran
outside the timed interval. Workloads with different step counts can have a
different balance between setup and advance costs.

Every reference box had accepted collisions, and every coupled box exchanged
vapor. Across the trials, per-slot populations and charges matched the default
GPU reference exactly. Coagulation-only masses matched exactly. Coupled masses
and gas concentrations agreed at relative tolerance 2 × 10⁻¹². The largest
relative closed-box water residual was 2.22 × 10⁻¹⁶. These checks establish
schedule equivalence for the measured inputs and seed.

The [archived samples and reference diagnostics (ZIP)](../../../../website/public/study-data/prepared-scaling/particle-scaling.zip)
include all candidate timings, actual lane counts, collision counts, vapor
changes and software versions. The recorded source hash matches the library
and benchmark at commit `dfff0cb080`. To repeat the sweep and draw the graph
from the resulting data, run these commands from the repository root. To tune a
different simulation, see the [prepared simulation guide](../../../guide/gpu/prepared.md#tune-coagulation-alone-or-with-condensation).

```bash
OPENBLAS_NUM_THREADS=1 python -m scripts.gpu_studies.coagulation_work_splits \
  --device cuda:0 --repetitions 32 --output my-work-splits.json
python -m scripts.gpu_studies.coagulation_work_split_figure --input my-work-splits.json
```

## Maximum extent of scaling

This campaign varies the number of initially occupied particle slots while
holding the physical timestep at 0.01 s. Each box starts with the same
lognormal water distribution (140 nm median radius, unit multiplicity) and
number concentration of 5 × 10¹⁴ m⁻³. The coupled case executes condensation
then Brownian coagulation. Condensation uses four substeps, accommodation
0.001 and chunked summation on the GPU. The collision-rate search uses a cap
of 16,384 lanes per box. Simulation seed 41 and the same physical inputs
apply at each matched CPU/GPU size. Holding the work split fixed makes
particle count the independent variable. Use the tuner above to rank splits
for a particular production shape.

For each size, a fresh process makes one warm-up and three measured runs.
Each point on the timing plots shows the fastest wall-clock time for one
complete run advancing **0.01 s of simulated time**. The plotted minima
ranged from about 3 ms to 9.48 s across both layouts. Each run rebuilds the aerosol.
**Complete time** includes host setup,
preparation, graph capture on CUDA, advance, snapshot and close. **Advance
time** includes the synchronized execution of the prepared graph on CUDA.
Native NumPy executes condensation with four matching substeps. The collision
comparisons use Warp CPU with the same sampler and process order as CUDA.
The report retains the minimum, median, mean and individual samples for both
timers. Resource monitoring includes preparation and validation. The timing
samples exclude the final inventory checks. Board occupancy includes Warp
allocations, driver reservations and other GPU users. We divided the
difference between physical board capacity (8,151 MiB) and CUDA-reported
free memory by that capacity. The monitor samples every 50 ms and while the
final simulation is live, so a briefer peak can fall between readings.

### Batching independent boxes

Adding independent boxes of 1,024 particles keeps the collision search per
box fixed. All three workloads reached 89–90% observed board occupancy on the
RTX 5060. The [multiple-box analysis](multiple-boxes.md) shows how the timing,
memory use and CPU/GPU speedup change with the number of boxes.

### Growing the particle population in one box

In one physical box all particles can collide with each other. At 65,536
particles, one GPU coagulation step took 1.251 s in a single box and 24.0 ms
in 64 independent boxes. Condensation took 15.2 ms and 17.3 ms at the same
two shapes. The [single-box analysis](single-box.md) explains why the collision
workloads reached their time budgets with roughly 8% of board memory occupied.

Across the four reported sweeps, 15.4 minutes of
benchmark wall time included warm-ups, fresh process startup and time-limited
attempts. Every completed case passed its finite, nonnegative inventory and
closed-water checks. The largest relative water residual was
6.66e-16.

### Reproduce the measurements

On a Linux CUDA workstation, run the following from the Particula checkout.
The broad batched report used `5658830cb6`. The upper-range and single-box
reports used `9b93b90750`, which adds a larger margin for extrapolated
allocations and stops after a warm-up that exceeds the target. The current
sweep uses this tighter admission rule. For a shorter test, lower
`--seconds` or supply `--cpu-max-particles`. Plotting reads the saved trials
and does not repeat the simulations.

```bash
mkdir -p profile-results
python -m scripts.gpu_studies.maximum_extent --seconds 540 --point-seconds 55 \
  --output profile-results/extent-boxes.json
python -m scripts.gpu_studies.maximum_extent --workloads condensation coupled \
  --start-boxes 8192 --cpu-max-particles 0 --seconds 300 --point-seconds 95 \
  --output profile-results/extent-upper.json
python -m scripts.gpu_studies.maximum_extent --layout slots --growth 4 \
  --seconds 210 --point-seconds 18 --output profile-results/extent-slots.json
python -m scripts.gpu_studies.maximum_extent --layout slots --workloads condensation \
  --slots-per-box 8388608 --cpu-max-particles 0 --seconds 120 --point-seconds 65 \
  --output profile-results/extent-single-upper.json
python -m scripts.gpu_studies.extent_figure --input profile-results/extent-boxes.json \
  profile-results/extent-upper.json --output profile-results/boxes.png
python -m scripts.gpu_studies.extent_figure --input profile-results/extent-slots.json \
  profile-results/extent-single-upper.json --output profile-results/slots.png
```

The [downloadable scripts and six timing reports (ZIP)](../../../../website/public/study-data/prepared-scaling/particle-scaling.zip)
include the plotting routine, profiler and instructions for running both layouts.
The [profiling guide](../../../guide/gpu/prepared.md#scale-particle-count-toward-the-gpu-memory-limit)
explains how to change the workload and time budget.
