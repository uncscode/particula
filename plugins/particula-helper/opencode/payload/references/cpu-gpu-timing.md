# Choose a backend for a research simulation

When the researcher leaves the backend open, use a supported local CUDA GPU
if it shortens the research run. Reuse a timing from the same hardware,
processes, box shape and output schedule when available. For a small one-off
job, the cost of profiling can exceed the time saved. For a sweep or a long
trajectory, a short matched comparison can pay for itself many times over.

## Where to try CUDA first

These starting points come from a GeForce RTX 5060 and Ryzen AI 9 HX 370.
Each trial advanced one 0.01 s step, including setup and the final snapshot.
Water condensation used four substeps. CPU condensation ran in NumPy, and
the Brownian collision runs used Warp CPU with the same sampler as CUDA.
The speedup is minimum complete CPU time divided by minimum complete GPU time.

| Research workload | Observed result | Starting choice on similar hardware |
| --- | --- | --- |
| Condensation in one box | CPU won at 1,024 and 4,096 particles. At 16,384 the times were effectively equal. At 65,536 CUDA was 2.0× faster. | Start small one-off runs on CPU. Try CUDA first for large boxes and time the actual trajectory near the crossover. |
| Condensation across independent boxes of 1,024 | CPU won for one box. CUDA was 1.84× faster at 8 boxes and 18.6× faster at 512. | Try batching independent parcels on CUDA from around the 8-box measured case. |
| Brownian coagulation, alone or after condensation | Even at the smallest tested single box (1,024), CUDA was 2.0× faster for coagulation and about 1.2× for both. At 16,384 the speedups were 19.7× and 18.4×. | Try CUDA early for collision-heavy work. At 512 independent boxes of 1,024, the measured gains were 27.7× and 22.9× respectively. |

Treat these sizes as measured landmarks. Below 1,024 the campaign gives no
collision crossover. Keep physical boxes intact: particles in different boxes
cannot collide or compete for the same box's vapor. Independent ensemble
members can be batched if the selected processes and forcing support it.
For other processes, layouts or hardware, use timings for that configuration.
[Single-box measurements](https://uncscode.github.io/particula/studies/benchmarks/prepared-scaling/single-box/) · [Multiple-box measurements](https://uncscode.github.io/particula/studies/benchmarks/prepared-scaling/multiple-boxes/)

## Make the local decision

1. Honor a requested backend. Otherwise check that the selected interpreter
   exposes a CUDA device, the installed version supports the entire process
   sequence, and the working set fits available VRAM with headroom.
2. For a representative case, match the physical initial state, process order,
   precision, seeds or sampling law, steps and output cadence. Check relevant
   inventories and observables against the CPU reference; for stochastic
   comparisons use tolerances appropriate to the sampler.
3. Warm each backend, then time equal numbers of fresh, identical runs (three
   is a useful starting point). Synchronize CUDA before starting and stopping
   the timer. Rank by the minimum complete elapsed time; keep the median and
   mean to judge a close result. For a resident trajectory, prepare once and
   time a representative sequence with its actual uploads and snapshots.
   Charging setup every step or timing only a kernel can reverse the choice.
4. Use the faster validated backend for the remaining cases with that shape.
   If timings are effectively tied, retain the existing backend. Record the
   devices, versions, box count, particles per box, timed steps, and both
   minima so the next research run can reuse the decision. The GPU work-split
   tuner can then compare execution settings at fixed physics and shape.

The [profiling walkthrough](https://uncscode.github.io/particula/guide/gpu/prepared/#profile-and-plot-timings-on-your-own-machine)
and [downloadable scripts and timing trials](https://uncscode.github.io/particula/study-data/prepared-scaling/particle-scaling.zip)
include plotting and bounded Linux CUDA sweeps. A 90% VRAM sweep measures
capacity; a backend choice only needs representative production sizes.
