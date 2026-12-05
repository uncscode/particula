# CPU and GPU scaling across independent aerosol boxes

Batching independent boxes let all three workloads approach 90% GPU memory
occupancy. On a GeForce RTX 5060 with 8,151 MiB of board memory, the largest
completed cases below that target held 55.25 million particles for condensation,
30.19 million for Brownian coagulation, and 22.22 million for the two processes
together. The work assigned to each box stayed fixed as the batch grew.

## Batching independent boxes

Each box starts with 1,024 occupied particle slots at 5 × 10¹⁴ m⁻³. Adding a
box adds another aerosol population with its own vapor and collision partners.
The sweep measures condensation, coagulation, and condensation followed by
coagulation over one 0.01 s simulation step. The GPU work split stays fixed
and condensation uses four substeps.

![Batched scaling. Complete wall time and board occupancy increase with the number of boxes. At 524,288 particles the GPU speedup over the CPU ranges from 18.6× to 27.7×.](../../../images/gpu/extent-boxes.png)

The time panel shows the fastest of three complete runs after a warm-up. It
includes host setup, GPU preparation and graph capture where applicable, the
step, download and cleanup. The table gives the largest completed case at or
below the 90% target. The advance column isolates the synchronized GPU step.

| Workload | Boxes | Initial particles | Observed peak board occupancy | Complete min | Complete median | Complete mean | Minimum advance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Condensation | 53,957 | 55,251,968 | 89.1% | 8.264 s | 8.296 s | 8.290 s | 0.826 s |
| Coagulation | 29,483 | 30,190,592 | 89.9% | 9.483 s | 9.484 s | 9.495 s | 7.390 s |
| Condensation then coagulation | 21,703 | 22,223,872 | 89.1% | 8.050 s | 8.255 s | 8.190 s | 5.733 s |

Board occupancy includes driver reservations and other GPU users. The original
combined sweep crossed the target at 91.9%. A second sweep left more headroom
when choosing the next size. Both sweeps appear in the figure, and the table
uses the below-target endpoint. The different particle counts at comparable
occupancy reflect the workspaces each process needs. At those endpoints the Warp memory
pool peaked at 6.62, 6.53 and 6.47 GiB respectively. At every matched batched
size, CPU and GPU agreed on the final occupied-slot count and maximum
absolute vapor change.

## How much faster was the GPU?

With just one box of 1,024 particles, NumPy condensation finished in 3.08 ms
on the Ryzen AI 9 HX 370 CPU and prepared condensation took 9.09 ms on the
GPU. At 512 boxes the GPU finished first for all three workloads. This
comparison holds both initial particle count (524,288) and box layout fixed.

| Workload | Minimum complete CPU step | Minimum complete GPU step | CPU time / GPU time |
| --- | ---: | ---: | ---: |
| Condensation | 1.160 s | 62.4 ms | 18.6× |
| Coagulation | 4.308 s | 155.6 ms | 27.7× |
| Condensation then coagulation | 4.656 s | 203.3 ms | 22.9× |

The CPU used NumPy for condensation and Warp CPU for collision workloads.
Speedup curves end at the last shape completed on both devices. On this
budget, the CPU reached 4,194,304 particles for condensation and 524,288 for
the other workloads.

## Why batch size and box size scale differently

Doubling the number of independent boxes doubles the number of within-box
pairs searched. Doubling the population inside a single box roughly
quadruples that count because every particle can pair with every other one.
At 65,536 particles, the complete GPU coagulation step took 24.0 ms for 64
independent boxes and 1.251 s for a single box. The choice of layout thus
depends on which particles can physically interact. These timings apply to
an ensemble of separate parcels. [Compare the single-box measurements.](single-box.md)

## Run this analysis on your machine

[Download the profiler, plotting scripts and measured trials (ZIP)](../../../../website/public/study-data/prepared-scaling/particle-scaling.zip).
Extract the archive and follow its README to install the matching Particula
version and plotting dependencies in a Python 3.12+ environment. From the
extracted directory, redraw this figure on a CPU using the saved trials:

```bash
python -m scripts.gpu_studies.extent_figure --input docs/data/gpu/extent-boxes.json docs/data/gpu/extent-upper.json --output multiple-boxes.png
```

For measurements on your own Linux CUDA workstation, the following commands
allow four minutes for the sweep and 30 seconds per size. Each run targets
90% of board memory and measures matching CPU sizes while time permits.
A shorter sweep can stop at smaller populations.

```bash
python -m scripts.gpu_studies.maximum_extent --layout boxes --slots-per-box 1024 --seconds 240 --point-seconds 30 --output my-multiple-boxes.json
python -m scripts.gpu_studies.extent_figure --input my-multiple-boxes.json --output my-multiple-boxes.png
```

The JSON retains all trials, including their minimum, median and mean. See
the [campaign methods and original run budgets](campaign.md#maximum-extent-of-scaling)
for the physical settings, timing boundaries and exact commands behind the
published figures.
