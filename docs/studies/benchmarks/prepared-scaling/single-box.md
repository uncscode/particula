# CPU and GPU scaling in one aerosol box

In one well-mixed box, condensation reached 55.25 million particles on a
GeForce RTX 5060. Brownian coagulation reached about 107,000 before the
benchmark ran out of time, with only 8.2% of the board's memory occupied.
The difference comes from the collision-rate search. Every additional
particle introduces a possible pair with each particle already in the box.

## Growing the particle population in one box

The sweep grows the physical volume with particle count to keep the initial
concentration at 5 × 10¹⁴ m⁻³. Each particle initially represents one water
droplet. Each timing covers one 0.01 s step of condensation, coagulation, or
condensation followed by coagulation. Condensation uses four substeps. The
GPU work split stays fixed as the box grows.

![One-box scaling. Condensation reaches 89% board occupancy. The coagulation and combined timing curves rise steeply at much lower occupancy. The lower panel compares matched CPU and GPU runs.](../../../images/gpu/extent-slots.png)

The time panel shows the minimum of three complete runs after a warm-up.
A complete run builds the aerosol, prepares and captures the GPU work where
applicable, advances the simulation, downloads the result and closes the run.
The advance column below measures only the synchronized simulation advance.
Each row gives the largest completed GPU case for that workload.

| Workload | Initial particles | Observed peak board occupancy | Minimum complete step | Minimum advance |
| --- | ---: | ---: | ---: | ---: |
| Condensation | 55,253,702 | 89.1% | 5.699 s | 1.134 s |
| Coagulation | 106,863 | 8.2% | 3.347 s | 3.223 s |
| Condensation then coagulation | 105,558 | 8.7% | 3.286 s | 3.158 s |

The two collision sweeps reached their time budgets. At 106,863 particles,
the search covers 5.71 billion distinct pairs. This is the number of pairs
the rate search considers. The number of actual coagulation events in one
step is much smaller. For condensation, the follow-up sweep reached the
90% VRAM target within one percentage point. These endpoints describe the
tested workload, time budget and board occupancy on this machine.

## When did the GPU pull ahead?

At 16,384 particles, the two devices were essentially tied for condensation
(9.85 ms on the Ryzen AI 9 HX 370 CPU and 9.83 ms on the GPU). At the same
size, coagulation took 2.047 s on the CPU and 0.104 s on the GPU, a 19.7×
speedup. Running both processes gave an 18.4× speedup. The lower panel
divides the minimum complete CPU time by the minimum complete GPU time at
each matched size. The CPU ran NumPy for condensation and Warp CPU for
the collision workloads. Within the CPU budget, condensation reached
4,194,304 particles (2.625 s on CPU and 0.263 s on GPU). Coagulation and
the coupled run both reached 16,384 particles on CPU. The coupled minimum
there was 2.063 s on CPU and 0.112 s on GPU.

## What changes when the same particles occupy several boxes?

At 65,536 particles, a single box has 2.15 billion distinct pairs. Dividing
the same total among 64 independent boxes of 1,024 leaves 33.5 million
within-box pairs. The GPU's complete coagulation step took 1.251 s in one
box and 24.0 ms in 64 boxes. Condensation had similar timings at that
size, 15.2 ms and 17.3 ms respectively. The 64-box result applies to
independent populations because particles in different boxes cannot collide.
[See the multiple-box measurements.](multiple-boxes.md)

## Run this analysis on your machine

[Download the profiler, plotting scripts and measured trials (ZIP)](../../../../website/public/study-data/prepared-scaling/particle-scaling.zip).
Extract the archive and follow its README to install the matching Particula
version and plotting dependencies in a Python 3.12+ environment. From the
extracted directory, redraw this figure on a CPU using the saved trials:

```bash
python -m scripts.gpu_studies.extent_figure --input docs/data/gpu/extent-slots.json docs/data/gpu/extent-single-upper.json --output single-box.png
```

For measurements on your own Linux CUDA workstation, the following commands
allow four minutes for the sweep and 30 seconds per size. Each run targets
90% of board memory and measures matching CPU sizes while time permits.
A shorter sweep can stop at smaller populations.

```bash
python -m scripts.gpu_studies.maximum_extent --layout slots --growth 4 --seconds 240 --point-seconds 30 --output my-single-box.json
python -m scripts.gpu_studies.extent_figure --input my-single-box.json --output my-single-box.png
```

The JSON retains all trials, including their minimum, median and mean. See
the [campaign methods and original run budgets](campaign.md#maximum-extent-of-scaling)
for the physical settings, timing boundaries and exact commands behind the
published figures.
