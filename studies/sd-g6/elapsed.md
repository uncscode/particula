# Cost of a 40-second dry Brownian trajectory

Grouping more particles into each record shortened the median path in
this box. It also increased the number of paths needed for a precise
mean. At 32 passes on NumPy, for example, changing the initial weight
from 1 to 4 reduced the median from 122 to 52 ms. Reaching an estimated
standard error of two members at 40 s would take about 385 and 1,013
paths respectively. That puts the projected sampling costs at 47 and
53 seconds before startup.

CUDA had a higher median than NumPy at all six settings on this shared
host. Each pass still uses the host for transport, matching, random
draws, checks and checkpoints. It sends the selected work to the GPU,
synchronizes and reads the results back. The measurements include that
work. They cannot isolate the effect of contention or predict the cost
of a resident simulation, multiple boxes or larger populations.

## Warm paths

The [protocol](timing.md) fixed six observations per row. Times run
from fresh state and generator construction through the two sets of
30 observables and all path checks. The sum covers the six measured
paths only. The last two columns are projections for one endpoint.

| Method | Initial weight | Passes | Median (ms) | Range (ms) | Sum (s) | Estimated paths | Estimated cost (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Individual | — | — | 108.73 | 83.76–156.17 | 0.670 | 312 | 33.9 |
| NumPy | 1 | 32 | 121.75 | 119.74–176.48 | 0.784 | 385 | 46.9 |
| CUDA | 1 | 32 | 569.70 | 439.66–572.88 | 3.292 | 385 | 219.3 |
| NumPy | 1 | 64 | 231.46 | 222.15–240.83 | 1.392 | 318 | 73.6 |
| CUDA | 1 | 64 | 1131.10 | 610.42–1135.29 | 6.065 | 318 | 359.7 |
| NumPy | 2 | 32 | 70.12 | 67.67–113.59 | 0.478 | 508 | 35.6 |
| CUDA | 2 | 32 | 385.04 | 131.29–420.44 | 1.949 | 508 | 195.6 |
| NumPy | 2 | 64 | 130.61 | 128.48–183.75 | 0.843 | 531 | 69.4 |
| CUDA | 2 | 64 | 792.11 | 376.40–842.79 | 4.023 | 531 | 420.6 |
| NumPy | 4 | 32 | 52.45 | 42.56–64.84 | 0.319 | 1,013 | 53.1 |
| CUDA | 4 | 32 | 155.15 | 145.62–170.43 | 0.938 | 1,013 | 157.2 |
| NumPy | 4 | 64 | 84.20 | 81.27–131.52 | 0.593 | 1,031 | 86.8 |
| CUDA | 4 | 64 | 307.36 | 288.43–328.55 | 1.845 | 1,031 | 316.9 |

The [raw warm timings](costs/warm.jsonl) include the warm-up and every
outlier. The [summary](costs/summary.csv) uses seconds throughout.
The individual model runs in continuous time, with one channel ticket
per coagulation event. It groups identical compositions only to compute
the exact unordered pair hazards. The two window methods use the same
disjoint matching scheme.

### Precision and bias

The [earlier finite-box comparison](../sd-g2/report.md) used 1,024
individual paths and 256 CUDA paths per setting. All 360 simultaneous
mean intervals for the fine schedules fit the declared tolerances.
The [precision tests](../sd-g2/protocol.md) required four standard
errors of each contrast within half its tolerance and four reference
standard errors within a quarter. At 40 s, mean number differed from
the individual reference by −0.403%, −0.330% and −0.420% for weights
1, 2 and 4 at 32 passes. The corresponding 64-pass estimates were
−0.224%, −0.220% and −0.195%.

For each row we took the [historical number standard error](../sd-g2/metrics.csv)
at 40 s and rounded `original paths × (standard error / 2)²` up to the
next integer. We multiplied by the unrounded median seconds per path.
This assumes independent repeats and similar scatter, using the original
CUDA scatter as a proxy for both window backends. The individual mean
also has sampling uncertainty. This calculation targets each mean
separately. It does not estimate the error of a difference, remove step
bias or guarantee precision for other endpoints. The projected cohorts
were never run.

These timings give no new population-level agreement test for either
backend. The evidence concerns one neutral box at 293 K and 101325 Pa
with 4,096 pure A particles at 10 nm and 4,096 pure B particles at
20 nm, density 1,400 kg/m³ and total initial concentration 10¹³ m⁻³.
The steps were 1.25 or 0.625 s, with observations at 20 and 40 s.
Physical variance, tails, composition within the overflow bin and
coupled growth remain outside the evidence. The separate [statistical
and continuum controls](README.md) use different targets.

## Startup and memory

Each startup ran one path in a fresh Python process. Both windows used
weight 1 and 32 passes. Import time covers loading the method dependencies.
Setup covers runtime checks and, on CUDA, Warp and device initialization.
Process wall time includes interpreter startup, these phases, first-path
execution, logging and shutdown. Peak RSS is the Linux high-water mark
for that worker, including imports.

| Fresh process | Imports (ms) | Setup (ms) | First path (ms) | Process (s) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Individual](costs/individual.jsonl) | 31.99 | 0.13 | 102.66 | 0.168 | 35.2 |
| [NumPy](costs/numpy.jsonl) | 356.14 | 0.11 | 123.60 | 0.601 | 106.4 |
| [CUDA](costs/cuda.jsonl) | 402.69 | 484.04 | 981.98 | 2.108 | 501.4 |

The individual worker loads NumPy and the G2 `finite_box` and
`observables` modules. The NumPy worker uses NumPy, `observables` and
Particula's private window. CUDA adds Warp and the private GPU kernel.
The fourth process loaded all three methods, ran for 29.028 s and
peaked at 501.2 MiB RSS. Its 13 warm-up paths took 4.532 s, and its
78 measured paths took 23.192 s. From launching the four workers through
the last journal check, including startup and warm-up, the [run](costs/run.jsonl)
took 31.909 s. This excludes the parent’s environment checks and final
CSV reduction.

Each worker had a new Warp cache directory and set
`CUDA_CACHE_DISABLE=1` for the driver JIT cache. The driver and OS were
not restarted. Warp reported compiling and loading the window module
in 238.41 ms on CUDA startup and 238.47 ms on the first CUDA warm-up.
These costs are included in the respective first CUDA paths. Pooling was
off. Both GPU processes saw 7,552,958,464 free device bytes at setup.
The 514 MiB reserve check includes a context allowance and must fit
below 4 GiB and half the free device memory. Neither that estimate nor
the free-memory snapshots measure peak VRAM.

## Execution and checks

The [worker](time_paths.py) used one box and one numeric thread at a
time. Each path used the phase 2 seed vector in the protocol. ID 1099
selected the three startup paths. In the fourth process ID 1098 warmed
the individual reference, then weights 1, 2 and 4 at 32 then 64 passes
each, NumPy before CUDA. IDs 1100–1105 immediately followed in that
process, with the same order on even IDs and its full reverse on odd
IDs. The scalar caches and compiled module stayed live. No paths were
replaced.

All 94 paths passed inventory, activity and count checks. The smallest
accepted event count was 900 and the population losses ranged from
2,655 to 2,831. For the reference, the worker counted channel tickets
independently of observed population loss. For each window it checked
the accumulated transfers against both observed counts and the final
inventory. Each CUDA pass synchronized before readback.

All 43 NumPy and CUDA pairs, including startup and warm-up, matched on
the two observation vectors and trajectory fingerprints. Window
fingerprints include ordered counts, masses and PCG64 state from the
start, then every step's clock, schedule, tickets and transfer decisions.
The worker checks the box ID on every step. Backend-specific rate and
probability bits are outside this comparison. Hashing adds work to the
timed paths, especially the two windows. Comparing the hashes and
writing records happen outside the path clocks.

## Reproduction

The run used Particula at [37af745](https://github.com/uncscode/particula/commit/37af7450833b6779623458cf9b6fe328254ee23a)
on Omarchy Linux 7.3.6-17-omarchy, AMD Ryzen AI 9 HX 370,
NVIDIA GeForce RTX 5060 at `cuda:0`, driver 620.85.02,
Python 3.12.12, NumPy 2.3.4 and Warp 1.11.1. The [run record](costs/run.jsonl)
pins the package tree and both timing scripts plus the protocol.
The [G7 candidate](../sd-g7/README.md) used here has
`_brownian_window.py` SHA-256
`19f6a88b8bad6f19f45b999b0b26090f48fdc9ddd7f872f4b9ce4454a63dd59b`.

To check the saved files and reproduce the table with only the Python
standard library, run from the repository root.

```bash
set -euo pipefail
(cd studies/sd-g6 && sha256sum -c costs/SHA256SUMS)
python -B studies/sd-g6/cost.py studies/sd-g6/costs | cmp - studies/sd-g6/costs/summary.csv
```

For an optional new measurement use the checkout containing this study
with the same clean package tree, the pinned environment and an
available GPU. The [launcher](cost.py) checks the package and G2 inputs,
requires a new directory and keeps partial records on failure. A missing
device, failed check, timeout or incomplete journal invalidates the
comparison. Use a bounded foreground job. A new run has its own timings.

```bash
out=$(mktemp -d)/costs
timeout 180s python -B -Werror studies/sd-g6/cost.py --measure "$out"
```
