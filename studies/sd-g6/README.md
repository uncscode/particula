# Dry coagulation across particle representations

How much work does grouping save, and what information does it lose?
The [finite box](#finite-box) at weight four needs one quarter as many
initial pair evaluations as at unit weight. Its estimated mean number is
less precise at the same sample count. A separate [statistical fit](#statistical-fit)
shows how integration within a fitted size distribution changes the initial
rate. A [continuum check](#continuum-check) separates time, grid and size cutoff
errors against a solution known in closed form.

These answer different questions. Only the first comparison has evidence
for finite Brownian mean trajectories. None establishes a speed ranking,
physical variance, coupled growth or a choice of default method.

For end-to-end costs, the [timing study](elapsed.md) compares only
the individual and super-droplet methods on the same dry box. It
reports time per path and the estimated repeats for a common number
precision.

## Finite box

The [G2 protocol](../sd-g2/protocol.md) fixes 4,096 neutral pure A spheres
at 10 nm and 4,096 neutral pure B spheres at 20 nm, both 1,400 kg/m³, in
8.192 × 10⁻¹⁰ m³ at 293 K and 101325 Pa. Initial number density is
10¹³ m⁻³. The individual reference draws exponential waiting times and
rebuilds all composition channels after each event. It includes the
distinct pairs within each composition. The initial 33,550,336 physical
pairs reduce to three channels. The 1,024 paths had 2,800,073 jumps.
Channel counts change with composition, so this total cannot be converted
directly to kernel evaluations.

The CUDA study sampled disjoint pairs with a linear probability over each
step. Even at unit weight it has a different clock from the reference.
Weight above one also batches collections and omits pairs within one slot.
The [finite table](results/finite.csv) reuses the original 256 paths per
arm, observed at 20 and 40 s. At 40 s the individual mean was 5,457.554
members with standard error (SE) 1.103.

| Initial weight | Passes | Step (s) | Mean number error | SE (members) | Selected pairs per 40 s path, bounds |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 1.25 | −0.403% | 2.452 | 86,494–131,072 |
| 2 | 32 | 1.25 | −0.330% | 2.817 | 62,653–65,536 |
| 4 | 32 | 1.25 | −0.420% | 3.977 | 32,737–32,768 |
| 1 | 64 | 0.625 | −0.224% | 2.227 | 172,180–262,144 |
| 2 | 64 | 0.625 | −0.220% | 2.878 | 125,402–131,072 |
| 4 | 64 | 0.625 | −0.195% | 4.013 | 65,473–65,536 |

Error is candidate mean divided by reference mean minus one. The 360
original simultaneous intervals for both fine schedules met the
[declared limits](../sd-g2/protocol.md). For each weight, the 64-pass
number error estimate was closer to zero than the 32-pass estimate.
These differences are descriptive. Even with the diagnostic 16-pass
arm, the comparison cannot establish convergence order. At 64
passes, equalizing the candidate SE alone would require about
(4.013 / 2.227)² ≈ 3.25 times as many weight-four as unit paths under
independent replication with the observed scatter. That is a planning
estimate. Reusing these tables adds no independent observations.

A pass selects floor(active slots / 2) pairs. The first count is exact.
Subsequent counts lie between half the smallest final active count
(rounded down) and the first count because the update never fills holes.
These bounds cover the measured paths. Each clock row repeats the same
40 s work totals. Cohort events count accepted pairs, including the
subset with unequal weights. One pair may remove multiple members.
Mean omitted exposure integrates the within-slot collision rate over
the steps. At weight four and 64 passes this was 0.845 per path. It does
not measure the resulting bias. Host draws, checks and transfers are
additional work.

## Statistical fit

At time zero, two exact statistical rows represent the two G2 sizes.
The native full-pair number loss and the separate [scalar Fuchs law](../sd-g2/finite_box.py)
both give 102.036297 members/s per box. For a subgroup of size N the
ordered sum multiplies all within-group terms by (N−1)/N, then halves
the complete sum to count unordered pairs. Splitting a fitted shape
into more quadrature intervals cannot create extra physical members.

To expose fitting error, a separate input multiplies each original mass
by 16 evenly spaced factors from 0.8 to 1.2, with 256 members at each
of the 32 masses. The distinct-pair loss is 102.297896 members/s.
The [statistical table](results/statistical.csv) varies fit capacity
and the requested subdivisions on each side of a mass triangle (flank).
Point masses remain points. Capacity 32 retains all source values.

| Row capacity | Intervals | Cohorts | Upper triangle | Loss error (ppm) | Fit contribution (ppm) | Flank contribution (ppm) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 32 | 528 | −17.318 | −0.755 | −87.564 |
| 4 | 8 | 200 | 20,100 | −0.665 | −0.755 | −2.426 |
| 8 | 1 | 54 | 1,485 | −5.151 | −0.666 | −7.634 |
| 8 | 8 | 124 | 7,750 | −0.393 | −0.666 | −0.211 |

Loss error measures the total signed rate discrepancy. The last two
columns instead decompose the **volume second moment** error, each
relative to the original moment in parts per million. At fixed density
the mass and volume ratios coincide. For a segment with affine mass
and normalized linear density on t in [0,1], E[t(1−t)] = 1/6.
If the mean coordinate is u, replacing the segment by its mean removes
variance (u(1−u)−1/6) times the squared endpoint mass difference.
Adding this back recovers the fitted moment, which the script checks
across subdivisions. The remaining fit error persists under refinement.

The native rate calculation constructs the full square kernel matrix
before selecting the upper triangle, including diagonals. This test calls the
instantaneous rate, checks number and dry masses and draws no collision
events. It leaves sampler cost, daughter refits and evolved mixing open.

## Continuum check

To isolate binned number updates, every size now has the same A and B
mass fractions 1/9 and 8/9. This removes size-dependent mixing from the
question. A constant K = 2.5 × 10⁻¹⁵ m³/s replaces the Brownian kernel.
The native discrete (PMF) and continuous density (PDF) strategies retain
their gain, loss and time updates. The dry box has volume 1 m³ and the
same initial number density N₀, material densities and air conditions.

Initially particle volume is exponential with mean v₀ = 4πR³/3,
R = 15 nm. With s = 1 + K N₀ t / 2 the number density per unit particle
volume v is N₀ exp(−v/(s v₀)) / (s² v₀). Substitution in the constant-kernel
equation gives a gain proportional to v times that exponential and
loss K N₀/s times the density. Integrating gives the four targets per
cubic metre of air.

| Quantity | Exact value |
| --- | --- |
| Number | N₀/s |
| Area | 4πR² N₀ Γ(5/3) s^(-1/3) |
| Material volume | N₀ v₀ |
| Sum of squared volumes | 2 N₀ v₀² s |

At radius r = R x the starting density per metre is
3 N₀ x² exp(−x³) / R. The PMF uses this times Δr at cell midpoints.
The PDF uses the same samples per metre and trapezoidal quadrature
between the first and last nodes. Neither is renormalized. The
[continuum table](results/continuum.csv) includes the initial projection
and errors relative to the untruncated solution at 0, 20 and 40 s.
Resolution counts cells per R. Upper gives the PMF outer cell edge in
units of R. The PDF integration runs from Δr/2 to upper × R − Δr/2.
Each step supplies a dense matrix with (resolution × upper)² entries.

At 64 cells per R, outer edge 3R and 64 steps, the PMF and PDF number
errors were both about −0.212% at 40 s. Changing only the time resolution
from 16 to 32 to 64 steps reduced the magnitude from 0.866% to 0.427%
to 0.212%. Refining just the grid from 16 to 64 cells per R reduced the
absolute volume error from 225 to 12 ppm for the PMF and 286 to 12 ppm
for the PDF. The number error grew slightly, consistent with
less cancellation. At 64 cells per R, extending the outer edge from 2.5R to 3.5R
changed the PDF second moment error from −0.2004% to +0.0015%.
The observed volume drift also affects both material inventories.
These tests do not assess the binned Brownian kernel or finite-box
composition.

## Reproduction

From the repository root with the project environment active, choose
a new destination. The script reads the two G2 tables and the scalar
kernel from this checkout and verifies their SHA-256 digests. It does
not start a CUDA job or rerun G2.

```bash
export PYTHONPATH="$PWD:$PWD/studies/sd-g2"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out="$(mktemp -d)/comparison"
python -B -Werror studies/sd-g6/compare.py "$out"
diff -ru studies/sd-g6/results "$out"
ruff check --no-fix studies/sd-g6/*.py
ruff format --check studies/sd-g6/*.py
```

Recorded on Linux CPU with Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2
and Particula 0.5.0 from commit f34f5d7b6c. Statistical fitting uses the
package's default calibration and deterministic internal seeds.
A repeat on that stack matched the three CSVs byte for byte. Other
stacks may round differently. The statistical check uses the unexported
`StatisticalCoagulationLayout` through `from_particles`, `box_arrays`
and `packets`, including the `node_count` and `node_mass` fields.
Package changes may break the check. Treat any incomplete run as invalid.

The [timing protocol](timing.md) fixes the common target and cost
accounting before profiling. All study commands are opt-in.
