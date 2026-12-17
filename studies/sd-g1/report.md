# Brownian super-droplet matching on NumPy, Warp CPU and CUDA

NumPy, Warp CPU and host CUDA agreed on **2,724,800 candidate pairs per
matched backend** in one warm matrix on 2026-12-16. Of these, 2,552,000
were first-pass pairs of 10 nm monomers with equal initial weights within
each run, one material density and zero charge. Only 172,800 came from
a second pass. At most three size combinations occurred in warm matching
(monomer–monomer, monomer–dimer and dimer–dimer). The decisions, slot
payloads, counts and recorded K and p agreed exactly on those inputs.

Each invocation handled one box. A separate ten-slot control varied radii,
weights, densities and passive charges. The exact p=0.125 fixture checks
strict acceptance. For a heterogeneous pair, a ticket between differently
rounded probabilities could still yield different decisions. These are
engineering and inventory checks only.
At 1M the study represented the same million physical members with
100,000 weight-ten records or one million unit records. The native CPU
strategy also used one million individual records.

## Run the controls

From the repository root on Linux, activate a Python 3.12+ environment
with Particula’s development and GPU dependencies, including pytest,
pytest-cov and warp-lang. Use the checkout as the package source.
The short check requires a real CUDA device at `cuda:0`. The launcher
uses the active Python, sets one numeric thread and selects controls only.

```bash
bash studies/sd-g1/run.sh
```

Expect one passing test with a controls record for each of `numpy`,
`cpu` and `cuda:0`. The study runs outside CI and normal package test
discovery. A skip supplies no GPU evidence. The launcher uses private
helpers from the current checkout, which can drift from the pinned
package below. The tested stack included Python 3.12.12, NumPy 2.3.4,
Warp 1.11.1 and a GeForce RTX 5060. The current harness accepts other
CUDA models. Only this GPU was exercised.

Direct pytest invocation skips unless `G1_RUN=yes`. In the current
harness, setting `G1_CONTROLS_ONLY=no` as well requests the matrix
after the controls, including the conditional 1M tier. The launcher
always sets `G1_CONTROLS_ONLY=yes`. Neither the launcher nor the tier’s
400 s budget calculation enforces a wall-clock timeout.

## Inspect saved results without a GPU

The summary uses the Python standard library. Verify the evidence first,
then inspect the measured means, sample scatter, median phase times and
differences from the native strategy. The script reports loss as a
fraction of initial members. Multiply by the initial count to compare
with the loss table below.

```bash
(
  set -eu
  cd studies/sd-g1
  sha256sum -c SHA256SUMS
  python -I -B summarize.py job-2.log
)
```

## Which source produced each result?

All three original runs used the package from public commit
[`6f74ddc4a6`](https://github.com/uncscode/particula/commit/6f74ddc4a6c31846da9e0580dcdc091d62753972),
package tree `10f5676823cca5cb751ac8ea6212f0989c45e499`. The
[pre-measurement protocol](protocol.md) preceded the
[scope amendment](scope.md). The [first attempt](job-1.log) was deferred
before execution. The amendment removed the 2M extension before the
matrix ran. The 20k median projected 32.529 s for the optional 1M size
against 60 s, with 391 s left in the job. That size took 26.878 s
including cross-arm checks.

| Evidence | Python source checksums | What ran |
|---|---|---|
| [Job 2](job-2.log) | [Measured sources](history/job-2.sha256) | Full comparison once, before host repairs |
| [Job 3](job-3.log) | [Follow-up sources](history/job-3.sha256) | Controls only, including trace removal, matching and schedule checks |
| [Job 4](job-4.log) | [Repaired sources](history/job-4.sha256) | Controls only, repaired host path in the original checkout |

Job 2 lacked the additional job 3 controls. Job 4’s controls also passed
in a separate archive replay on the same host, outside the manifest.
The [earlier portable run](portable-controls.log) used the same host and
kernel with a portable launcher. It predates the additional controls
below. Only job 2 ran the matrix. All baseline costs and scale results
describe that run alone. The matrix has neither been independently
reproduced nor timed after repair. The same Warp modules compiled across runs
(CPU 6576631, CUDA 5214b97). The original logs did not attest a clean
Git checkout or record the exact source revision at execution.

### Evidence preparation

The logs preserve all numerical observations, seeds, schedule and
final-state hashes and timing records. In jobs 1 and 2 the resource
wrapper prefix was replaced with `queue:`. In jobs 2–4 the absolute
package path was shortened to `particula/__init__.py`. The kernel-cache
directory in each Warp log was replaced with `<scratch>/warp`. No
numerical fields were edited. [SHA256SUMS](SHA256SUMS) covers the
distributed files.

The original records had the following SHA-256 digests before editing
for publication.

| Record | Original SHA-256 |
|---|---|
| Protocol | `fb0c4524d48de3d5e9936cfcfb372538548a77c4c72bd1c498a5495cdd92c87c` |
| Scope amendment | `c50781e4e7b52fe701271a0ebb635aece80fa30d6238746b326e1bb4e013b117` |

The public protocol introduction was edited. The criteria from the
first bullet onward are byte-identical to the original. The scope
amendment’s opening was paraphrased without personal attribution and
`step_native` was formatted as code. Private Git history records the
protocol, amendment and measured results in that order. The order and
hashes document provenance but cannot independently establish
preregistration or the time of execution.

### Reconstruct historical Python sources

Use a clone containing the public commit above, Bash, Git, GNU tar,
GNU patch and sha256sum. Use a writable scratch location outside the
checkout. This example creates a fresh directory and restores job 2
without importing Warp or running the experiment. Substitute `job-3`
or `job-4` to inspect later controls.

```bash
scratch=$(mktemp -d -t brownian.XXXXXXXX) &&
  bash studies/sd-g1/reconstruct.sh job-2 "$scratch/job-2"
```

The script checks the package tree, extracts the pinned package and
pytest configuration, then copies the current study Python files.
It applies the [job 4 patch](history/job-4.patch) to restore the original
test harness, controls and native wrapper. It then applies the
[job 3](history/job-3.patch) and [job 2](history/job-2.patch) patches
as needed. It verifies all six Python files after each step.
Reconstruction uses file contents and the public package revision, so
the study’s own commit ID can change.

Before editing study Python files, reconstruct and save job 4 in
scratch. Regenerate the job 4 patch from the changed files back to
those saved originals, with paths relative to this study and `a/` and
`b/` prefixes. Keep the historical source hashes and earlier patches
fixed. Refresh the affected rows of `SHA256SUMS` after any file change
and verify reconstruction for all three jobs.

**The historical job 2 test always runs the full matrix when enabled.**
It ignores `G1_CONTROLS_ONLY`. The historical harness requires the original
Linux device tools and RTX 5060. For routine checks use the portable
launcher above. To repeat a historical experiment, enter its reconstructed
root with the recorded dependencies active. Use one job at a time and
observe the memory limits below. The command defaults to controls for
jobs 3 and 4. Only in the reconstructed job 2 directory, set
`mode=full` in the block to request the historical matrix. A mismatch
between the mode and test harness stops before pytest starts.

```bash
(
  set -eu
  mode=controls
  test_file=studies/sd-g1/tests/g1_test.py
  if grep -q G1_CONTROLS_ONLY "$test_file"; then
    test "$mode" = controls
    export G1_CONTROLS_ONLY=yes
  else
    test "$mode" = full
    unset G1_CONTROLS_ONLY
  fi
  export PYTHONPATH="$PWD:$PWD/studies/sd-g1"
  export G1_RUN=yes
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
  WARP_CACHE_PATH=$(mktemp -d "$PWD/warp-cache.XXXXXXXX")
  export WARP_CACHE_PATH
  unset PYTHONOPTIMIZE
  timeout --kill-after=5 400 python -u -m pytest -s -q -Werror --no-cov "$test_file"
)
```

### What the repair checked

In the earlier host code, returned schedules could share caller storage,
including a ticket view into source charge. Job 4 checked the repair
on NumPy, Warp CPU and host CUDA. Each backend consumes the checked,
owned pairs and tickets. Mutating returned
buffers left the source and injected arrays intact, and changing injected
arrays left the returned draws intact. Original overlapping draws still
reject. The pinned scalar, underflow and NumPy generator guards now run
before zero-duration and insufficient-occupancy exits. Invalid controls
left source and stream intact. Valid no-ops drew nothing.

### Additional controls after job 4

The [updated controls run](updated-controls.log) passed on NumPy, Warp
CPU and host CUDA at `cuda:0` on the RTX 5060. It used the same package
tree as job 2 and covered the following cases plus the isolated trace
loss described under physical and numerical checks.

The original native wrapper collapsed both tags into one mass lane in
the caller’s box before checking the grid. An unsafe trial bound could
therefore erase the second tag on failure. The current wrapper stages
the collapse, native merge and tag restoration in a detached box with
a separate copy of the random stream. It publishes only after validation.
A two-record check requires unchanged arrays and stream on both an unsafe
bound and a forced rejection after a draw. Success must merge A and B
into a single individual with both tags.

The schedule control in jobs 3 and 4 drew twice per stream on unchanged
input. Job 2’s warm 2 × 2 s trajectories actually advanced the previous
state. A new deterministic check chains two passes on each matched
backend. Starting from monomer weights 7 and 3, the first pass leaves
four monomers and three dimers. The second checks K and p against an
independent monomer–dimer calculation and requires a transfer of three.
Reusing the first rates would give the same decision and transfer, so
the rates themselves must also agree. On all three backends K changed
from 2.05585838e-15 to 2.18096225e-15 m³/s and p fell from 0.07195504
to 0.04361924.

## Physical and numerical checks

Each warm case starts from alternating pure A and B spheres at 10 nm radius,
1400 kg/m³, 293 K, 101325 Pa, 1e13 members/m³, unit efficiency and
zero charge. Each inventory is half A and half B by count and mass.
V is 2e-9 or 1e-7 m³. Four physical seconds pass in each arm.
The independent scalar Fuchs expression (Seinfeld and Pandis, 2016,
Table 13.1) uses Sutherland viscosity 1.8126042751588682e-5 Pa s,
air mean free path 6.502269421801076e-8 m and kT = 1.380649e-23 × 293 J.
The collection distance is a length in metres despite the dimensionless
label in the package helper docstring. Initial K = 2.055858383320226e-15
m³/s. Cold heterogeneous K differed from the independent expression by
at most 2.23e-16 relative. Tiny dense values passed 2e-14 relative,
zero absolute tolerance.

* The host validates independently owned native arrays, freezes per-slot
  transport, applies the pinned grouped certificate at 0.25 before draws,
  generates a full permutation and independent tickets, and verifies active
  IDs exactly once. Odd matching leaves the last slot idle. Adjacent pairs
  use F=n for odd and n−1 for even n. Particle updates use detached storage.
* Warp computes both Fuchs limits, K, p=F K max(wi,wj) h/V, U<p and
  min(wi,wj) transfer on the selected device. Each thread writes its own
  pair. Ties give the lower ID the floor share, zeroing a freed slot.
  Failed pairs invalidate the whole candidate. The host checks the
  returned decisions, bounds, counts, species, material volume and charge
  before returning. NumPy uses the original selected kernel and collection
  rule. The complete pinned proposal agreed on small final states.
* Independent checks include unequal 7/3, even and odd splits, unit
  exhaustion, gaps, idle slots, opposite passive charges, distinct boxes,
  equal volume with different mass and fresh streams.
  Four forced events lost 13 members. At exactly p=0.125 the predecessor
  accepted, equality and the successor rejected on all backends. Scaling
  air volume from 0.25 to 4 m³ and jointly doubling weight and V passed.
* A bound above 0.25 rejected before any draw. Equal transport with
  [1,1,2⁴⁸,2⁴⁸] and equal-weight pairs gives p near 2⁻⁵⁴ for the small
  pair. Even two zero tickets published neither update. A separate real
  PCG64 failure restored stream state. Invalid orders, inactive slots,
  tickets, aliases, overflow and nonrepresentable charge (2⁵³ + 1)
  rejected without source mutation. No tested boundary decision differed.
* The measured fault named "trace" actually erased bulk mass. The
  predeclared trace-only gate was incomplete when 1M ran. Jobs 3 and 4
  retrospectively rejected removal of a 1e-14 relative trace. This also
  changed total material volume by about 2.8e-15 relative, above the
  2e-15 tolerance, so rejection alone did not isolate the species check.
  The current control removes a 1e-16 relative trace from lane 1 and
  requires a nonzero initial trace, zero final trace, unchanged bulk
  mass and volume within tolerance before testing rejection.
  Other mutations challenged min vs max, loss, odd factor, double
  volume division, split and suppressed
  probability. Exact n=3 and 5 permutation counts detected replay and
  fixed idle. Eight residues into three outcomes exposed modulo bias.
  These are test-only corruptions of results or schedules.
* All 352 timed rows met both activity minima (at least 60 accepted
  events and at least 2.8% depletion observed). All recorded final
  species and volume relative drifts were zero with fsum. Every pass
  passed 2e-15 relative and zero absolute tolerance, cumulative 2e-12,
  and exact integer charge. Matched and pinned passes checked exact
  count loss against summed transfers. The sampled arm checked loss
  against accepted disjoint pairs. Native loss came from the change in
  population and could not exceed raw accepted tickets. There was no
  independent count of native donors after chain resolution.
* The matched study rejects p≤2⁻⁵², including some values supported by
  the pinned proposal, and restricts transport magnitudes to (1e-60,1e60)
  in SI. The host uses `np.errstate(all="raise")` during transport and
  admission. Even within those magnitude bounds, a separate check on
  this host at 293 K and 101325 Pa rejected a pair of 42 µm radius
  spheres when the slip correction exponential underflowed. This example
  establishes no universal radius cutoff. Final guards also reject totals
  ≥2⁵³, V outside [1e-100,1e100] m³ and masked draws. Two species, one
  box per invocation, integral passive charges only.

## Relation to the analytical studies

In the [ceiling study](../../docs/studies/validation/coagulation/native-sampling/super-droplet.md),
none of 0.1, 0.25, 0.5 or 1 passed both laws. All four starting steps
lost too many particles with the constant kernel. Only the ceiling of 1
passed for Golovin. The [fixed-step study](../../docs/studies/validation/coagulation/native-sampling/super-droplet-refinement.md)
separated the clock from admission. Both laws met development tolerances
at 32, 64, 128 and 256 passes with a 0.25 guard, although constant-kernel
number bias at 32 passes remained detectable (−0.437%). The largest bound
was 0.1382. Neither study establishes a general ceiling. G1 checks a
frozen first-step expectation and implementation agreement on a separate
Brownian fixture. The 0.25 guard carries no Brownian accuracy guarantee.

## Distinct individual laws and uncertainty

The native arm uses BrownianCoagulationStrategy through its actual
step_native implementation. Each individual has unit population, aggregate
mass and additive A/B kg tags through ExtensionFields. This avoids moving a
one-point kernel node by averaging mixed rows. The sum is checked against
merged mass and both lanes restored each step.

At every step, `native_grid` replaces the default logarithmic edges with
half the minimum radius, the arithmetic midpoints between consecutive
occupied radii and twice the maximum radius. It checks that the resulting
nodes equal the occupied radii exactly. The native strategy and interpolation
implementation are unchanged. The default grid was untested.
A temporary observer calls the original trial probability function
and records uniform comparisons before
chain resolution. Grid, endpoint, candidate-count cap and probability
checks run on each clock. The grid had one to four occupied nodes,
maximum relative K error 3.34e-16 or less and no clipped trials. Native
trial counts were 823 at 20k, 412–423 per half-step and 41,118 at 1M.
Peak observed native acceptance probability was 0.999979 rounded.
The native law allows reused recipients and chains. Five more tickets
accepted than final losses across the 16 half-step trajectories.

The independent sampled arm partitions a fresh permutation into two teams
with at most one bye. It uses a scalar physical class table and directly
merges individuals. It shares uniform disjoint matching assumptions,
uses independent draws and never calls the weighted pass. Neither
individual comparator builds a dense particle matrix.

Losses below are physical members. SD is sample scatter and SE is
SD divided by the square root of independent replicates. The three
matched implementations share draws and count only once. Radius is
number-weighted, mixed is the fraction of remaining members containing
both species, and ESS is (Σw)²/Σw² after the final step. All entries
except SD and SE are replicate means.

| Members, clock | Arm | Events | Loss | SD | SE | Radius nm | Mixed % | ESS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 20k, 4 s | grouped | 84.25 | 842.50 | 74.07 | 18.52 | 10.11435 | 2.177 | 1959 |
| | unit matching | 826.13 | 826.13 | 22.73 | 5.68 | 10.11199 | 2.142 | 19174 |
| | sampled | 811.88 | 811.88 | 27.42 | 6.85 | 10.10998 | 2.091 | 19188 |
| | native | 822.50 | 822.50 | 0.63 | 0.16 | 10.10932 | 2.069 | 19178 |
| 20k, 2 × 2 s | grouped | 80.63 | 785.31 | 94.31 | 23.58 | 10.10545 | 1.936 | 1962 |
| | unit matching | 801.25 | 801.25 | 19.05 | 4.76 | 10.10785 | 2.075 | 19199 |
| | sampled | 810.94 | 810.94 | 23.68 | 5.92 | 10.10914 | 2.087 | 19189 |
| | native | 807.31 | 807.00 | 7.22 | 1.81 | 10.10762 | 2.039 | 19193 |
| 1M, 4 s | grouped | 4156.25 | 41562.50 | 438.43 | 219.22 | 10.11272 | 2.157 | 97968 |
| | unit matching | 40994 | 40994 | 102.65 | 51.33 | 10.11111 | 2.133 | 959006 |
| | sampled | 41106.25 | 41106.25 | 313.00 | 156.50 | 10.11142 | 2.137 | 958894 |
| | native | 41117.25 | 41117.25 | 0.96 | 0.48 | 10.10932 | 2.073 | 958883 |

At 1M, unit matching minus native gave **+0.001783 nm** in mean radius
(10.111107 versus 10.109324 nm) and **+0.05969 percentage points** in
mixed fraction (2.13252% versus 2.07283%). Disjoint first-pass matching
produces at most dimers from monomers. Recipient reuse and chains can
produce larger aggregates in the native arm. These are descriptive
differences. Similar losses and shared initial inventories establish
neither size nor composition agreement. Neither arm supplies a physical
reference for those observables.

For n even equal weights, p=(n−1)wKh/V, mean loss nwp/2 and
SD w√(np(1−p)/2). The largest absolute mean deviation was 1.52 analytical
SE across six frozen matching tests (limit five). At 1M the grouped and
unit expected losses are 41116.76 and 41117.13 with SD 614.29 and 194.26.
For four independent replicates the matching formula gives an analytical
SE of **307.15 members** for grouped records and **97.13 members** for
both unit matching and the independent sampled arm. These formula SEs
enter the five-SE check. The table and cross-law contrasts use empirical
SEs from observed scatter, which can be unstable with four replicates.

Initial omitted within-slot intensity N(w−1)K/(2V) is 0.092514 s⁻¹ for
w=10 and zero for individuals. The native one-node trial count is the
ceiling of the unit expectation with near-one acceptance. Its scatter is
very different. At 1M, grouped minus native loss was +445.25 members
(SE 219.22), unit matching −123.25 (51.33), sampled −11 (156.50).
The half-step changes and contrasts are descriptive. Sixteen independent
seeds per small clock and four at 1M miss the frozen minimum of 30.
No precision, variance parity, time convergence or physical accuracy claim.

## Baseline cost and limits

AMD Ryzen AI 9 HX 370, Linux 7.3.6-17-omarchy x86_64, glibc 2.44,
Python 3.12.12, NumPy 2.3.4, Warp 1.11.1. Host cuda:0 GeForce RTX 5060,
sm_120, 8151 MiB, driver 620.85.02, Warp toolkit 12.9. Warp init
310 ms, fresh CPU module load 891 ms, CUDA module load 284 ms, first
CUDA upload 72 ms. Warm wall times below include construction, draws,
transfers, synchronized execution, retrieval and diagnostics. Only cold
controls, cross-run comparisons, logging and hashing are outside. The
native observer and grid audit are charged. Medians [min, max] in ms,
rounded once from the raw job 2 observations.

| Arm | 20k, 4 s | 20k, 2 × 2 s | 1M, 4 s |
|---|---:|---:|---:|
| Grouped NumPy | 4.15 [3.70,4.63] | 6.60 [5.59,7.66] | 125.2 [123.9,129.2] |
| Grouped Warp CPU | 4.35 [3.79,5.39] | 6.89 [6.07,8.25] | 125.3 [121.2,128.7] |
| Grouped CUDA | 5.10 [4.33,5.93] | 8.33 [6.98,9.60] | 126.0 [123.0,128.4] |
| Grouped pinned | 3.92 [3.51,4.13] | 6.41 [5.69,7.15] | outside matrix |
| Unit NumPy | 25.94 [24.49,27.46] | 41.97 [39.20,44.79] | 1402 [1282,1556] |
| Unit Warp CPU | 26.78 [24.69,27.57] | 44.21 [40.47,46.17] | 1379 [1299,1463] |
| Unit CUDA | 26.81 [25.18,27.71] | 43.73 [40.79,46.87] | 1315 [1268,1447] |
| Unit pinned | 26.57 [24.82,27.99] | 42.43 [39.34,48.07] | outside matrix |
| Sampled | 14.81 [14.36,16.05] | 21.01 [18.66,26.35] | 773 [773,789] |
| Native | 24.24 [22.96,27.34] | 40.04 [36.10,42.75] | 1208 [1143,1270] |

At 1M, 50,000 grouped or 500,000 unit candidates were evaluated.
Phase medians in ms are rounded once from raw job 2 observations.
They are computed separately, so they need not sum to the median
total. Host checks dominate. No performance inference from kernel time,
different laws or these overlapping end-to-end ranges.

| Records and backend | Setup | Preflight | Draw and check | Upload | Kernel | Readback | Checks |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100k NumPy | 21.43 | 30.22 | 1.61 | — | 4.90 | — | 68.01 |
| 100k Warp CPU | 20.20 | 28.83 | 1.44 | 1.32 | 3.42 | 0.58 | 68.19 |
| 100k CUDA | 20.71 | 29.31 | 1.66 | 1.82 | 0.22 | 1.27 | 70.42 |
| 1M NumPy | 222.21 | 336.55 | 27.87 | — | 56.10 | — | 712.49 |
| 1M Warp CPU | 216.53 | 325.01 | 25.82 | 13.59 | 56.25 | 6.57 | 702.06 |
| 1M CUDA | 212.45 | 291.14 | 37.61 | 11.91 | 1.33 | 9.43 | 733.59 |

Job 2 took 37.510 s wall and 37.130 CPU s. Job 3 took 3.261 s wall
and 3.199 CPU s. Job 4 took 3.295 s wall and 3.265 CPU s. The three original
runs took 44.066 s wall in total, excluding queue waits and later checks.
Peak RSS of 890616 KiB includes the interpreter and runtime.
At 1M the host working-array reserve
was 2,072,870,912 bytes (1536 bytes/member for retained matched states,
schedules, outputs, transport, vector temporaries and copies plus 512 MiB).
The later native repair adds a detached box (32 bytes per record plus
24 bytes for density and air volume) and a copy of the random stream.
The box adds about 30.5 MiB at 1M within the host reserve. The job 2
times and peak RSS exclude this repair.
CUDA arrays use 88 bytes/record at full occupancy (32 state, 32 transport,
12 inputs, 12 results). The device reserve of 792,870,912 bytes includes
extra copies and 512 MiB scratch/context margin with pooling disabled.
Free VRAM before and after this tier was 7,761,756,160 bytes, so half
free exceeded the reserve. Snapshots are not peak measurements. Saved
study evidence including sources is below 1 MiB. No device RNG, resident
execution, cross-device seed guarantee, support change or release claim.
