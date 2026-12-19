# Dry Brownian means in the optimized eight-box batch

**All 360 simultaneous intervals fit their limits, but 231 excluded
zero across 26 of the 30 fields.** There were 118 such intervals at
20 s and 113 at 40 s. These totals count the prespecified comparisons.
They share a common reference, and each trajectory contributes multiple
measurements at both times. Some fields are exact functions of others.
For example, particle loss equals 8,192 minus the remaining particle
number, and the fraction in the second size bin equals the difference
between the cumulative number fractions at 13.5 and 11.5 nm. A single
offset can therefore appear in several intervals.

The pattern is consistent with faster coagulation in the resident run.
Where intervals excluded zero, particle number, surface area and the
fraction of particles with radius ≤ 11.5 nm were lower, while mixed and
overflow fractions were higher. Among the four changes from the initial
state, the largest relative offset was +3.09% for the gain in mixed
fraction at 20 s (weight four, 32 passes), within the ±10% limit.

## Particle number

All six intervals for particle number lay below zero at 40 s. The mean
shortfall was 11.99 to 23.35 members per box. At 20 s five particle
number intervals lay below zero. Only the interval for weight four
and 64 passes included zero.

The continuous-time individual reference averaged 6,555.749 members at
20 s and 5,459.919 at 40 s. The table gives resident minus reference as
a percentage of the reference mean, with simultaneous intervals. The
number limit was ±1%. The last column gives the signed difference in
physical members per box.

| Initial weight | Passes over 40 s | 20 s | 40 s | Members at 40 s, difference |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | -0.270% [-0.400%, -0.139%] | -0.327% [-0.501%, -0.153%] | -17.84 |
| 1 | 64 | -0.213% [-0.349%, -0.078%] | -0.220% [-0.398%, -0.041%] | -11.99 |
| 2 | 32 | -0.310% [-0.482%, -0.137%] | -0.428% [-0.645%, -0.210%] | -23.35 |
| 2 | 64 | -0.256% [-0.420%, -0.093%] | -0.321% [-0.530%, -0.112%] | -17.52 |
| 4 | 32 | -0.300% [-0.534%, -0.066%] | -0.389% [-0.676%, -0.102%] | -21.26 |
| 4 | 64 | -0.225% [-0.464%, +0.013%] | -0.317% [-0.603%, -0.032%] | -17.31 |

At each weight, the 64-pass estimate of particle number was closer to
the reference at both clocks. At 40 s it exceeded the 32-pass mean by
5.86, 5.83 and 3.95 members for weights 1, 2 and 4 respectively.
Both heavier groupings had lower means than unit weight at each
schedule. These descriptive differences
cannot establish convergence order or isolate grouping, time step and
transport lookup effects. The cause remains open. A matched CPU and
GPU comparison could help distinguish a difference between implementations
from a bias common to both. More samples may narrow the intervals while
leaving the offset.

## Reading the evidence

This was a closed [G2 box](../sd-g2/protocol.md) with 4,096 pure A and
4,096 pure B spheres of radii 10 and 20 nm, respectively. Both materials
were neutral at 1,400 kg/m³. Only Brownian collection operated in
8.192 × 10⁻¹⁰ m³ of air at 293 K and 101325 Pa. Each trajectory contributed
both observations. The [fixed design](collection.md#fixed-design) gives
the initial slot order, PCG64 streams, ID ranges and schedules. The run
used the previously selected sizes, with no new pilot or 16-pass arm.

[Metrics](metrics.csv) gives one row per setting, clock and nonconstant
field. The first 60 rows (`w=0, passes=0`) describe the shared reference
of 1,024 paths. Each of the six resident settings has 256 paths.
`mean` and `se` are the cohort mean and its sample standard error in the
field's units. `number` counts physical members per box, while `count_*`
gives cumulative number fractions. Area is in m², the sum of squared
material volumes in m⁶ and fractions are dimensionless. See the
[field definitions](../sd-g2/observables.py) for inclusive radii in nm,
composition, bins and overflow. Four lower B mass CDFs were exactly zero
on every path at each clock. Only these constants were excluded.

- Form each interval as `signed_error ± simultaneous_halfwidth`. Compare
  `abs(signed_error) + simultaneous_halfwidth` with `limit`. Relative
  errors are fractions of the reference mean. Limits are 0.01 for
  particle number and area, 0.03 for the second volume moment and 0.10
  for changes from the initial state (losses in particle number and area,
  gains in second moment and mixed fraction). CDFs, number bins and
  mixed fraction use absolute differences with limit 0.02.
- Reference rows are centered on zero and already carry quarter limits.
  All 60 passed. The largest width used 31.59% of its allowance. The
  closest candidate interval used 67.64% of its limit. Both occurred
  for number at 40 s, the latter at weight four and 32 passes.
- The [analysis](../sd-g2/inference.py) used 16,384 whole-path bootstrap
  draws with PCG64 seeds `[0x51443101, weight, passes]`. Each draw shared
  one reference across all arms. For each draw the analysis took the
  maximum absolute standardized deviation over all 420 coordinates.
  The 97.5th percentile of these maxima, rounded up to the next observed
  value, was 3.7578951659268505. Multiplying the original delta standard
  errors by this value gives the half-widths. G2 targeted at least 95%
  simultaneous coverage and allocated half the 5% error budget to this
  case. Bootstrap coverage is approximate.

## What ran on 18 December 2026

The measured source was [fc34422](https://github.com/uncscode/particula/commit/fc344220b1bdc9ed49a0ae57eef6344cc315bdfb).
The launch checks, loaded module hashes and provenance record identify
the checkout's Particula 0.5.0 despite stale 0.2.14 distribution metadata.
The package tree was `0c72e5114e1800bd8ff2e5e6800774ab1f33205b`.
The run used CPython 3.12.12, NumPy 2.3.4, Warp 1.11.1, CUDA toolkit
12.9 and driver API 13.5 on an RTX 5060 (sm_120, cuda:0).

1. The CPU [individual wrapper](../sd-g6/time_paths.py) called the
   [continuous-time solver](../sd-g2/finite_box.py) in a separate job
   with 2,797,651 jumps. Its elapsed upper bound was 109 s.
2. After separate device, historical control and unscored smoke checks,
   the [resident implementation](../../particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py)
   ran 192 synchronized batches of eight boxes in optimized mode with
   default lattice and pools. This second main job included compilation,
   collection and scoring against the saved direct paths. Its elapsed
   upper bound was 40 s. The two jobs each allowed 420 s with a 5 s kill
   margin. Their workloads and sample sizes preclude a speed comparison.
3. Separate offline stages checked the bootstrap by direct indexing on
   the same draws and summarized diagnostics. The original runner used
   G2 with its candidate list restricted to the six fine arms. The
   [offline scorer](dry_score.py) and [collector](collection.md) came
   later. The original runner recorded attempts in stage logs, checked
   input hashes in memory and wrote separate journals. The later
   collector writes a structured audit including input hashes and
   publishes one journal, with scoring separate. The original smoke
   used eight excluded IDs from 23000000. The later smoke uses different
   IDs and adds a direct path. All 2,560 scored paths were
   accounted for without retries or substitutions. No full run of the
   later collector is claimed here.

[Observed diagnostics](observed.csv) summarize each set of 256 snapshots.
Accepted pairs, minimum events, minimum member loss and maximum fraction
of the random pool consumed are cumulative to the indicated clock.
At 40 s there were 2,839,058 accepted pairs in total, at least 873 per
path and at least 2,558 members lost per path. One weighted event can
remove several members. Active slot extrema, maximum weight and minimum
effective slot count (squared total weight divided by sum of squared
weights) refer to returned states. The lowest effective count was
1,754.55. Maximum reported array allocation was 78,560,680 bytes per
batch. Peak device memory was unmeasured.

At both boundaries the original runner checked status, integer tags,
active and empty slots, exact number debit and both monomer inventories.
Maximum relative species mass and material volume drift was zero at
fp64 resolution against a 2 × 10⁻¹² limit. Snapshot charge is zero by
construction. The final PCG64 core matched the raw-word cursor. These
checks cannot verify every ticket or cached half-word. The device guards
were enabled and none stopped a path. The record lacks independent
per-pass probabilities, admission bounds, unequal-weight event counts,
omitted same-slot intensity and within-segment minima.

## Offline regeneration

The repository includes the aggregate tables. The original archive and
raw journals remain local to the study workstation and are unpublished.
Use a clean Git checkout containing this report, Python 3.12.12, NumPy
2.3.4 and pytest. Run the applicable blocks in order in one Bash script
from the repository root so the environment settings carry over.
The script uses one numerical thread and exits on failure. Neither
check launches trajectories or requires CUDA.

**Without journals**, verify the frozen study and run the aggregate
checks. They recompute all signed contrasts, delta widths given the
recorded critical value, limits and decisions, check the particle number table
and restore the original audit and diagnostic CSV digests. They cannot
recover path data, re-estimate the bootstrap critical value, establish
runtime provenance or independently verify conservation and stream use.

```bash
set -eu
(cd studies/sd-g2 && sha256sum --strict -c SHA256SUMS)
export PYTHONPATH="$PWD:$PWD/studies/sd-g2:$PWD/studies/sd-resident:$PWD/studies/sd-g6"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
python -B -m pytest -q -Werror studies/sd-resident/tests
```

To regenerate all 420 audit rows including endpoints and fractions of
limits used, expand the checked aggregates. The final digest must match
`METRICS` in [dry_results.py](dry_results.py).

```bash
mkdir -p .artifacts
python -B - <<'PY'
import csv
from pathlib import Path
from dry_results import expand, table

with Path("studies/sd-resident/metrics.csv").open(newline="") as source:
    audit = table(list(expand(csv.DictReader(source))))
with Path(".artifacts/dry-audit.csv").open("xb") as output:
    output.write(audit)
PY
sha256sum .artifacts/dry-audit.csv
```

**With the original archive**, set `ARCHIVE` to its root. Verify
the manifest and every listed file, including the [pinned journals and
score](collection.md#verify-a-replay-against-the-original-record).
The two Git checks below pin the G2 study and offline scorer. If either
fails, use a clean revision containing this report and the matching
objects before claiming exact regeneration. Changes to the package or
G6 wrapper alone do not affect offline scoring. The [physical replay
protocol](collection.md#run-from-the-checkout-root) requires all four
[input pins](dry_collect.py) to match.

```bash
(
  cd "${ARCHIVE:?set ARCHIVE to the original archive root}"
  echo 'c8a74f7c950d5e6872de2a60b5f9b3254830702fbe96efb7f86a362b50459fd0  SHA256SUMS' | sha256sum -c -
  sha256sum --strict -c SHA256SUMS
)
test "$(git rev-parse HEAD:studies/sd-g2)" = 809f38a24d44263195d5fc6bda9e61bff7a2b7d2
test "$(git rev-parse HEAD:studies/sd-resident/dry_score.py)" = ea6be0a51cd1a291130be504e5d36070fe4efa23
```

Use a new output directory. The [regenerator](dry_results.py) needs
only the two pinned journals to reconstruct the aggregates. It checks
their bytes, supplies the direct arm and protocol clocks, checks particle
losses and CUDA IDs, settings and clocks, and passes both reductions unchanged
to the scorer. It requires the original SHA-256 digests of the serialized
score, full audit table and diagnostic table before writing. A pair of
journals alone cannot authenticate the other execution records.

```bash
mkdir -p .artifacts
out=.artifacts/dry-regenerated
python -B -Werror studies/sd-resident/dry_results.py "$ARCHIVE" "$out"
cmp "$out/metrics.csv" studies/sd-resident/metrics.csv
cmp "$out/observed.csv" studies/sd-resident/observed.csv
```

The offline reconstruction matched all three original files byte for
byte, including the 360 signed intervals and 60 reference widths. The
published tables use LF and omit redundant audit columns restored by
`expand`. Treat any discrepancy as failed reproduction, even if the
limits still pass. Rescoring or replaying these streams adds no new
independent observations.

This evidence covers only the specified dry finite-box means at 20 and
40 s. It does not establish variance or tail accuracy, agreement on
other runtimes or batch sizes, longer runs, wet coupling, experimental
validity, performance or suitability for a public default.
