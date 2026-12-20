# Checking CUDA uncertainty calculations on synthetic paths

This is a mechanics check of the [proposed comparison](design.md). Use
only constructed endpoints, literal indices and synthetic metric tables.
Keep the five unresolved joint bins in [the screen](precision_results.md)
and every other metric. No simulation, pilot replay, held-out draw, timing
ramp, cost estimate or scientific decision belongs to this check.

## Fixture allocation and checks fixed before device validation

Reserve 0x47353546 for literal fixtures. Group g = 0 through 6 uses
IDs 52,500,000 + 10,000g + i, 0 ≤ i < 10,000. Group 0 is the reference.
The other groups are collision first, growth first and symmetric, each
at the two finest levels in that order. Use the same sorted IDs across
the four variants of a group. Each row binds the entire path at the
declared endpoint, including the grid variant's two-clock trajectory.
Never resample frames. Use 0x47353542 only for synthetic resampling.
Philox4x32-10 uses key (namespace, group), counter (draw position,
replicate, rejection attempt, 0) starting at zero, and the first word.
Reject the incomplete final multiple of n, stop after 16 attempts.
A repeat of these counters tests identical inputs only.

Compare all 32 binary64 device observations with expanded individuals
and the original observer. Include unequal multiplicities, all three
composition classes, cumulative count and three species, wet edges,
overflow, both phase changes, gross U and E and a separate zero-exchange
control. Require exact discrete assignments, relative error ≤ 5e-14
for positive observables and absolute error ≤ 2e-36 kg for film gain.
Use fixed, unequal group sizes and independent direct means to check all
896 entries, signed offsets, resampled scales, paired shifts, shared
reference reuse and both interpolated ranks (absolute error ≤ 1e-10 in
allowance units). Check device random indices against integer arithmetic,
tile boundaries, partial tiles and both tails against sorted arrays.
Exercise absent and sparse support, constant columns and paired shifts,
ID, status, scale, nonfinite, memory and skipped-launch faults. Stop on
unresolved mismatches. Require synchronized cuda:0 on the RTX 5060.
Keep the attempts, counters, versions, hashes and failures privately.

## Tail resolution fixed before device validation

Keep simultaneous 95% two-sided Bonferroni percentile intervals. Each
tail probability p = 0.025/896 = 1/35,840. At 20,000 draws the expected
tail count is only 0.558. Require at least 1,000 expected draws per
tail and simultaneous Monte Carlo rank brackets within ±20% of expected
tail count with at least 99% confidence. Use B = 35,840,001, so linear
interpolation at (B − 1)p selects zero-based rank 1,000 from either end.

For X distributed as Binomial(B,p), the chance that a true conditional
bootstrap quantile lies outside one-based ranks 800 and 1,201 from the
corresponding end is bounded by P(X < 800) + P(X > 1200). With atoms,
use counts strictly below and at or below the quantile for the two
sides. The union bound over 1,792 ends is 7.42e-7, assuming independent
replicates. Dependence between entries is allowed. These are rank bounds,
not bounds on interval error in physical units or on sampling coverage.
Retain the outer and inner ranks. Hold if rank uncertainty can change a
decision. Small draws exercise indexing only. No run here can certify a
score even if its point estimates and every interval are inside limits.

## Workload for a separate cost measurement

1. Call [metrics_gpu.observe](metrics_gpu.py) on batches of 1–8,192
   already audited endpoints. Each slot carries its current integer
   multiplicity, A and B counts per member, and film mass per member in kg.
   Use zero padding. Supply the two gas lanes in kg/m³ and accepted U and E
   in kg per box. The 32 columns follow [pilot.observe](pilot.py), including
   the three overflow shares. Each CDF denominator is the full weighted
   count or species mass **within that path**. Average those path fractions.
   A zero C denominator is invalid. Use `check_zero` separately for audited
   no-flux controls, with the actual sum of allowed film merge roundings.
   Gas change, uptake and release must be exactly zero.
2. Build one [Sample](scoring_gpu.py) per group in `GROUPS` order.
   Use independent sorted int64 manifests and supply the recorded IDs and
   success flags for every variant. The caller must verify journals,
   configurations, clocks and stream identity before assembling these
   tables. Swapping observations while forging their IDs is undetectable
   here. Values have shape (paths, 4, 32). Use baseline, tighter growth,
   tighter hazard and added observation for the reference. Use baseline,
   collision-only, growth-only and cycle refinements in each cell.
3. Call `workload(samples, draws, prefix=..., first=..., rows=128,
   paths=4096)` with a newly allocated namespace and replicate range.
   Each group may have 2–350,000 paths. Supply up to 256 replicates and
   4,096 path positions **per tile**. One group draws one index per
   position, shared across variants and metrics. Partial sums use at most
   128 positions. All six comparisons reuse one reference draw. Replaying
   counters with a different tile shape preserves indices. Addition order
   can change the low bits. Never pool slices of a longer evaluation.
4. Include upload, synchronized stage checks, selection, download and
   cleanup in costs. Count endpoint observations and any upstream journal
   work separately. Each tail uses a fixed 1,201-value device heap per
   entry even for short calls. Final heap sorting and interpolation run
   on CUDA. The number of heap replacements depends on draw order and
   occupancy. Price this explicitly. `workspace_bytes` bounds explicit
   CUDA buffers with 1 MiB for small arrays. Also measure allocator,
   compiler, runtime and host memory. Admission defaults to 3 GiB of
   buffers and requires a further 1 GiB free. Recheck load externally.
   The caller owns the outer deadline, admission, logging and cleanup.

### Reading the arrays

The axes of `signed` are group, term and metric. For the shared baseline,
use the resampled reference minus the original reference (point zero).
For each other baseline use cell minus resampled reference. For all
perturbations and refinements use the mean paired variant minus its own
baseline. Normalize each draw by its own [full allowance](feasibility.py)
from the shared reference. A zero or nonfinite scale stops the call.
`summary` retains means in native units, minima, maxima and counts unequal
to zero and one, for four raw columns and then three paired differences.

`percentile` stores signed lower and upper endpoints. `distances` keeps
point minus lower and upper minus point. Compare the whole interval and
point with ±1 for the six baseline discrepancies and ±¼ for every other
term. `outside` uses the outer rank limits at B. Short runs have no rank
bracket or Monte Carlo bound. At B, require ordered brackets.
`rank_sensitive` indicates whether the interval check alone changes between
the inner and outer ranks. A point outside its limit remains outside
regardless of this flag. Hold on any rank sensitivity. Also
hold on fewer than 128 paths, collapsed intervals, unexplained constant
columns, absent or sparse support or any other unresolved uncertainty.
The sparse flag screens for fewer than ten values different from zero
or fewer than ten different from one. It cannot establish adequate support.
No flags constitute approval. `inference` is always false.

## Fixture results

On cuda:0, RTX 5060, driver 620.85.02, Python 3.12.12 and Warp 1.11.1,
the largest absolute discrepancy across 11 literal draws of all 896
contrasts was 1.69e-12 allowance units (two layouts, 5–11 and 257–263
paths per group). A 17-draw counter check agreed with the direct oracle
at two tile shapes. A separate counter exercised rejection. Both heap
tails matched sorted ranks on 3,203 synthetic values per column with ties.
The analytical binomial bound was 7.42e-7 and a looser Chernoff check
gave a bound of less than 1.11e-5.

### Additional guard checks

Review found that lane zero could credit a shortened launch. In a Warp
CPU probe, reducing the first index grid from (2, 3) to (2, 2) changed
350 of 896 percentile pairs. Each scoring stage now credits the last
expected coordinate in every dimension, using the intended active
tile sizes and buffer shapes independently of the submitted launch.
Check totals after synchronization per replicate tile. Observation
status remains per path. On the RTX 5060, all 15 shortened scoring
grids and a shortened endpoint grid were refused, including a reused
partial tile. Full omissions still fail. These checks do not detect
arbitrary interior corruption or compensating duplicate launches.

A pure A monomer with film `0x1.147dae3fc7035p-68` kg and the next larger
film gave count shares through 12 nm of 1 and 0.75 in `pilot.observe`,
reversed in a Warp CPU probe. The other A, B and B monomers each
carry a third of the remaining initial film. For the same two binary64
cube arguments, NumPy and
Python math cube roots differed by one spacing in opposite directions.
That difference alone can reverse the inclusive comparison. On the RTX
5060 before the guard, both counts agreed with the pilot. This is
device-specific evidence.

These supplemental checks were declared before validation under the
original literal namespace. Invert the additive-volume relation at
12, 15 and 16 nm for A, AAB and AABB respectively. Check the resulting
film and both adjacent films. Check separate flanks at relative radius
offsets ±128 machine epsilons. Preserve the inclusive predicate. Refuse
the entire batch if a computed radius is within 16 binary64 spacings of
any cut. This conservative screen allows room for intermediate rounding
and the observed cube root variation. It gives no universal error bound.
Never discard an ambiguous row or shift a cut. All nine near-cut cases
were refused and all six flank cases matched all 32 pilot metrics under
the original criteria.

Use plain NumPy arrays throughout. Reject masked records before reductions,
and fractions outside [0, 1]. Require binary64 for both control arrays.
Direct checks covered raw and paired means, extrema and support counts,
including a mostly-one fraction. Synthetic resampling also checked
replicates 211–227 against counter arithmetic on variable paths.

### Reproduction

From the repository root, use an idle RTX 5060 on cuda:0 and the same
Python environment as above. The host command includes admission time.

```sh
dev-run status
timeout -k 5s 300s dev-run heavy --wait 30 -- bash -ec '
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 G5_REQUIRE_CUDA=1
  export WARP_CACHE_PATH="$TMPDIR/warp" CUDA_CACHE_PATH="$TMPDIR/cuda"
  python -m pytest -q -s -x -Werror --no-cov studies/sd-g5/scoring_gpu_test.py
'
```

Retain any classification mismatch and stop for investigation.
The complete B-draw workload has not run. GPU cost, sampling coverage,
rare-bin precision, candidate accuracy and feasibility remain unknown.
