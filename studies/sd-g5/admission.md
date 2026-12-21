# G5d7 decision on the held-out comparison

**Refuse the freeze. Hold G5e–j for a separate decision.** A complete
conservative budget must pass before freezing a protocol. Even the smaller
simultaneous scenario needs **7,016.643 s for wet reference work alone**
under [S2](timing_s2.md). This is a planning rejection for this design
and device. It establishes no physical runtime floor. No held-out draws,
new stream reservations, candidate allowance, score or qualification.

## Reproduce the decision offline

Run from the checkout root with the development dependencies. The
[check](admission.py) uses published aggregate inputs and no device,
random draws or private files.

```sh
python -Werror studies/sd-g5/admission.py
python -m pytest -q -Werror --no-cov studies/sd-g5/admission_test.py studies/sd-g5/timing_test.py
```

The [CUDA](precision_results.md) and [original CPU](report.md) pilots
supply alternative **counts**. Both use CUDA timings here. Particle count
set the largest estimate in both 32-path screens. Eleven CUDA paths and
18 CPU paths ended with one survivor and the rest with two. The
[tests](admission_test.py) recover the [normal estimates](feasibility.py) as
`max(128, ceil((z × sample SD / (0.0025 × mean count))²))`, with upper
tail 0.025 / family for z. Family 1 is marginal only. Neither it nor the
128-path minimum can replace family 896. The two simultaneous counts
are planning scenarios. Future precision evidence may require different
counts. The [current scorer](scoring_gpu.py) caps each group at 350,000.

| Scenario | Reference N | Batches | Wet R (s) | Balance (s) | Conditional scoring (s) | S2 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| CUDA marginal | 52,176 | 204 | 1,660.551 | 1,759.720 | 3,152.469 | Unpriced |
| Original marginal | 75,560 | 296 | 2,409.427 | 1,010.844 | 4,514.568 | Unpriced |
| CUDA simultaneous | 220,575 | 862 | 7,016.643 | −3,596.372 | 20,379.516 | Infeasible |
| Original simultaneous | 319,433 | 1,248 | 10,158.667 | −6,738.395 | 33,811.573 | Infeasible |

Inputs are unrounded seconds from the completed [S2 report](timing_s2_results.md)
([budget source](timing_budget.py), ledger SHA-256 beginning `0148f649ce25`).
The compact replay assumes the published prediction checks passed. It
cannot assess new workloads. The positive budget control runs only
in the tests with invented costs.

- R = ceil(N / 256) × sum of four bounds. Each is 1.5 × slowest of
  three 256 fits. Fresh full and 13-path tail each passed one bound and
  their sum passed two. Charge tails in full. Include tickets once,
  transfers, observations, replay and audits. Validated mandatory wet
  work alone above 3,600 s rejects a scenario. Otherwise S2 leaves it
  unpriced even if conditional scoring exceeds the balance.
- Balance = 3,600 − R − O. O = max(30, admission) + 1.5 × (residual +
  controls + warmup) + 60 reserve + 5 grace = 179.728 s. This already
  includes cold compilation, matched checks and wrapper cleanup.
- Scoring uses exactly N and six groups of 128 synthetic paths, four
  variants each. Charge 1.5 × (fixed + ten-tile fill + 279,991 × later)
  using separate maxima over three 1,536-draw fits. The 1,681-draw checks
  and the 8,193-draw check at 52,176 passed. Do not add setup or finish
  twice, transfer this estimate to larger cells or treat it as a bound.

## What the subsequent measurements change

The [first candidate prediction](candidate_results.md) failed at 112.856
versus 110.652 ms before its tail. Keep that refusal. In the independent
[24-setting diagnostic](candidate_io_results.md) ([#2064](https://github.com/uncscode/particula/pull/2064)),
all 72 full, 72 tail and 72 pair checks passed. One 128-path dispatch per
setting sums to 2.119855200 s at fit medians. The limits sum to
2 × 2.204066197 + 24 × 0.010 = **4.648132394 s**, including archive work.
This prices a short prototype fixture. Unit weights, host tickets and
disposable batches leave weighted operation, resident RNG, rollback,
sustained cost and actual cell sizes open. The prototype used a study
proposal for pure-C Kelvin density. The [prepared density override](candidate_results.md)
remains untimed here.

A separate one-off shared RTX 5060 run on December 20–21, 2026 measured
the [optimized scorer](scoring_gpu.py)
at `2be93fbcde3dc49902408fe3b94cb0f860caf5e5` on [periodic inputs](timing_cuda.py).
The earlier attempt lost its launcher and stopped on competing compute.
Keep it separate. The fresh run started from zero, with 220,575 + 6 × 128
rows, 35,840,001 draws, 128 × 4,096 tiles and 280,004 checked boundaries.
Synchronized scoring took **13,432.19472 s** (2,668.22 draws/s), within
13,438.216 s from admission through launch exit. Another compute process
appeared in 37 of 670 progress samples. Duration and impact are unknown.
Excluding ten fill tiles and the partial tail only for drift, first and
last tenth medians were 47.820 and 47.662 ms (−0.33%). All tiles count
toward elapsed time. The closed receipt array has SHA-256
`5919d1768c49446942e7fb849743ae01bc1211ab16e34bb37a41f6e14da65f50`.

This single synthetic runtime supplies neither an upper nor a lower
bound for physical data. Even a hypothetical ten hours leaves only a
conditional 8,424.112 s at that shape after O, R and the S2 projection.
Do not add or substitute the overnight observation. Actual candidate
sizes would change both simulation and scoring work. Full output, joint
memory headroom and responsiveness also remain unresolved. The physical
window stays one hour.

## Proposal for review only

- Keep the [closed chamber and laws](design.md) at 0.24 s. Use binary64
  on the host RTX 5060, cuda:0, driver 620.85.02, CUDA Toolkit 12.9,
  Warp 1.11.1. At `2be93fb` use optimized [CUDA paths](cuda_path.py)
  with [growth](cuda_growth.py), [hazard](cuda_clock.py) and the separate
  [CPU oracle](coupled.py). Integrate current wet pair rates along growth,
  select at the crossing, debit one individual before an equal-time
  observation and carry unspent hazard past non-events. Keep the
  [solver limits and audits](precision.md). Pair baseline relative
  tolerances 1e-8 with growth alone tightened to 1e-9, hazard alone to
  1e-9 and an added 0.12 s observation at baseline tolerances.
- Keep coagulation C and condensation G independently callable. Compare
  CG, GC and G(h/2) C(h) G(h/2) at both finest levels. The prototype's
  128 and 256 cycles establish no convergence. At fixed outer step h,
  replace each C by two half passes or each G by two half calls, holding
  the other fixed. Separately halve h and double cycles. Each G takes four
  substeps. Refresh wet rates and use entering multiplicities for gas
  debit. C preserves gas and G preserves collision RNG. Check each alone,
  zero kernel and zero flux. Commit h once after all boxes succeed or
  roll back together. Assume no order of accuracy from symmetry.
- Retain all [32 endpoint metrics](pilot.py). Allow 1% of reference
  means for individuals per box and wet area (m⁻¹), 3% for the second
  wet volume moment (m³), 0.02 absolute for mixed fraction, count and
  A/B/C mass CDFs through 12, 15 and 16 nm wet radius and all joint
  count shares including overflow. Normalize within path. Allow 1% of
  the reference mean of (gross uptake + release) for each of vapor loss,
  film gain, uptake and release (kg/box). Keep separate phase, direction,
  inventory, inert and exact zero-flux checks.
- Preserve [simultaneous 95% intervals](scoring.md) over
  32 × (3 orders × 2 levels × 4 contrasts + 4 shared terms) = 896.
  Require signed points and entire intervals within full limits for
  candidate minus reference and quarter limits for reference uncertainty,
  each sensitivity and each paired refinement. Keep 35,840,001 whole-path
  draws, tails 0.025/896 and one-based ranks 800–1,201 from either end.
- All [five zero-spread bins](timing_s2_results.md) are structurally
  empty in this chamber. A mixed particle needs at least two 10 nm cores,
  giving a dry radius ≥10 × ∛2 ≈ 12.599 nm. It cannot enter the first
  bin through 12 nm. An A-only or B-only particle has at most two cores.
  Even giving it all the C in the box (initial film plus vapor,
  4.16 × 10⁻²¹ kg at 1,200 kg/m³) gives a wet radius of at most
  14.141 nm by additive volume. Neither pure class can enter (15, 16] nm
  or the overflow above 16 nm.
- The current scorer flags these zeros as sparse and their intervals
  as collapsed. Before a freeze, review an explicit rule for these five
  bins alone. Verify the [inventory bounds](admission_test.py) and exact
  zeros on every path in every variant. Retain all 5 × 28 = 140 terms
  in the family of 896 and require zero points and [0, 0] intervals.
  Hold on any violation, rank sensitivity, unexplained collapse or
  unresolved support. This proposal leaves the scorer unchanged.
- Before any future dispatch, audit disjoint namespaces against every
  old reservation, including unused ranges and failed attempts. Bind fresh
  streams to stable path IDs, independent of batching. Separate fixtures,
  development, timing, reference, six independent candidate cells and
  resampling. Pair only variants within group. Reuse one independent
  reference draw across cells per replicate. Keep clocks and metrics
  together. Recompute scales and contrasts per draw. Journal attempts
  before launch and verify identities, stage receipts and reopened
  observations by ID.

## Reopening criteria

First establish whether a separately reviewed reference change could
meet the necessary rate. At 220,575 even spending the entire balance
after O on wet work allows (3,600 − O) / 862 ≈ **3.968 s** per batch of
four schedules versus 8.140 s now. A short synchronized fit with
independent full and tail predictions could reject a proposed improvement
early. Scoring also needs work. Both the short projection and the long
synthetic observation exceed an hour at this fixture shape, without
bounding physical scoring. Keep scientific limits independent of timing.
A changed design needs separate review before data.

Require fresh development evidence for support and simultaneous sizes,
all 24 settings, physical scoring at the matching seven sizes and draw
count and remaining output. Reprice overhead for the actual pipeline,
including admission, cold work, controls, warmup, incremental setup,
residual work, cleanup, reserve and 5 s kill grace exactly once.
Historical O cannot cover new work by assumption. Verify source and
device identity, memory and progress. Only a complete, validated sum
≤3,600 s can support reconsideration. Start an outer timeout before
admission at ≤3,595 s plus 5 s kill grace. Stop on timeout, contention,
loss of progress, failed checks or any missing, duplicate, nonfinite or
mismatched record. Keep the first failure. No fallback, replacement,
exclusions, pooling, retries,
chained windows or partial score. Any later freeze and candidate work
need separate decisions and the implemented pipeline must be retimed
before any held-out comparison.
