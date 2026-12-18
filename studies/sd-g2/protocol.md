# G2 • finite Brownian validation

Proposed pre-pilot protocol, 16 December 2026. The intended decision is
whether one finite, short-duration domain justifies a separate integration
review. There are no physical results here. This study adds no support to
the library. Start from the [G1 study](../sd-g1/report.md) on Particula
7f42fb97be5f95475838896c985c14348a95779f. Keep its package and study
trees unchanged. Run only on explicit request outside routine CI.

## Question and coverage

Does the matched GPU sampler reproduce specified means of individual
Brownian coagulation in the following closed box? The target is the
finite stochastic model. No comparison to an experiment is implied.

- One fixed box, 4,096 pure A spheres of radius 10 nm and 4,096 pure B
  spheres of radius 20 nm. Material volumes are in the ratio 1 to 8.
  Both densities are 1,400 kg/m³, both charges zero. No other species.
  Initial concentration 10¹³ m⁻³, volume 8.192 × 10⁻¹⁰ m³. Isothermal
  air at 293 K, 101325 Pa, unit collision efficiency. Observe at 20 and
  40 simulated seconds. Do not simulate the former 4 s or equal-radius cases.
- Alternate A and B records. All initial multiplicities in a trajectory
  are 1, 2 or 4. Each grouping begins with exactly the same inventory.
  Each has independent 16, 32 and 64 pass trajectories with h = 40/passes.
  The 16-pass result diagnoses discretization. Both finer schedules and
  all three initial multiplicities must pass together. Report signed
  differences between adjacent time levels at fixed weight and between
  each grouping and unit weight at fixed level. These differences are
  descriptive. Make no claim about a convergence order.
- Use G1's fp64 CUDA pass with host matching, generator, transport,
  pre-draw 0.25 admission and diagnostics. CUDA computes selected rates,
  probabilities, acceptance and weighted updates. Require actual cuda:0,
  successful synchronization and the G1 per-pass conservation checks.
  Require exact total number debit, neutral charge, cumulative species
  and material-volume drift at most 2 × 10⁻¹², at least ten events and
  at least 1% loss by 40 s on every trajectory. Report accepted pairs,
  unequal-weight events, minimum effective count, maximum weight, active
  slots, bound, maximum p and time integral of omitted same-slot intensity.
  A safety stop invalidates the cohort. Preserve the failing ID and reason.
- Use one independent continuous-time reference cohort. Count all
  unordered pairs by integer monomer compositions. Include same-type
  pairs, use exponential waiting with total hazard and select one pair
  in proportion to K/V, rebuild after every event. Include a jump exactly
  at an observation time. Use separate SI constants, a rationalized
  collection length and two resistances in series. The lumping preserves
  the individual rates because equal compositions have identical partners
  and products. No time or size mesh. Usual random-generator and fp64
  assumptions apply. Do not claim a proof of the machine distribution.

## Metrics and thresholds

Compute the two-clock vector for every trajectory. Use arithmetic means
of within-path fractions including random denominators. For a relative
contrast use the ratio of cohort means minus one. For an absolute
contrast subtract reference mean from candidate mean.

- Total physical count and sum of spherical areas within 1% relative.
  Sum of squared particle material volumes within 3% relative.
- At 11.5, 13.5, 15, 19.5 and 20.4 nm use inclusive number, total
  material mass and individual A and B mass CDFs. Divide by the entire
  corresponding inventory. Check six neutral number bins including
  overflow and mixed number fraction. Require absolute errors ≤0.02.
  The lower four B CDFs are exactly zero since B first appears at 20 nm.
  Check these zeros on every path and exclude only these constants from
  standardization. Non-neutral members, absent material or an unexpected
  flat sampled field block qualification. Membership in the mixed class
  includes both 10% boundaries. Use exact integer material units after
  checking mass reconstruction, including A to B volume scaling.
- Also require relative errors ≤10% on **changes** from the common
  initial number, area, second moment and mixed fraction. Use positive
  losses for number and area and positive gains for the other two.
  A nonpositive reference change or invalid denominator blocks use.
  This prevents a small change being hidden by the initial inventory.

## Precision and execution

Use distinct PCG64 streams from integer seed vectors
[0x47324201, phase, weight, passes, id] with phase 1 for pilot and 2
for scoring, zero-based IDs, and (0,0) for reference. No development
rows may enter these cohorts. Arm order is reference first, then weights
1, 2, 4 with 16, 32, 64 passes each. Retain every attempt. No retries of
a physical cohort, substitution or post-hoc selection.

1. Pilot exactly 32 paths per arm. Retain timing, activity and failure
   information, field spreads, sample-size and cost decisions only.
   Do not display or save pilot means, signed contrasts or paths.
   Take a shared reference size R from 1024, 2048, 4096 and a common
   candidate size n from 256, 512, 1024. Pick the first R that meets the
   reference test, then the first n that meets all comparison tests for
   the two fine schedules. If either fails stop. No adaptive additions.
2. For each endpoint let a,b be candidate and reference pilot means
   and s,t the sample SDs. For an absolute contrast use SE² =
   s²/n + t²/R. For a relative contrast use SE² =
   s²/(n b²) + a² t²/(R b⁴). Require four SEs no greater than half
   the tolerance. Require four reference SEs (t/√R, divided by b
   for relative fields) no greater than a quarter of the tolerance.
   Reference and candidate streams are independent.
3. One 3,600 s admitted wall budget for all stages. Charge development,
   startup, failures, transfers, synchronization, results and analysis.
   Pre-reserve each launch, enforce a hard timeout with kill margin and
   charge a lost end in full. One foreground numeric thread. Development
   capped at 300 s, pilot at 240 s. Estimate a score reservation as
   ceil(120 s + 1.5 times the sum of each pilot arm's largest elapsed
   path time times that arm's score size). Include path logging in timing.
   Admit only if within 40% of remaining time. Include the bootstrap
   and writes in that reservation. Use compact per-path summaries,
   no pair histories. At most 16 KiB per trajectory plus 16 MiB overhead,
   with a 256 MiB aggregate cap and prior usage counted. Require host
   working memory below 4 GiB and device below both 4 GiB and half free.
   Refuse an unpriceable or incomplete campaign. No spending to fill time.
4. For scoring, resample entire trajectories independently per arm,
   preserving both clocks and all observables and using a single shared
   reference draw per resample. Use 16,384 ordinary bootstrap resamples,
   independent PCG64 vectors [0x47324202, weight, passes], 64 at a time.
   Recompute all contrasts, including change ratios. Take each resample's
   maximum absolute deviation from the observed estimate divided by the
   fixed score-sample delta SE above, across the six gated arms and all
   gated fields and clocks. Include reference-only deviations from
   observed reference means scaled by their own SE in that maximum.
   Require finite nonzero SEs and valid denominators. Use the 97.5th
   percentile with higher order statistic, retaining the original
   half-family error allocation despite testing one case. Multiply by
   the original SEs for simultaneous half-widths. This is an approximate
   bootstrap with a nominal family target of at least 95%.
5. Require complete intervals inside the gates, and simultaneous
   reference half-widths inside one quarter of each tolerance. Report
   discrepancies, insufficient precision, resource exclusions and
   implementation failures separately. Verify controls, coverage and
   evidence independently before an integration decision.

A positive finding would apply only to the given initial inventory,
conditions, schedules, clocks, weights and observables. It would not
qualify repeated windows beyond 40 s, other initial distributions,
extremes or rare tails, dynamic charge, variance, water coupling,
device RNG, performance or the earlier broad CPU campaign. Any
production integration requires a separate review of the measured
domain, unsupported inputs, cumulative time, rollback and continuation.
