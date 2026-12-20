# Can CUDA resolve both chamber effects?

This development screen uses the [four-member wet chamber](design.md)
unchanged. Compare the [individual CUDA paths](cuda_path.md) at 0.24 s
with growth alone. Each schedule has its own deterministic zero-kernel
control, ID 0 with three literal (1, 0) tickets. Retain accepted U and E
only. Use separate provisional growth, hazard, accepted growth and
collision stages, binary64, the original absolute scales, 16,384 growth
trials per solve, 65,536 clock trials and 96 root iterations per flight.

| Schedule | Growth rtol | Clock rtol | Observations (s) |
| --- | ---: | ---: | --- |
| base | 1e-8 | 1e-8 | 0.24 |
| growth | 1e-9 | 1e-8 | 0.24 |
| hazard | 1e-8 | 1e-9 | 0.24 |
| grid | 1e-8 | 1e-8 | 0.12, 0.24 |

## Allocation and stops fixed before sampling

- Use one NumPy PCG64 stream per development path, seeded by
  `[0x47353444, id]`, IDs 52,400,000–52,400,031 inclusive. Draw Exp(1),
  then uniform [0,1), three times per ID. Reuse only across the four
  paired schedules and the specified independent oracle checks. These
  streams exclude the dry runs, CPU pilot, reserved score and fixtures.
- Use PCG64 `[0x47353442, 0]` for resampling. Supply four raw 64-bit
  words per replicate from the host. CUDA extracts eight disjoint
  five-bit indices per word, least significant first, and averages the
  same 32 paths for both effects. Use 20,000 replicates. Sort signed
  binary64 means on CUDA and linearly interpolate the adjacent ranks.
- Require a free NVIDIA GeForce RTX 5060 on cuda:0 with ≥1 GiB free,
  one host thread per numerical library and an empty compilation cache.
  Check the process list and memory between calls. Allow 300 s from
  admission plus 5 s termination grace. Stop at 220 s inside the runner
  between batches. Synchronize around each paths call, including setup,
  transfers and the built-in replay in its elapsed time. Record overall
  wall time separately. No extrapolation.
- Flush the ledger and tickets before dispatch. Retain flight arrays,
  statuses, work counts, frames, phase residuals, margins, timings, source
  and evidence hashes privately. Keep the first failure or open attempt.
  Any refusal, missing, duplicate, nonfinite or invalid record, timeout,
  contention or failed check stops the screen. No retries, exclusions,
  replacements, pooling with earlier samples or held-out draws.

## Decision checks

First require the [growth](cuda_growth.md), [clock](cuda_clock.md) and
[path](cuda_path.md) fixtures on CUDA, including analytic sinks, reversal,
zero flux, changing shares, exact ties, dry direct rates and vetoes.
Check signed GPU reductions with synthetic data and reject ambiguous
journal copies that retain their branch or winner.

Compare each growth control to [G5c](coupled.py), reusing the tight
one-observation solve. Also compare the first two baseline wet IDs and
the first grid ID to G5c with those tickets. Use growth/clock tolerances
1e-11/1e-13. Require identical pairs, counts, tags and inclusive wet bins
at every frame, relative time error ≤2e-7, and absolute errors ≤2e-6
times cumulative CPU gross exchange for each film, vapor mass, both
phase changes, U and E.

Reopen the journals. Apply the path checks and [frame replay](journal.py)
to every control and wet path, including one debit per jump, inert gas,
neutral core counts, phase direction and separate 1e-9 gross budgets
with the specified rounding. For every wet race independently require
positive clearance using z, H, u, g, B and origin from the
[timing rules](cuda_path.md#timing-after-a-wet-jump). Write d = |z − H|,
a = 1e-13 z, e = stop[2], r = 64 machine epsilons and c = clock rtol.

- Require |d − a| > e and d > a + u + (r + g) H. Also require
  d > a + e + B(H) + origin × end_rate, even on the first race.
- Reconstruct cumulative origin in seconds and require each event to
  clear both clocks by more than that uncertainty. Check every visited
  positive, nonterminal CDF boundary through the winning channel.
  Require distance from the uniform > r + g + 4c + u/z.
- Compare pairs and before/equal/after classifications at both clocks
  through the first differing race. Stop on any difference, relative
  event time shift >2e-7, count change or changed final bin assignment.

Apply the [original metric definitions and allowances](design.md).
Keep signed means, path SDs and paired shifts. Require each of 32 absolute
mean shifts per perturbation ≤¼ allowance, including vapor loss, film
gain, U and E separately on the baseline mean U + E scale.

Use area reduction 1 − A/A_growth and extra net vapor sink S − S_growth
in kg per box. For each effect combine the outer limits of Student t
(31 df) and whole-path percentile intervals at 0.0125 and 0.9875.
Widen both ends by the largest absolute pathwise shift over all three
perturbations. Require the lower area limit ≥0.10 and the signed sink
interval to exclude zero. This two-effect screen cannot establish final
sampling precision, candidate accuracy or the cost of a full comparison.
