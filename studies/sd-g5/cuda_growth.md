# Four-member CUDA growth check

[Standalone growth](cuda_growth.py) advances one isolated box per thread.
Use the [chamber](design.md) and [flux law](README.md#illustrative-flux-law)
unchanged. In 4e-16 m³ at 293 K and 101325 Pa the neutral A,A,B,B spheres
have unit weights, 10 nm dry radii and 1e-21 kg films. Gas starts at
[1e-6 inert, 4e-7 C] kg/m³. Core masses are fixed. At every stage all
members see the same finite vapor, with current additive wet volumes,
mole fractions, Kelvin curvature and Fuchs–Sutugin correction. No heat
feedback, sources or collisions enter this calculation.

## Acceptance criteria fixed before running

Use binary64 Bogacki–Shampine RK23. Control the largest embedded error
divided by atol + rtol × max(old, new) for each variable. Use rtol 1e-8
and 1e-9 with atol = 1e-5 × rtol × starting C inventory + 1e-40 kg,
dividing by volume for vapor. Start at min(duration, 1e-6 s), halve
rejected steps and double after errors below 1/8. Stop after 16,384
attempts. The whole requested interval must succeed. Only accepted
weights (2, 3, 4)/9 contribute to U and E, after splitting the signs
of **individual** fluxes at each stage.

Require finite nonnegative trial reservoirs, forward progress, monotone
gross totals, exact inert gas and completion for every path. Check each
accepted exchange and the full interval against the
[two phase budgets](README.md#illustrative-flux-law).
Each phase allows 1e-9 × (U + E) plus
half a spacing per updated reservoir in kg. Require the direction of
each phase over the interval when |U − E| exceeds that relative allowance.
No film additions occur. Reject partial launches, exhaustion, lost debits,
wrong lanes and nonfinite output. Test a negative intermediate film,
unchanged loaded boxes at zero flux, reordered and partial batches,
and detect stale vapor, swapped composition and net-only accounting.

- Over 0.24 s use manufactured sinks kᵢ/V = (5, 10, 15, 20) s⁻¹ on
  bare cores. Compare positive residual vapor after 12 e-folds, individual
  gains and gross uptake to the exponential solution within 2e-6 relative.
  Require smaller residual-vapor error at tighter tolerance and exact E = 0.
- Over 1 s apply (1 − 2t, −0.5, 0, 0) × 1e-22 kg/s with t in seconds.
  Require U = 0.25 and E = 0.75 in units of 1e-22 kg, and both phase
  changes and member increments within 2e-7 of that unit.
- At 0.24 s compare each film, mapped vapor in kg, film gain, vapor
  loss, U and E separately to [CPU growth](growth.py) at rtol 1e-11.
  Check both relative tolerances and two 0.12 s intervals at baseline
  (sum the two accepted gross totals). A hazard-only change repeats the
  baseline here. Require differences from the CPU and across refinements
  ≤ 2e-6 × CPU (U + E) per quantity. Check a second asymmetric chamber.
  These are fixture limits, without a global integration error guarantee.

## Read an accepted step

`grow` returns four films, both gases in input order and U, E as in
`growth.py`. It also returns separate film and gas rounding allowances
in kg and counts of accepted and attempted steps. Each call starts time,
U and E at zero. For autonomous wet, zero and sink laws, restart with the
endpoint films and gases and the original cores. Add gross totals across
completed calls. The reversal fixture depends on elapsed time. Two 0.5 s
calls repeat its first half and therefore differ from one 1 s call.

On device, `_trial` returns the proposed increment, embedded error,
start and end derivatives and validity flag. The device state omits
inert gas. Use the derivatives for cubic Hermite interpolation of films
and vapor only after acceptance. For a shorter interval solve again
to its endpoint and discard the provisional tail, including its U and E.

## Endpoint and failure checks

If adding a proposed step rounds to the endpoint, integrate the full
remaining duration before testing the error. A rejected step still halves.
Refuse a step that cannot advance time or whose halved remainder still
rounds to the endpoint. Fixtures cover 3 and 5.25 µs intervals, signed
zero, exact powers of two and four accumulated rounding allowances.

Compare every row of a 33-box batch with its own isolated solve. Both
truncated and skipped launches must fail. The manufactured `lost_debit`
sink omits vapor loss and must fail the device budget on its first trial.
A separate tiny sink checks the full-interval direction test on the host.

## Reproduce

With Warp installed, run from the repository root on CUDA device 0.

```sh
G5_REQUIRE_CUDA=1 python -m pytest -q -s -Werror --no-cov \
    studies/sd-g5/cuda_growth_test.py
```

Without the flag CUDA tests may skip on hosts without a device.
The same fixtures also run explicitly on Warp CPU. On a GeForce RTX 5060
with Warp 1.11.1 and CUDA Toolkit 12.9 the largest wet endpoint difference
across the two boxes was 3.70e-9 of CPU gross exchange at baseline and
4.22e-10 or less with tighter growth. After 12 e-folds relative vapor
error fell from 1.28e-7 or less to below 1.58e-8. Growth alone cannot
establish a collision trajectory or its GPU cost.
