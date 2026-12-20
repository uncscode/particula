# One CUDA flight

[The clock](cuda_clock.py) stops each [four-member box](design.md) at
its first event or observation. Supply a positive threshold and a
uniform in [0, 1). The returned films and gases precede any jump. No
random draws, merges, multiple-event paths or cost estimates enter this
check. A later path solver will need a common active prefix for growth,
transport and pair enumeration after each jump, with no dummy reservoirs
or self pairs. This implementation requires four active individuals.

## Method and limits fixed before the device checks

Use separate binary64 launches with one thread per box (1–33 boxes).
Record [accepted RK23 steps](cuda_growth.md) through the observation,
including all trial and step budget checks. Read cubic Hermite films and
vapor from those steps. Recompute [wet transport](README.md#wet-transport-and-event-timing)
from individual masses and additive volumes at each rate evaluation.
Integrate the scalar sum of the six distinct K/V rates in s⁻¹.

Within each growth step compare one trapezoid with two half trapezoids.
Halve on rejection. Accept the two halves if one third of the absolute
difference is at most rtol times their integral plus the fraction of the
flight duration times 0.01 × rtol × min(1, threshold). Bisect the first
crossing in elapsed seconds using the integral of the piecewise linear
rate. Require a hazard residual within 1e-13 of the threshold (relative)
and refine time to binary64 resolution or exact equality. At the
observation, a relative hazard tie within 1e-13 wins. These rules apply
to computed hazard. Physical ties require independent refinement.

Restart standalone growth from the input to the stop. Keep only this
accepted state, U, E and rounding bounds. Apply the same full two-phase
and direction checks as standalone growth. The four cores are read-only,
neutral and unit weight. At an event use the first instantaneous cumulative
probability strictly greater than the ticket in lexicographic order.
Otherwise retain the remaining threshold and the same uniform.

Refuse the batch on any missing stage, invalid reservoir or rate, lost
positive rate or hazard increment, unresolved debit, nonadvancing time,
zero total at selection, unresolved root or exhaustion. Allow 16,384
attempts per growth solve, 65,536 clock trials and 96 bisections per box.
Use smooth laws only. Manufactured time-dependent rates use absolute
seconds. The growth reversal fixture uses elapsed seconds.

## Deterministic acceptance checks

- Check constant, linear, changing-share and zero rates, observation ties,
  strict CDF boundaries, carry and a picosecond wait. Require times and
  residuals within 2e-13 relative plus 2e-15 absolute (s or dimensionless).
  Check exp(t) to 2e-8 s and require a smaller error at tighter clock
  tolerance. Compare dry equal spheres with the direct Brownian law to
  2e-12 relative. Reject invalid tickets, truncated launches, lost debits,
  inadmissible speculative tails and work limits.
- At 0.24 s use (2.6, 0.174), (4.7, 0.175) and (10, 0.5). Compare with
  [CPU flights](coupled.py) at growth/clock rtol 1e-11/1e-13. Use CUDA
  1e-8/1e-8 and tighten each separately to 1e-9. Require identical event
  classifications and pairs, with event tickets over 1e-4 from a CDF
  boundary and thresholds over 0.1 from final hazard. Check event times
  and non-event residuals to 2e-7 relative, individual films, vapor mass,
  both phase changes and each gross total to 2e-6 of CPU gross exchange.
  Apply the same limits across refinements. Frozen rates and stale thermal
  masses must change a selection. Compare the accepted endpoint with a
  standalone solve and check a split at 0.12 s.

Run from the repository root with Warp installed.

```sh
G5_REQUIRE_CUDA=1 python -m pytest -q -s -Werror --no-cov \
    studies/sd-g5/cuda_clock_test.py
```

On a GeForce RTX 5060 with Warp 1.11.1, the first two baseline stops
were (0, 1) at 0.08606910 s and (0, 2) at 0.15563849 s. The third box
retained (2.75382114, 0.5) at 0.24 s. The classifications held across
the refinements above. The largest checked mass difference was below
3.21e-9 of CPU gross exchange. Tightening only the clock reduced the
exp(t) timing error from 2.77e-9 to 1.73e-10 s (rounded). These small
fixtures do not establish accuracy near an unresolved physical tie.
