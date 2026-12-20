# One CUDA flight

[The clock](cuda_clock.py) stops each [four-member box](design.md) at
its first event or observation. Supply a positive threshold and a
uniform in [0, 1). The returned films and gases precede any jump. No
random draws, merges, multiple-event paths or cost estimates enter this
check. The single-flight interface requires four active individuals.
[Complete paths](cuda_path.md) reuse the device functions with a common
active prefix for growth, transport and pair enumeration after each jump.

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

## Amendment for short waits and observation decisions

The initial fixtures above missed two failure modes. Bisection from a
whole half-panel can exhaust 96 iterations resolving a tiny offset.
Also, a trapezoid error larger than the unspent ticket can change the
decision even at both clock tolerances. The following changes and checks
supersede the original crossing procedure. Keep the original limits,
growth and clock tolerances, tie window, budgets and other fixtures.

- Bracket the first crossing, starting with a bisection. Then seed the
  bracket with the stable inverse of the linear-rate integral. Use the
  endpoint rates and the fraction of the half-panel area spent to compute
  the speed at the root by interpolating squared rates. Divide spent
  hazard by the mean of the starting and root rates. Retain bisection
  fallback and the 96-iteration cap. Check the 1e-13 relative residual
  **at the returned elapsed time**, allowing rounding to a positive
  internal edge. Require forward progress from the flight origin.
- Integrate through the observation before deciding, keeping the first
  bracket. Screen both signs of the final hazard gap against the tie
  window plus 4 × (clock rtol × H + clock atol), 64 binary64 eps × H
  and, for evolving Brownian films, 8 × growth rtol × H. Refuse wet
  gaps inside the growth allowance. These conservative fixture margins
  are numerical diagnostics, without a global error guarantee.
- Within the screen, independently recompute hazard with compensated
  sums of two Simpson panels per accepted clock step. Compare with one
  Simpson panel. Budget the sum of absolute differences plus 64 eps × H
  and the growth allowance. Refuse if the uncertainty interval overlaps
  a decision boundary. Otherwise use the refined observation hazard and
  first bracket, scaling the local linear rates to its refined area.
  Both passes share the original 65,536-trial cap. No additional growth
  solve can certify a physical tie here.

At unit rate check 1e-21 and 1e-20 s, offsets just above 5e-7, 0.001535
and 0.524287 s, and both sides of the observation tie window. Require
2e-13 relative timing error with zero absolute allowance for short waits.
For H=t+t² check threshold 0.79916385836900006 to 2e-15 s absolute.
Check wet thresholds 2.9801168785702723 and 1.133352217367917e-5 at
uniform 0.5 against CPU flights with the original 2e-7 relative time
allowance and exact pairs. At both clock tolerances require exp(t) to
classify exp(1) − 1 at 1 s as an event and carry the original uniform
for a threshold 1e-12 higher, with residual error below 5e-14. Check
the earlier side too. Refuse ambiguous wet tickets on both sides of
the 0.24 s boundary, including 7.246178856, across the three original
tolerance combinations. Keep the one-iteration root veto and reject
exhaustion during refinement.

### Revised fixture results

Each clock step uses the width actually traversed in the growth segment.
Weighting by the proposed width instead accumulated enough rounding
error to miss the 5e-14 carry check at the tighter tolerance.

With Warp 1.11.1 on the RTX 5060, both curved checks kept a residual of
9.99867e-13 and uniform 0.2 for the later ticket. The exact ticket won
at 1 s. The two passes took 8,274 and 32,884 trials at clock tolerances
1e-8 and 1e-9 respectively. Both wet edge cases selected (0, 3) in two
root iterations at approximately 0.0986603125 and 3.75e-7 s. The last
bits can differ on Warp CPU. Both 7.246178854 and 7.246178856 were
refused across all three schedules. The clock cannot resolve those
physical near ties from a single growth trajectory.

## Amendment for resumed flights, selection and falling rates

The preceding observation check considered only the latest flight. A
resumed clock also inherits uncertainty from previous intervals. Use
the following procedure with the original limits and accuracy checks.

- Pass each non-event `Carry` directly to the next call, alongside its
  corresponding accepted state. Keep the remaining hazard, original
  uniform, absolute hazard uncertainty and accumulated relative growth
  allowance together, including when reordering boxes. A plain pair
  declares a fresh exact ticket. Rebuilding pairs from carry fields
  discards uncertainty and is unsupported.
- Include inherited uncertainty on both sides of the observation screen.
  Refine a curved residual before handing it off. Accumulate the existing
  roundoff and quadrature allowances plus subtraction rounding. Accumulate
  8 × growth rtol for each interval with film motion, even at zero kernel,
  and include that uncertainty when integrating Brownian rates. Refuse
  unresolved decisions. Preserve the ticket across an idle interval.
- For moving Brownian films, refuse uniforms within the cumulative growth
  allowance plus 4 × clock rtol, 64 eps and inherited hazard uncertainty
  divided by the residual threshold of an interior CDF boundary. These
  are diagnostic margins for this chamber, without a physical error
  guarantee. For changing linear shares retain the elapsed contribution
  when comparing against the uniform, including when the absolute time
  rounds to the observation. Keep strict equality on the right.
- Integrate over the represented distance between growth endpoints,
  preserving the original RK23 trial width for slopes and the exact
  final remainder. Use ordered compensated accumulation. Allow positive
  sub-ulp contributions after a bracket, retaining the existing checks
  on invalid rates, true underflow, lost debits and provisional growth.
  For a falling rate near the right endpoint invert the unspent area
  from that end and verify the original forward hazard residual.

Check exp(t) split at 1 s with thresholds exp(1) − 1 plus 1e-7 and 1e-8
at clock rtol 1e-8 and 1e-9. Require a carry at 1.000000036 and
1.0000000036 s respectively, within 5e-14 of the analytic residual.
Check multiple and idle intervals and reordered batches. Refuse the
ambiguous wet threshold 3.6242897688442595 split at 0.12 s before
0.12000003309188516 s and both wet boundary tickets above split at
0.23999 s. Refuse the wet CDF witness (2.6, 0.17418794677160773).
Resolve adjacent linear shares at and around a quarter and within
one absolute-time spacing. Check falling-rate timing against the
original 2e-13 relative plus 2e-15 s absolute criterion down to a
1e-13 hazard gap. Include post-crossing tails of 1e-12 to 1e-15 s.
At 0.24 and 1 s with wet growth and a unit clock, refuse uncertainty
at either tie edge and verify clear decisions inside and outside it.

After checking the adaptive scan, also integrate the prescribed affine
rates with one full-width trapezoid. Require agreement within 64 eps × H
before using that area to compute the remaining hazard. A one-bit error
in the sum over many panels can dominate the remaining area near zero
rate. This additional check uses only endpoint rates. Curved and wet
Brownian rates retain the adaptive integral. Every positive non-event
with nonzero exposure uses the refined integral for handoff.

### Resumed flight results

On the RTX 5060 with Warp 1.11.1 the two split exponential cases kept
uniform 0.2 and residuals of 2.1418520e-9 and 2.1418491e-10. All five
falling times matched the binary64 analytic checks. The adjacent share
test selected (0, 1) just below the quarter threshold and (2, 3) at
equality. The wet split and CDF witnesses were refused. For comparison,
the tighter CPU calculation left 1.1101e-9 at 0.12000003309188516 s and
put the CDF witness only 2.41e-12 above the first probability boundary.
The baseline wet non-event now carries 2.75382114514 with an estimated
hazard allowance of 5.80e-7. A refusal leaves the decision unresolved.

## Amendment for early restarts and shifted endpoints

A large post-crossing tail can erase the small area needed for backward
inversion. Also, an observation can lose the bit that decides a changing
share, and a rounded endpoint trapezoid can lose timing accuracy as the
rate vanishes. Keep the existing tolerances, uncertainty screens, work
caps and forward residual check. Supersede the affine area override above.

- Use the adaptive scan itself for all observation decisions and carries.
  Use forward inversion in the first bracket for wet and curved rates.
  Check early wet arrivals with fresh tickets and with the original
  state and carry at 0.12 s. Compare 3.624314 and three nearby tickets
  at uniform 0.2 with tight CPU flights to 2e-7 relative in absolute
  event time and require identical pairs. Vary the observation horizon.
- Only the prescribed falling affine rate has an additional reverse
  calculation. Cross-check an endpoint trapezoid against the scan to
  64 eps × H. Keep the low parts of endpoint differences, the mean and
  product through threshold subtraction. When the unspent area is smaller,
  invert it over the full interval from the right. Verify the result
  against the original adaptive bracket. Refuse inherited uncertainty
  that can exceed the timing allowance at the local falling rate.
  Check 8e-7, shifted starts including 0.3 and 0.5 + 2⁻²⁸, and ends
  0.99999999 and 1 s against high-precision times to 2e-13 relative
  plus 2e-15 s absolute. This specialization gives no general accuracy
  guarantee for a vanishing wet rate.
- Compare changing shares with compensated arithmetic at the actual
  observation as well as inside the interval. Check the quarter-second
  boundary and both adjacent binary64 values at uniform 0.75. Refuse
  an inherited interval overlapping the boundary both at 0.55 s and
  with a later observation at 0.65 s.

### Restart and shifted endpoint results

On the RTX 5060, all four wet tickets selected (0, 2) both fresh and
resumed. Each resumed time agreed across horizons, including
0.12000083587512987 s for 3.624314. The largest difference from the
tight CPU times was below 7.4e-11 s. The changing shares selected
(0, 1) immediately below 0.25 s and (2, 3) at and above it. Both
ambiguous split selections and both uncertain falling times were refused.

Adding a separate product correction failed three shifted CUDA checks
despite passing on CPU. Fusing the product and subtraction once kept
all four timing errors within 1.12e-16 s of the rounded high-precision
values. As a sensitivity check on Warp CPU, perturbing the adaptive
hazard by 32 eps relative changed the unit-rate carry beyond tolerance.
A 128 eps perturbation triggered the falling-rate cross-check.

## Amendment for late falling-rate observations

Rounding absolute time before subtracting it from one can turn an
observation tie into a carry. Also, a reverse solve over the full
interval can miss an interior panel boundary by a few spacings.

For the prescribed falling rate, subtract elapsed time from the initial
remaining time at interior quadrature nodes. Keep the supplied end at
the observation. Veto any completed scan differing from the compensated
affine integral by more than 64 eps × H, including ties and carries.
Keep the adaptive hazard for decisions and debits. Retain the original
bracket, residual, work and timing checks. No Brownian rates change.

At 0.999997 to 0.99999999 s, check thresholds 4.4999499999252315e-12
and 6.749924999887847e-12 against high-precision integration of the
binary inputs. Require the first to select (0, 1) at the observation
and the second to keep uniform 0.3 with an uncertainty covering the
residual error. Inject a 128 eps relative hazard discrepancy and
require refusal for both. Check interior panel edges with starts
0.3, 0.1 and 0 s, including the wet growth mesh, and two arrivals
starting at 0.999 s. Keep the 2e-13 relative plus 2e-15 s absolute
timing tolerance and the zero-rate selection veto.

### Low rates just before the last panel

Restricting reverse inversion to the last panel missed the original
timing tolerance when a very short panel followed a low-rate crossing.
Replace that restriction with a conditioning check. For the falling
fixture with smaller unspent area, compare 64 eps × threshold with the
right-hand panel rate times the timing allowance at the panel start
(elapsed seconds, a conservative scale). If the former is larger, use
the compensated reverse estimate to check time as well as hazard.
Invert backward only if that estimate lies inside the panel by more
than eight flight-duration spacings at both edges. Otherwise keep local
forward inversion. Refuse disagreement beyond the timing allowance.
Keep the bracket and 96-iteration cap. Check a 1e-12 hazard gap with
flight duration 0.524287 s plus 1e-12, 1e-8, 1e-6 or 1e-4 s, ending
at 1 s. Use the same high-precision time reference and tolerances.

### Late observation results

On the RTX 5060 the tie selected (0, 1) at 0.99999999 s. The later
ticket retained 2.2499749999626157e-12 and uniform 0.3. The residual
error was within its 6.48e-26 allowance. The committed fault tests shift
the first panel over 0 to 0.5 s. Separate Warp CPU and RTX 5060 checks
perturbed the scan directly over 0.999997 to 0.99999999 s. Both checks
refused the corrupted tie and carry. Across the nine added arrival
cases the largest error against rounded high-precision times was
below 4.45e-16 s. These tests use a
prescribed linear rate even when growth supplies the wet mesh.

## Amendment for rounded interior crossings

At an interior edge the accumulated hazard can round to the threshold
before the actual crossing. Only for the falling fixture within 64 eps
times the accumulated hazard, determine the side from a compensated
trapezoid up to the represented elapsed edge. Decide once per edge.
Use this comparison only to locate the first bracket. Keep the adaptive
integral for its local debit, residual check, observation decision and
carry. Keep all vetoes, tolerances and work limits.

Check starts 0.47571158579000006 and 0.4757127000000001 s at thresholds
0.13743917063641825 and 0.13743858647059995, plus adjacent thresholds.
End at 1 s with uniform 0.3. Compare with high-precision times to
2e-13 relative plus 2e-15 s absolute. In a separate 96-case check,
follow the 0.524287 s edge with tails of 1 through 32 times 1e-7 s.
Use the nearest threshold at the edge and both binary64 neighbors.
Require (0, 1) for the 93 interior events. The shortest tail gives
three observation ties with zero total rate and must refuse selection.

Warp CPU and the RTX 5060 both resolved the two arrivals at
0.9999985857978432 and 0.9999997000048997 s. All 93 interior times
matched the rounded high-precision values on both devices. The three
zero-rate ties were refused. The earlier CPU solver also refused 16
of those interior events. This check covers the prescribed falling
rate on the zero-growth mesh.
