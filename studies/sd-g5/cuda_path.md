# Individual CUDA chamber paths

The [chamber](design.md) starts with four explicit, neutral, unit-weight
individuals A,A,B,B. Each box has its own gas, films, integer core counts,
clock and three supplied tickets. A dry control uses four A monomers.
This is a study reference for small deterministic checks.

## Original reference checks fixed before execution

The 33-box limit and literal tickets below apply to the original
reference checks. See the [optimized timing protocol](timing_b2.md)
for the separate 256-path evaluation.

Use the [growth](cuda_growth.md) and [flight](cuda_clock.md) methods,
absolute scales and refusal rules. Use binary64 and both relative
tolerances 1e-8, at most 16,384 trials per provisional or accepted growth
solve, 65,536 clock trials and 96 root iterations per flight. Schedule
at most three mergers plus one flight per observation, 1–16 observation
times and 1–33 boxes. Reuse one segment history per box (3.875 MiB).
Keep the existing two-phase checks at every accepted growth step.
For each accepted interval before a merge check both phases separately
with the recorded rounding and 1e-9 times gross exchange. Require direction
on the first exchange and cumulatively at every jump and observation.
Add half a spacing per film addition only to the cumulative film allowance.
Require exact tags, individual debit, inert gas and merge replay. At zero
flux both gases and gross totals must remain unchanged.

Use only literal (threshold, uniform) regression tickets. Reserve fixture
namespace 0x47353346 and local IDs 0–32. No generator or pilot samples.
Repeat fixtures only for device, lane, schedule and fault checks.

- Wet paths at 0.24 s use (2.6, .174), (.4, .8), (.15, .3) and the
  same sequence with the first threshold replaced by 10 or by .3.
  Check multiple observations at .03, .06, .12 and .24 s. Compare with
  [CPU paths](coupled.py) at growth and clock tolerances 1e-11 and 1e-13.
  Require identical pairs, counts, tags and wet radius bins at 12, 15
  and 16 nm. Allow 2e-7 relative time error, and 2e-6 times cumulative
  CPU gross exchange for each film, vapor mass, both phase changes, U
  and E separately. Check continued growth of the sole remaining member.
  Compare zero kernel with standalone growth, and a dry A path with
  the direct Brownian rates to 2e-12 relative.
- Use a constant total rate of 1/s, shared equally by (0,2) and (1,3)
  at four, (0,1) and (1,2) at three, then entirely by (0,1). Use
  thresholds .125, .125 and .25 at uniform .5. Check observations at
  .03125, .0625, .125, .25, .5 and .75 s. Require rightward CDF
  selection at equality and post-merge observations, times and residuals
  within 2e-13 relative plus 2e-15 absolute. Check inherited uncertainty
  and refuse the [ambiguous wet split and CDF](cuda_clock.md).
- Check 33 lanes, reordered and isolated calls, varying initial gas
  and tickets. Require identical same-device outputs by ID. Omit or
  truncate each stage, including late and idle work. Reject an entire
  batch on any missing launch, unresolved path, exhausted solver,
  invalid provisional tail, incorrect merge, lost debit, changed inert
  gas, wrong ticket or incomplete observation. Retain work counts and
  the first failure. These fixtures give no ensemble or timing result.

### Dry rounding check

The first CUDA dry run refused the third jump. Its cumulative film
allowance was 80 minimum binary64 spacings instead of 79, with all
films still zero. Half a spacing at zero rounds to zero on its own,
but can round an odd multiple up if fused into an addition. Apply the
rounded half-spacing separately, explicitly adding zero for a minimum
spacing. Require exact agreement after each addition on both devices.
Keep all gates above, including exact zero gas changes and gross totals.

## Run and inspect a path

Run from this directory with Warp and the study dependencies installed.

```python
from cuda_path import paths

tickets = [(2.6, .174), (.4, .8), (.15, .3)]
path, = paths([0], [.03, .06, .12, .24], [tickets], device="cuda:0")
for frame in path.frames:
    print(frame.time_s, frame.pair, frame.tags, frame.gas_kg_m3)
print(path.flights["clock_work"])
```

Keep IDs with their ticket rows, including when changing batch order.
Each thread owns one box. The host schedules four separate kernels per
round and synchronizes after the final round. A provisional growth solve
must reach the next observation. The scalar hazard clock reads its dense
trajectory. The accepted growth solve starts again at the last committed
state and stops at the selected time. Finally, the collision stage reads
instantaneous rates at that accepted state and combines the two selected
individuals before marking any coincident observation.

The product replaces the lower index. The higher row is removed and
the unused suffix is cleared. Growth and Brownian transport use the
same active prefix. A jump consumes the ticket and resets its debit
uncertainty. The next race inherits the film and start-time allowances.
A non-event retains all three allowances, residual and uniform. With
one individual left, only accepted growth advances to each observation.

Each row of `flights` records the input ticket (threshold, uniform,
absolute hazard uncertainty and relative growth allowance), the stop
(elapsed seconds, residual and both updated allowances), the accepted
pre-jump films, vapor and interval U and E, and the resulting box.
`provisional` and `growth_work` count accepted steps and total trials.
`clock_work` counts quadrature trials and root iterations. The box
records cumulative gross transfers and film and gas rounding bounds
in kg. Gas order is inert then vapor in kg/m³. An event frame names the
pre-jump pair and shows the product. An observation has no pair.

Every scheduled round requires four ordered stage markers per lane,
including idle rounds. Before returning any path the host checks the
downloaded journal, including pre-jump exchange and exact replay of
every merge. A refused path raises `ArithmeticError` with its ID and
the batch journal in `records`. Host checks never steer a trajectory.
The error margins screen this smooth chamber only. They cannot certify
a physical tie or bound the error of a new law.

## Batch more paths on CUDA

The default `algorithm_mode="reference"` accepts 1–33 paths with Warp's
default launch geometry. It also supports explicit `device="cpu"` fixtures.
For 1–256 paths on CUDA, use
`paths(ids, times, draws, device="cuda:0", algorithm_mode="optimized")`.
Keep each ID aligned with its three tickets, films and gases. Results
follow input order. Each of the same four fp64 kernels runs in 32-thread
blocks, including a partial last block when needed.

Before allocating, the optimized mode checks free memory on that GPU
for the full growth history, 19 journal rounds, inputs, transfer copies,
12.5% slack and 16 MiB of overhead, leaving 2 GiB spare. This check
cannot reserve memory against other jobs. Insufficient memory, a missing
stage or a failed path rejects the batch without fallback.

The [batch tests](cuda_batch_test.py) compare reordered wet paths at 65
and 256 lanes and inject missing and truncated launches at every stage.
In a separate development check on an RTX 5060 with Warp 1.11.1, all 889
frames and 889 flight records matched exactly by field for 256 wet paths
at 0.24 s. For each ID from 70,000,000 through 70,000,255, draw one
exponential then one uniform from `PCG64([0x47354231, id])` and repeat
the pair twice more with the same generator.

After warming both modes, eight calls of 32 took 4.636 s versus 0.694 s
for one optimized call. Reversing the order gave 0.697 s optimized and
4.637 s reference. Synchronized times include transfers and host audits.
Warp pool usage peaked at 1,040,685,064 bytes across the check. These
two comparisons replay one baseline input set. The modes compiled
separately during warmup. Pool usage excludes non-pool device memory.
See the [four-schedule timing results](timing_idle_results.md) for the
separate comparison with scoring and the one-hour decision.

## Timing after a wet jump

A small error in the first jump time can change whether a second jump
precedes an observation. A new threshold is independent of the first
draw. The start time of its race still depends on the preceding solve.

For moving Brownian paths keep a separate time allowance `origin_s`,
initially zero. Write z for the incoming residual threshold, u for its
absolute numerical uncertainty, g for the updated relative film allowance,
c for clock rtol and ε for binary64 machine epsilon. For hazard x define

```text
B(x) = 4 c (x + 0.01 min(1, z))
δH = u + B(z) + (64 ε + 1e-13 + g) z
δt = δH / event_rate + spacing(absolute event time)
```

At each jump add δt in seconds to `origin_s`. Use the accepted pre-jump
total rate in s⁻¹ and the clock budget through the crossing. Using the
full provisional hazard here would charge the discarded tail. The
1e-13 term covers the clock's relative root residual.

At each later observation, H is the provisional flight's `hazard`.
With a nonzero start-time allowance, refuse if

```text
|z − H| ≤ stop[2] + 1e-13 z + B(H) + origin_s × end_rate.
```

Here `stop[2]` is the clock's numerical hazard allowance. The total
rate at the provisional observation, `end_rate` in s⁻¹, is the derivative
of accumulated exposure with respect to elapsed time for this autonomous
race. A shift in race start changes exposure by the opposite signed
amount to first order. Reevaluate this term at each observation. Keep
the same seconds across a split, outside the ticket error, so it enters
once and never gets divided by a small fresh threshold for pair selection.
The original clock checks still apply to stationary films and prescribed
constant rates. This diagnostic assumes smooth resolved rates and positive
crossing speed. It cannot bound nonlinear material errors or certify ties.

The host checks those margins from the journal without solving the path
again. Even at the final observation a positive-rate carry must debit H
strictly and retain the roundoff and applicable film allowances. A zero
kernel preserves the residual exactly. A film change or positive gross
exchange requires the growth allowance increment even at zero kernel.
At 1e-17 s, opposing transfers can be positive while each stored film
rounds back to its initial value.

## Absolute time and journal replay

The box stores absolute seconds as a rounded `time` and a signed
`time_low`. On an interior event, use compensated addition of elapsed
seconds to `time`. Combine its rounding remainder with the previous low
part and renormalize. Subtract both parts from the next observation
using a compensated difference. The resulting `duration` drives both
growth and hazard in elapsed seconds. This is valid for the autonomous
laws here. A non-event or an endpoint tie lands on the requested time
and clears the low part.

The signed correction and the wet uncertainty serve different purposes.
The correction preserves the represented sum through subsequent jumps.
It never changes a fresh ticket or its pair selection. The wet diagnostic
still allows one spacing for absolute timing. A jump must advance the
reported binary64 time. If an event rounds up to an observation while
a negative low part remains, finish that positive tail before recording
the observation. Consult the journal to distinguish such events from
exact endpoint ties. Compensated addition cannot recover integration
error or guarantee exact arithmetic for arbitrary inputs.

The host replays the high and low parts from elapsed times. It checks
the sign of the observation gap against the two-sided tie rule, requiring
a root only for an overshoot outside the window. Each event records six
instantaneous rates in s⁻¹ in the original lexicographic order. Check
active channels, total and the first cumulative share strictly above
the uniform, even if two mergers give identical products. This checks
internal consistency of reported rates without recomputing transport.
A sole survivor retains its finite start-time allowance and has zero
hazard, rates and race work.

## Reproduce the checks

From the repository root, require CUDA explicitly. The same fixtures
also run on Warp CPU.

```sh
G5_REQUIRE_CUDA=1 python -m pytest -q -s -Werror --no-cov studies/sd-g5/*_test.py
ruff check --no-fix studies/sd-g5/*.py
ruff format --check studies/sd-g5/*.py
```

With Warp 1.11.1 on a GeForce RTX 5060 and Warp CPU, each runtime
matched all 27 CPU frames across both grids. The maximum relative
event time difference was below 6.40e-10. The largest mass difference
was below 3.07e-9 of CPU gross exchange. With just the final observation,
the first wet path merged at 0.08606910, 0.11209262 and 0.14119845 s
and continued to take up vapor through 0.24 s. The dry film allowance
reached 79 minimum spacings on both devices. The 33-box checks matched
isolated and reversed calls exactly on each device. Each runtime
rejected all 12 skipped or truncated launches, both ambiguous tickets,
three exhausted work limits and the inadmissible provisional tail.

### Observation edges after a jump

Two additional [fixed ticket checks](cuda_path_test.py) originally gave
two jumps on both devices where the tight CPU reference gave one. At
0.24 and 0.08616909993404617 s the baseline second-race hazard gaps
were about 8.87e-10 and 4.22e-10. The local allowances were only
2.64e-10 and 2.46e-10. The additional timing terms were 4.51e-7 and
1.59e-7. Both devices now refuse both decisions at baseline, with each
tolerance separately tightened to 1e-9, and with a split halfway or
50 µs before the observation. These are unresolved cases.

Moving each second threshold by ±1e-5 gave the expected one and two
jumps respectively on both devices. A fresh threshold of 1e-9 still
allowed three jumps through 0.24 s. Removing a final positive debit,
its hazard uncertainty or a required film allowance failed the host
audit. The idle and stationary controls passed.

### Quarter-spacing decisions

With a constant total of 1/s and zero flux, take t = 0.125 s and
u = spacing(t). Supply t as the first threshold and 0.5 for each
uniform. With subsequent thresholds 10000.5u and 1.75u, the third
arrival is 0.25u after t + 10002u. With 10001.5u and 1.25u it is
0.25u before t + 10003u. Dropping the signed remainder at the second
jump reversed both decisions. Keeping it gave two and three events,
respectively, on Warp CPU and CUDA. All 11 fixed schedules matched
exact rational sums of the binary tickets, including observation
splits and ties. A jump rounding back to its starting observation
was refused.

The journal checks rejected a swap between identical dry products,
inactive rates, inconsistent root counts, lost motion allowances and
corrupted survivor diagnostics. Rate totals and the CDF use the same
left-to-right order. A compensated total can differ in the last bits.
