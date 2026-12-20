# Individual CUDA chamber paths

The [chamber](design.md) starts with four explicit, neutral, unit-weight
individuals A,A,B,B. Each box has its own gas, films, integer core counts,
clock and three supplied tickets. A dry control uses four A monomers.
This is a study reference for small deterministic checks.

## Checks fixed before execution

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
same active prefix. Each new race starts from the next ticket with
zero hazard uncertainty and retains the accumulated film allowance.
A non-event keeps both allowances, residual and uniform. With one
individual left, only accepted growth advances to each observation.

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
