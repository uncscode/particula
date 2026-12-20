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
