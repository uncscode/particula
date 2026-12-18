# Dry timing protocol

This protocol precedes profiling. Its purpose is to estimate the cost of
returning the same dry observables with the final implementations. It
cannot establish a general speedup or a physical ranking.

## Eligibility and error

Use the complete [G2 initial state and mean criteria](../sd-g2/protocol.md)
at 20 and 40 s. Compare the continuous-time individual model with the
[private sampler](../sd-g3/README.md) on NumPy and explicit CUDA. Use
initial weights 1, 2 and 4, each at 32 and 64 passes over 40 s. Keep
concentration 10¹³ m⁻³ and steps of 1.25 and 0.625 s respectively.
Exclude the 16-pass diagnostic, instantaneous statistical rates and
constant-kernel continuum controls. They cannot answer this timing
question.

Keep the original 1,024 reference paths, 256 CUDA paths per arm,
360 simultaneous mean intervals, four-SE precision requirements and
signed errors as historical evidence. Report the number differences at
40 s for weights 1, 2 and 4 in that order, including −0.403%, −0.330%,
−0.420% at 32 passes and −0.224%, −0.220%, −0.195% at 64. The reference
itself has sampling uncertainty. The window implementations have
selected-path agreement evidence only. Timing samples will never
replace the original score, prove NumPy population equivalence or
measure physical variance.

## Profile and decision

Use the pinned G3 runtime. Preserve a reference checkout or Git tree.
The [G2 scoring loop](../sd-g2/ensemble.py) used phase 2 IDs 0–1023
for the individual reference and 0–255 per candidate arm. Keep all new
IDs above both ranges. Use the seed vector
`[0x47324201, 2, weight, passes, id]` throughout, including startup
and warm-up. Set both weight and passes to zero for the reference.
Reserve IDs 1024–1047 for profiling and basic optimization checks.
Inspect inclusive wall time and attribute
host validation, transport, matching, copies, launches, synchronization
and diagnostics where measurable. Identify shared or device-specific
costs before selecting a change. Avoid timing instrumented calls as
production measurements.

Only try basic changes to measured costs. Preserve PCG64 and the
algorithm, including diagnostic checks, time, box identity, detached
results and rollback. Require exact G3 fingerprints on each backend,
restart, reorder and partial-readback tests, plus same-backend comparison
against the retained code on the profiling inputs. Compare like-for-like
uninstrumented runs using the same IDs and interleaved or reversed
implementation order. Retain the reference if correctness fails, benefit
is unclear or the budget cannot cover verification. No speed target.
Document the decision before timing the final code.

## Final measurements

- Pin the package and study sources, OS, CPU, GPU, driver, Python, NumPy
  and Warp versions. Use one numeric thread, one worker, one box at
  a time and synchronized cuda:0. Log the measured scope of peak memory
  separately from estimates. Stop on a missing device or failed check.
- Measure startup in a fresh process per implementation, including
  imports, initialization and the first complete path. Use ID 1099
  for each, with weight 1 and 32 passes for the windows. Start with
  empty process-local scalar caches and a fresh Warp kernel cache.
  Report driver cache state and compile costs where observable.
- In a separate process, warm each arm once with ID 1098. Immediately
  run all measured rounds in that same process, retaining scalar
  transport and pair caches and the compiled CUDA module throughout.
  Exclude startup and warm-up from medians and include both in the
  total elapsed cost.
- Use IDs 1100–1105 once each per method and arm, ordered by ID. In even
  ID rounds run the individual reference, then weights 1, 2, 4 with
  32 then 64 passes, NumPy before CUDA. Reverse that list in odd rounds.
  Pair window backends by stream. Keep all six observations including
  outliers. Never substitute, retry for time, or add samples based on
  results.
- Time from fresh state and generator creation to both observation
  vectors and completed checks. Include all draws, pair selection,
  hazard or transport work, checkpoint construction where used, host
  validation, transfers, synchronizations, readback and reduction.
  Use the G2 observation definitions. Check final material inventories,
  activity and number debit. Compare ordered window states, schedules,
  decisions and RNG continuation between backends. Include the cost of
  producing comparison digests on both window arms. Disclose this
  overhead. Keep cross-run comparisons and file writing outside the path
  clocks. A disagreement, incomplete run or resource stop leaves the
  comparison incomplete. Preserve the failure and spent time.
- Publish raw elapsed times, median and range per path and arm. Include
  the warm sum for the six repeats. For a planning estimate at a common
  40 s **number** SE of 2 members, use
  `ceil(n_original × (SE_original / 2)²)` independent paths per method
  and arm. Use the G2 CUDA scatter as a proxy for both window backends.
  Multiply by the corresponding median and show startup separately.
  This projects sampling cost only. It cannot reduce step bias, match
  all endpoint errors or replace the original simultaneous intervals.
  Report costs descriptively without a winner.

Keep individual jobs short and bounded by the remaining shared
one-hour validation allowance, including unsuccessful attempts.
No new physical cohort, CI workloads or coupled-process measurements.
