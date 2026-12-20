# What could the candidate add to the CUDA budget?

This single-use development protocol prices the [study prototype](candidate_cuda.py)
at six cells of 128 paths each. It leaves the [S2 decision](timing_s2_results.md)
intact. No held-out comparison, new sample-size estimate, long run or
candidate qualification follows from a timing pass.

## Work per path

Use the [four-member chamber](design.md) and [laws](README.md) in fp64.
Keep four resolved slots with weights one or zero and explicit A, B and C
masses in kg. Each fresh private batch owns its device buffers. Preserve
both gas lanes in kg/m³. Download after the last stage, check all rows
and publish one endpoint at the integer cycle count times h. A refusal
discards the batch. No restart, live owner, rollback or cache restoration
is priced.

* G advances synchronous condensation. Each call, even a half call,
  repeats four equal substeps. Refresh the wet radius, ideal mole
  fraction, Kelvin and transition terms before each proposal. Use a
  study proposal because the ordinary native path uses mixture density
  for curvature and this chamber requires pure C density. Use Particula's
  serial optimized mapped inventory reduction, scaling, film application
  and gas coupling with map [−1, 2]. Accumulate actual positive and
  negative film changes weighted by the entering counts. Check the gas
  debit at every substep within 1e−9 of gross plus one machine epsilon
  times the larger gas reservoir for subtraction rounding.
* C advances coagulation alone. Refresh mass, radius and native Brownian
  transport for every live pair. For n ≥ 2, admit **all** probabilities
  n(n−1) K h_C / (2 floor(n/2) V) above 2⁻⁵² and at most 0.25 before
  using a ticket. Use the very same values for adjacent random pairs.
  Merge on strict U < p. The higher slot retains both parents' masses
  and the lower slot becomes empty. No unequal weights arise here.
  Check selected probabilities against the bound and replay number
  debits from the tickets. No dry lattice or continuous event clock.
* Require ordered stage receipts for each path, including substeps.
  Invalidate proposal and gas-delta scratch between exchanges. Reject
  missing launches, invalid slots, altered core inventories, inert gas
  changes and nonfinite results. Use the [CUDA observer](metrics_gpu.py)
  on checked endpoints. Require both phase changes within 1e−9 of gross
  plus two spacings of initial total film for additions, with resolved
  direction agreeing. Require positive uptake in every wet path and
  both one and two survivors represented across each set of three fits.

Use 128 and 256 cycles for the two finest baseline levels of this timing
grid. The initial unconstrained step at 32 or 64 would overdraw the
vapor reservoir. At 128 the initial proposal fits and doubling gives
a second level. This choice establishes no convergence. With h = 0.24 s
divided by the cycle count, run CG and GC at full durations and GCG
at h/2, h, h/2. For collision refinement replace each C by two half
passes. For growth refinement replace each G by two half calls. For
cycle refinement double the cycle count and halve h. Each process gets
exactly 0.24 s. No process fusion or state downloads between stages.

## One closed allocation

Reserve 110,000,000–119,999,999 including unused IDs. Stay disjoint
from the earlier dry and wet ledgers through S2, the reserved score
stream and IDs from 120,000,000. Log every measured attempt before
generating input. Use NumPy PCG64 seeded with [prefix, ID] for independent
per-pass permutations of all four indices and [prefix, ID, 1] for two
float64 uniforms per pass. Removing empty slots preserves a uniform
active permutation. Ignore surplus tickets. This fixed-stride host
generation and upload proxies a persistent device RNG. It does not
reproduce dry cursor or half-word consumption.

1. Keep test fixtures at 110,000,000–110,000,005 under 0x47354146.
   Start timing with a literal one-merge zero-flux control at 110,100,000,
   then warm eight paths from 111,000,000 under 0x47354157 with GCG at
   256 and cycle refinement.
2. Use [matrix order](candidate_timing.py). Number CG, GC and GCG at
   128 then 256 within each order, i = 0…5. Start at 112,000,000 +
   10,000 i. Pair only the four variants in the same cell and repeat,
   sharing the common pass prefix. Run three consecutive 128-path fits
   under 0x47354143 at offsets 0, 128, 256.
3. Exclude three 141-path checks under 0x47354154 at offsets 384, 525,
   666. Run the fresh 128 calls first and their 13-path tails afterward.
   Price these as separate dispatches, pairing by repetition. No pooling,
   refit, replacements or retries.

## Timing and stopping rule

Freeze and verify clean sources. Require the full study suite on cuda:0
with G5_REQUIRE_CUDA=1 and zero skips first (480 s plus 5 s grace).
Use the [S2 availability and launch limits](timing_s2.md#launch-and-stop),
one numeric thread, private empty caches, and host RTX 5060. Require
all four heavy slots free before timing and just this job on entry.
Run from the root with the checkout on PYTHONPATH. The single-use
command is `python -Werror -u studies/sd-g5/candidate_timing.py NEW_DIRECTORY`.
Start a 300 s timeout plus 5 s grace before heavy admission. Retain
the 220 s internal stop and S2 resource checks between calls. Stop on
any failure or prediction miss and retain partial evidence.

Use synchronized wall seconds including ticket generation, uploads,
all launches, transfers, endpoint validation and metrics, NPZ output,
hash, reload, comparison and cleanup. For each of the 24 configurations
report median, slowest and sample SD. Use twice its slowest fit plus
10 ms for short-call host and filesystem jitter. Require every excluded
full and tail within one bound each and each sum within twice the
bound. A miss invalidates the projection. Sum one bound per configuration
for 128 paths, including all refinements. Do not scale beyond this shape.

For offline replay verify checksums and append elapsed and admission
seconds to the command using the closed directory. Elapsed runs from
before heavy admission through wrapper cleanup. Charge 1.5 times all
non-matrix time except admission, including cold control, warmup,
resource samples and residual. Keep S2 admission, reserve and grace
once. The hypothetical 36,000 s development window leaves 8,424.112 s
after S2 overhead, reference and conditional scoring at 220,575 paths.
Require positive balance after the extra fixed and batch costs.
Even success leaves sustained scoring, final output, required candidate
precision and actual production stages unpriced.
