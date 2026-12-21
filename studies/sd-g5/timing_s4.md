# Does packing reduce the cost of synthetic CUDA scoring?

Compare [packed and optimized scoring](scoring_modes.md) in one new
experiment. Keep [S2](timing_s2.md), its inputs and the [admission
decision](admission.md) closed. No physical paths, candidate work,
held-out data, precision claim or full bootstrap.

## Frozen pairs

Use the [runner](timing_s4.py) on cuda:0, RTX 5060, binary64, 220,575
reference rows and six groups of 128, each with four variants and 32
metrics. Keep all 896 contrasts and both 1,201-entry heaps. Use tiles of
128 draws by 4,096 positions.

In each round r, run sparse (t = 0) then dense (t = 1). Use 257 draws for
warmup, three rounds of 1,536 for fitting, three fresh rounds of 1,681
for prediction checks and one fresh round of 8,193 for a longer check.
Start optimized for even r + t and packed otherwise, counting from zero.
This balances order across tables each round and within each table over
the six short measured pairs. Run reference first on each warmup only.
Compare all three warmup arrays of 257 × 896 pre-heap contrasts using a
synchronized copy before each retain. Disable capture for measurement.

Reserve IDs 170,000,000–179,999,999 including unused and failed ranges.
For k = 2r + t use consecutive IDs from 170,000,000 + 221,343k in group
order, prefix 0x53340000 + k and first replicate 8,193k. Keep the
[Philox layout](scoring.md). Only modes within k share inputs and draws.
Tests use 257 rows per group from 179,000,000 and 179,100,000 with PCG64
prefix 0x53340063. Keep these fixtures separate.

Use NumPy PCG64 seeded with [prefix, starting ID]. Generate the
[asymmetric table](scoring_modes.md#comparison-design) in full binary64
precision without periodic replication. For sparse inputs only, set
columns 14, 26, 27, 29 and 30 to zero in every variant. Copy baseline
values into variants except at columns 1, 2, 4, 5, 6, 7, 11 and 18.
This models support positions and counts only, with 27 + 3 × 8 active
columns per group versus 128 dense. It imposes neither physical values
nor their correlations. A single nonzero path retains a whole column.

## Checks and clocks

Flush each attempt before dispatch. Reopen each result and compare keys,
shapes, dtypes, SHA-256 of array bytes and exact scalar metadata within
each pair or warmup triple. Require unchanged S2 input digests, finite
diagnostics and exactly the intended inactive columns with zero points
and zero intervals. Require 260,771,328 explicit workspace bytes, 221,343
indices per draw and 60 logical chunks per tile. Preserve every synchronized
counter check. Require seven summaries, seven point reductions and one
point contrast, then seven optimized preparations or 33 stages and 33
packs. Reference skips preparation. Per tile require equal index, partial
and accumulation counts of 60 for reference and optimized, 24 for sparse
packed or 33 for dense packed, then one contrast and one retain. Require
one final selection and no error flag.

Time with perf_counter_ns from synchronized entry to synchronized return
of workload. Include validation, transfers, checks, preparation, heaps,
selection and diagnostics. Record boundaries after each successful device
check. Setup ends after preparation. The first tile includes deferred
packed heap allocation. End each tile at its retain. Fixed = total minus
all tile intervals, including setup and finish once. Unlike S2, exclude
external logging, comparisons, archive work and caller cleanup from the
total. Also exclude fixture generation, hashing, guards and warmups
(including cold compilation). Keep these costs in outer elapsed time.

For each table and mode separately, take **three independent maxima**
over the fits, one for fixed, one for the sum of tiles 0–9 and one for
the slowest of tiles 10–11. Predict 1.5 × (fixed + fill + (T − 10) × later)
for T tiles. Check each 14-tile call (17 final rows) and the 65-tile call
(54 full later tiles and one final row). Charge tails as full. List every
total above its prediction and withhold that series' 280,001-tile estimate
on any miss. Never refit. Compare paired optimized / packed total ratios
by draw count. A median above one favors packed for that case.

For planning only, four hours less historical wet work and overhead leaves
7,203.628 s before scoring, candidate work, new overhead and output. Compare
valid conditional estimates to this balance and report later tiles against
an illustrative 17.15 ms. Neither comparison establishes a bound, validates
four hours or changes the one-hour hold.

## Execution and replay

Commit and verify source hashes first. Use one numerical thread, private
empty Warp and CUDA caches and G5_REQUIRE_CUDA=1. From the checkout root
run the following in **separate** foreground heavy slots. The second
command records the original invocation only. Never reissue these streams.
A new evaluation requires a separate allocation and decision.

```sh
python -m pytest -q -s -x -Werror --no-cov studies/sd-g5/scoring*_test.py studies/sd-g5/timing*_test.py
python -Werror -u studies/sd-g5/timing_s4.py --measure NEW_DIRECTORY
```

Require zero skips and a clean tree. Use the [S2 idle and resource
gates](timing_s2.md#launch-and-stop) with all heavy slots free throughout
90 s of idle samples five seconds apart. Recheck before admission and
inside the sole heavy slot. Limit availability to 2,400 s including light
admission. Allow 30 s for heavy admission within 300 s plus 5 s kill grace
(480 + 5 for tests). Bound each evaluation including setup, waiting and
cleanup to 3,300 + 5 s. Require 10 GiB scratch and output space at entry.
Check the 220 s internal deadline, over 12 GiB available RAM, over 2 GiB
free GPU memory, GPU below 85 °C, sole heavy slot and no other compute
process before and after calls. Keep the workspace guard. Stop on any
failure after launch, lack of progress or contention. Retain the ledger
and failures. No retries, pooling, exclusions or fallback.

Verify the saved SHA-256 manifest before offline replay. With the original
private directory use a light slot and the same interpreter to regenerate
input digests, verify paired arrays, metadata and receipts, and print the
four series and predictions in nanoseconds. No device work is needed.

```sh
python -Werror studies/sd-g5/timing_s4.py COMPLETED_DIRECTORY
```
