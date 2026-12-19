# Paired dry path protocol

Can the [G3 NumPy window](../sd-g3/README.md) and optimized resident CUDA
batch reproduce one another at the two observation boundaries? This is a
small implementation check. A match cannot establish a population error,
validate either model or qualify performance.

## Freeze before launch

Use the [dry box](collection.md) unchanged. Alternate 4,096 represented
members of each pure tag in slots of initial weight 1, 2 or 4. A and B
have radii 10 and 20 nm, density 1,400 kg/m³ and zero charge. Use only
Brownian collection at 293 K and 101325 Pa in 8.192 × 10⁻¹⁰ m³ of air.

In order, take (weight, passes) = (1,32), (1,64), (2,32), (2,64),
(4,32), (4,64). For zero-based setting j take eight consecutive IDs from
`25000000 + 1000*j` in ascending order. Use the same
`PCG64([0x47324201, 2, weight, passes, id])` on both sides. These 48
streams exclude the G2 pilot and score, G3 replay, G6 and optimization
runs, the dry reference and resident arms starting at 21 and 22 million,
and development IDs starting at 23 and 24 million. Keep them reserved
after launch, including on failure. No pilot, replacements or extension.

For each setting, use [fresh](../sd-g6/time_paths.py) and call private
`run_resident_batch` once in optimized mode with the default 4,096
volume index limit and `passes * (2 * slots + 256)` raw words per box.
Keep its two segments, snapshots at 20 and 40 s and explicit cuda:0
synchronization. In the same order, pass each unchanged input to
`_brownian_window._start` with NumPy and advance one pass at a time
via `_advance`. Both use 40/passes seconds per pass. Check caller
fingerprints before and after, retaining all slots including holes.

## Criteria

- Require the owner's guards and [resident checks](dry_checks.py).
  Verify IDs, order, schedule and clocks. On every NumPy pass compare
  the active permutation's adjacent pairs, uniform tickets and PCG64
  state against a separately initialized NumPy generator. Reconcile
  each disjoint pair's count debit with its reported transfer and the
  strict ticket < probability rule. Require exact cumulative count
  debit, at least ten events and at least 1% loss by 40 s on both sides.
- At both clocks require exact cumulative events and loss, and identical
  ordered fp64 bytes for counts, masses, charge, density and air volume.
  With identical decisions the two implementations add the same two
  masses in each lane. Check active and free slots, integer composition,
  4,096 of each tag and both species and volume budgets. Both inspection
  formats construct neutral charge. Require bitwise agreement of the
  same 30 [grouped observables](../sd-g2/observables.py) calculated
  on the host, including the four structural zeros. Check G2 support.
- Status reductions may sum in different orders. For A and B mass (kg)
  and material volume (m³) separately, require relative error ≤ 2 × 10⁻¹²
  against the initial inventory in both snapshots and both statuses.
  Also require this limit for CUDA minus NumPy status divided by NumPy
  status, with no absolute floor. Retain signed differences in SI and
  relative units, including those within tolerance.
- At each clock advance a fresh PCG64 by the resident word cursor
  and compare its core and increment to NumPy. At 40 s compare the entire
  returned generator dictionary including the cache flag and half-word.
  Midpoint cache contents, resident draws, rates and decisions within
  each segment are unobserved. The final state is reconstructed using
  the seed, cursor and cache. Equal boundaries cannot exclude transient
  differences, including changes that cancel.

## Failure and diagnosis

Stop on the first failed check or runtime error. Preserve all attempts,
partial records, the first offending ID and clock or pass when available,
and signed CUDA minus NumPy differences. An incomplete cohort cannot
pass. Never retry a physical attempt, pool partial runs or drop a pair.

For an unexplained state mismatch only, diagnose the affected batch
separately with the same IDs and order, advancing `open_resident_batch`
one pass at a time. Compare against the original boundary discrepancy
before attributing a cause. At each pass check the pre-state, active
pairs, raw-pool ticket slice at the saved ticket base (shift right 11
bits and scale by 2⁻⁵³), RNG and resulting slots. Only on a matched
schedule use [the pair debit check](paired.py) with the NumPy step and
resident before/after counts. Record the first differing pair, ticket,
NumPy probability and both debits. A changed acceptance is a possible
threshold flip. Without the actual CUDA probability its cause remains
open. A diagnostic changes synchronization and supplies no fresh evidence.

## Reproduce outside CI

Use the [pinned Linux runtime and device](collection.md), with the
selected Python and dev-run on PATH. Use a clean committed checkout.
From its root, with an unused output directory, run only when requested.

```bash
dev-run status
mkdir -p .artifacts
studies/sd-resident/paired.sh .artifacts/dry-pairs
```

The [launcher](paired.sh) limits numerical threads to one, gives admission
60 s within a 420 s timeout plus 5 s termination margin, and isolates
caches. No fallback. Require exit zero in the receipt and successful
verification of the journal digest. Check the recorded revision, source
objects and runtime, six CUDA attempts, 48 NumPy attempts and 96 paired
records in design order. The journal records ordered payload hashes,
both statuses, random state evidence, reductions and signed differences.
Keep it local. Any subsequent run on these IDs is a replay.
