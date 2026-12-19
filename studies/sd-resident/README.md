# Dry Brownian collection and offline score

The [measured eight-box results](results.md) include all signed intervals,
the particle number shortfall at 40 s and instructions for offline regeneration.
The [paired check](paired-results.md) compares NumPy and optimized CUDA
on 48 matched streams disjoint from the scored study.
The [timing protocol](cost.md) and [cold and warm results](cost-results.md)
cover eight-box workloads on a separate set of 248 matched streams.
For opt-in physical collection, see the [collection protocol](collection.md).
The offline scorer and synthetic tests run without a GPU.

Use this CPU-only check for independent paths in the [G2 box](../sd-g2/protocol.md)
at 20 and 40 seconds. It reads reductions from completed runs. It cannot
verify stream independence, state integrity, event counts or conservation.
Check these and the observation order before converting a journal. No
trajectories are bundled.

## Prepare one JSON Lines file

Keep one object per trajectory with exactly four keys. Preserve every ID
and both observations together. File order is arbitrary. Omit blank lines.

- `arm` is `[0, 0]` for the shared individual reference or
  `[weight, passes]` for a resident path. In order, the six settings are
  (1, 32), (1, 64), (2, 32), (2, 64), (4, 32), (4, 64).
- `id` is an integer. Use all 1,024 reference IDs from 21000000 and all
  256 IDs per setting from `22000000 + 1000 * j` for zero-based setting j.
- `times` is `[20, 40]` in seconds.
- `x` is a pair of 30-number vectors in [NAMES order](../sd-g2/observables.py).
  Use `individual(counts, 8)` for the reference and
  `grouped(state, monomer_mass, 8)` for the candidate, with the mass of one
  A monomer in kg. If already reduced, copy `x` unchanged. Keep the four
  lower B zeros per clock. The scorer derives changes.

For a historical control only, use the original G2 journal at
`.artifacts/sd-g2/score.log` in the archived run. Extract the `G2 ` JSON
records with `trajectory` for these seven arms. Use `trajectory`
as `id` (zero-based within each arm), copy `arm` and `x`, and supply the
protocol clocks. Pass `--g2-control` to select those IDs and the original
bootstrap root `0x47324202`. For exact comparison with the recorded
`analysis`, remove only the 16-pass entries in `means` and `differences`.

## Run from the checkout root

Use Python 3.12 with NumPy (2.3.4 for replay) and pytest for the tests.
The module path supplies G2's sibling imports. No GPU is needed.

```sh
(cd studies/sd-g2 && sha256sum -c SHA256SUMS) || exit 2
export PYTHONPATH="$PWD:$PWD/studies/sd-g2:$PWD/studies/sd-resident:$PWD/studies/sd-g6"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q -Werror studies/sd-resident/tests
python studies/sd-resident/dry_score.py paths.jsonl > score.json
```

The [G2 analysis](../sd-g2/inference.py) resamples whole trajectories
16,384 times using PCG64 vectors `[0x51443101, weight, passes]` for the
resident study, sharing one reference draw across all six comparisons.
Read `differences` ± `halfwidth` in clock then field order. Signed values
are candidate minus reference, divided by the reference mean for number,
area, second volume moment and the four changes. Exit 0 requires all 360
intervals inside their limits and all 60 reference widths within a quarter
of their limits.

Exit 3 means scoring completed outside those limits. Inspect the JSON
fields `reference_precise` and `worst` (the largest interval magnitude
relative to its limit in each arm). Invalid arguments and journal errors
exit 2. Treat any other exit status or missing JSON as an execution failure.
