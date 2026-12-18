# GPU-first finite-box study

This is an experimental validation harness. The [protocol](protocol.md)
defines the physical model, statistical thresholds and time budget.
[Development checks](development.md) test the reference, implementation
agreement and sensitivity on separate inputs. Neither document establishes
a supported production domain.

## Checking the published record

From this directory, run `sha256sum -c SHA256SUMS` to compare the
protocol and nine Python sources to the execution receipts. See the
[report](report.md) for all intervals, work counts and limitations.
The reference row in the work table leaves eight inapplicable
candidate diagnostics empty. The [integration checks](../sd-g3/README.md)
use compact frozen fingerprints and require no scoring job.

## Historical launcher and custody

Use an active project Python environment with NumPy and Warp, from the
repository root. The exact G1 study and package trees from `7f42fb97be` are required.
The operator verified these separately from the launcher's checks
on study sources. The historical commands below describe the original
local run, including its additional workstation tooling.
The study is opt-in and runs no work during routine CI. It requires Linux,
a CUDA-capable host and the local dev-run scratch and resource manager.
There is no CPU fallback.

The launcher stores exclusive reservations in `.artifacts/sd-g2/`.
Keep this directory intact, including failed starts, review charges and
the local operator's decision records. A missing end consumes its full
reservation. A released single-use stage cannot be resumed or repeated.
Do not copy the measurements or reset the accounting to obtain more time.
The commands describe the local protocol. A fresh checkout alone lacks
the review records and cannot launch a physical cohort.

The dry check exercises a manufactured CUDA path, the pilot-size function,
flat and structural checks, whole-trajectory resampling and the full
bootstrap on synthetic arrays with and without planted errors.

```sh
dev-run status
dev-run heavy -- python -B -I studies/sd-g2/bounded.py dry
```

The coordinator checks the dry receipt and independent design decision
before requesting the `pilot` stage. This gives 32 paths each for the
direct reference and nine CUDA arms. The pilot emits activity flags,
sample spreads, path costs, the required sizes and a time quote. It
deliberately retains no estimated means. Check the entire pilot receipt,
including the resource quote, before requesting the separate `score`
stage. The launcher checks hashes and budget. It cannot grant approval.

## Reading the evidence

- [finite_box.py](finite_box.py) implements the individual-event reference.
  It has no dependency on the candidate sampler.
- [paths.py](paths.py) gathers both observations per trajectory.
  [observables.py](observables.py) contains separate integer and physical
  reductions. Profiles describe only the declared bins. Two compositions
  wholly inside overflow can be indistinguishable.
- [ensemble.py](ensemble.py) orders draws and writes the evidence journal.
  [inference.py](inference.py) implements blinded sizing and the simultaneous
  analysis. A quoted price is an admission check, not a measured runtime.
- [bounded.py](bounded.py) serializes execution and binds each stage to its
  inputs. Keep the JSON start, end and log files together. The G1 report
  prefix in the controls comes from the reused G1 logger.

Use `ruff check --no-fix studies/sd-g2/*.py` and
`ruff format --check studies/sd-g2/*.py` explicitly for this study.
