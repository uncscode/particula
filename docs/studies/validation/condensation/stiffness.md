# Condensation Stiffness Study and Recommendation Record

This note is the decision record for the direct fixed-four GPU condensation path.
The separate [adaptive integration assessment](adaptive/index.md) qualifies
the opt-in continuous-rate owner; it does not change the direct fixed-step API.
The direct step couples particle transfer to the available gas inventory
over four equal substeps. This study evaluated double precision. The
historical particle-only comparisons below predate gas coupling.

The study covers the direct kernel at fixed temperature without adaptive
stepping. Warp CPU is the baseline. Local CUDA runs provide additional
evidence for the cases identified below. These results do not establish
general agreement with native CPU strategies or qualify `Runnable` integration.

## Choose a comparison for a discrepant endpoint

Suppose two runs give different final particle water masses. The historical
`nanometer` rows below classify both 0.05 s and 50 s as stable. Each row
starts from the same initial state and advances by its own stated interval,
so those two endpoints represent different physical times. The threshold
checks how much a bin changed relative to its initial mass. It gives no
estimate of the error in either endpoint.

For the current direct step, first reproduce the
[independent four-substep calculation](direct-kernel/gpu_condensation_parity_walkthrough.py) with the
same inputs and elapsed time on both backends. A discrepancy there points
to a difference in the implemented update, input preparation or arithmetic.
To test time resolution, restart from the same initial state and cover the
same elapsed time with twice as many public calls at half the interval each.
Carry particle and gas state forward between calls. Compare the same box,
particle and species at the shared endpoint, and halve again to see whether
the difference shrinks.

## Current Runtime Scope

- Production path: explicit fixed-four GPU condensation. Every successful
  `condensation_step_gpu(...)` call performs exactly four `time_step / 4.0`
  substeps.
- Particle and gas update: sum the applied mass per particle times the
  represented count in each slot. Divide this mass by box volume to get
  the decrease in gas concentration (kg/m³). Multiply the mass by the
  mapped latent heat (J/kg) to get energy (J) for that box and gas species.
  Evaporation gives a negative energy transfer.
- Per-substep order: optionally refresh composition-weighted surface tension,
  overwrite `gas.vapor_pressure`, refresh environment properties, produce a raw
  transfer proposal, finalize and apply it against the inventory limits, accumulate the finalized
  transfer, and couple gas concentration. Later proposals read coupled gas;
  vapor-pressure refresh does not read gas concentration.
- Transfer buffers: the resolved total transfer is cleared once after preflight
  and accumulates inventory-limited transfer over all four substeps. A supplied total
  buffer is returned by identity; the separate work buffer retains only the
  final raw proposal.
- Failure boundary: preflight rejects invalid inputs before publication.
  Earlier completed substeps can remain visible after a later failure.
  Prepared enqueue does not read each proposal back to the host.
- Baseline backend for this phase: `np.float64` inputs and Warp CPU execution.
- Accepted study inputs: scalar `temperature` and `pressure`, direct Warp
  arrays with shape `(n_boxes,)`, and the tested hybrid mode where one direct
  input stays scalar while the other uses a Warp `(n_boxes,)` array.
- Study cases are deterministic fixed-shape builders that should be recreated
  from clean inputs after failed validation or intentionally unstable runs.
- Recommendation dependency boundary: the conclusions below assume the shipped
  CPU environment-shape contract for scalar or direct Warp `(n_boxes,)`
  temperature and pressure inputs, and they stay inside the mass-precision study `float64`
  evidence envelope.

## Shared Case Catalog

The executable test baseline defines three named regimes:

- `nanometer`
- `accumulation_mode`
- `droplet_like`

Each `CondensationStiffnessCase` declares:

- `name`
- `n_boxes`
- `n_particles`
- `n_species`
- `time_step`
- scalar baseline `temperature` and `pressure`
- deterministic scaling for particle mass, gas concentration, and vapor
  pressure
- optional zero-mass or zero-concentration particle edges

The important contract is fixed shape, not random sampling. Every case rebuilds
deterministic particle, gas, vapor-pressure, and environment inputs with
explicit `(n_boxes, n_particles, n_species)` and `(n_boxes,)` dimensions.

## Shared Metrics and Classification

The baseline tests use the following helper concepts:

- `_particle_mass_is_nonnegative`: all post-step particle masses are `>= 0`.
- `_particle_values_are_finite`: particle/gas/support arrays remain finite.
- `_fractional_mass_change_per_bin`: fractional change is computed only for
  positive initial masses, so zero-initial-mass bins need a separate stability
  check.
- `_zero_mass_entries_remain_stable`: zero-initial-mass bins remain at zero so
  the zero-mass edge stays deterministic; helper inputs must have matching
  shapes.
- `_validate_stiffness_case_metadata`: declared case metadata must match array
  shape and `np.float64` dtype expectations.
- `_classify_particle_only_condensation_stiffness`: historical test helper name
  retained for the recorded study; it is not the current gas-coupled runtime
  contract.

### Boundary Semantics

- Fractional-mass-change thresholds are inclusive: exact equality remains
  `stable`.
- Zero-initial-mass growth remains `unstable` even though fractional change is
  reported only for positive initial masses.
- Declared shape mismatches fail validation.
- Declared dtype mismatches fail validation.
- Zero-mass entries are treated as stable only when they remain unchanged.
- Accepted explicit `environment=...` inputs with `(n_boxes,)` Warp arrays match
  accepted direct `(n_boxes,)` Warp-array inputs and should not mutate
  caller-owned temperature or pressure arrays.

## Measured Recorded Timestep Grid

The table records the historical particle-only sweep. The current
`condensation_stiffness_test.py` wrapper uses the same nine case and
timestep pairs on Warp CPU to check the gas-coupled production step.
It checks the `droplet_like` case at its nominal timestep on CUDA when
available. These tests compare final particle masses with case-specific
references, check the gas change against the applied transfer, and verify
scratch reuse, vapor-pressure refresh and repeatability.

| Case | Environment input mode | Timestep | Threshold | Classification | Notes |
| --- | --- | ---: | ---: | --- | --- |
| `nanometer` | scalar `temperature` / `pressure` | `0.00005` | `1.0` | `stable` | Historical particle-only baseline; caller-owned buffer reused and overwritten. |
| `nanometer` | scalar `temperature` / `pressure` | `0.05` | `1.0` | `stable` | Historical particle-only baseline. |
| `nanometer` | scalar `temperature` / `pressure` | `50.0` | `1.0` | `stable` | Historical particle-only baseline. |
| `accumulation_mode` | scalar `temperature` / `pressure` | `0.004` | `1.0` | `stable` | Historical particle-only baseline; caller-owned buffer reused and overwritten. |
| `accumulation_mode` | scalar `temperature` / `pressure` | `0.4` | `1.0` | `stable` | Historical particle-only baseline. |
| `accumulation_mode` | scalar `temperature` / `pressure` | `40.0` | `1.0` | `stable` | Historical particle-only baseline. |
| `droplet_like` | direct Warp `(n_boxes,)` arrays | `0.04` | `1.0` | `stable` | Historical particle-only baseline; multi-box direct arrays supported. |
| `droplet_like` | direct Warp `(n_boxes,)` arrays | `4.0` | `1.0` | `stable` | Historical particle-only baseline. |
| `droplet_like` | direct Warp `(n_boxes,)` arrays | `400.0` | `1.0` | `stable` | Historical particle-only baseline. |

The historical maximum fractional mass change was `1.0` in each row,
exactly the inclusive threshold used to label a row stable. The direct
`condensation_test.py` wrapper still collects three tests of the historical
particle-only classifier for larger changes, growth from zero and non-finite
values. The threshold gives no general timestep or accuracy guarantee.

## Candidate Evaluation Evidence

The two prototype comparisons below are historical. Their definitions
remain in `particula/gpu/kernels/tests/_condensation_test_support.py`.
The current stiffness wrapper collects only the production checks.

| Candidate | Family | Buffer reuse | Determinism | Finite/non-negative masses | CPU-reference agreement | Graph capture | Autodiff note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fixed_count_substeps_4` | Historical baseline and candidate study fixed-count explicit sub-stepping evidence; its fixed-four behavior is now shipped. | Pass: one caller-owned `mass_transfer` array plus fixed-shape `work`/`accumulator` scratch reused across runs. | Pass: repeated runs for named stiffness cases produce identical arrays. | Pass: candidate tests require finite outputs and `>= 0` particle masses. | Pass within documented `rtol <= 5e-2` at the baseline timestep and `max relative error <= 5e-2` across the recorded grids for `nanometer`, `accumulation_mode`, and `droplet_like`. These bounds are case-specific evidence, not a general accuracy tolerance or stable-timestep limit. | Not evaluated as production graph-capture evidence. | Not evaluated as production autodiff evidence. |
| `asymptotic_relaxation` | Asymptotic first-order bounded relaxation | Pass: one caller-owned `mass_transfer` array plus one fixed-shape `work` scratch reused across runs. | Pass: repeated runs for named stiffness cases produce identical arrays. | Pass: candidate tests require finite outputs and `>= 0` particle masses. | Pass within documented `rtol <= 3.5e-1` at the baseline timestep and `max relative error <= 3.5e-1` across the recorded grid. This looser bound is recorded as prototype evidence only and is not suitable for a production recommendation by itself. | Pass: fixed-shape algebra with no adaptive search or variable-length loops. | `exp(...)` relaxation remains differentiable away from the same clamp boundary, so it is a plausible autodiff target but not yet production-qualified. |

### Historical Phase Boundary Decision

[Read the contributor decision and qualification details.](stiffness/method-decision.md#historical-phase-boundary-decision)

## Final Recommendation

[Read the contributor decision and qualification details.](stiffness/method-decision.md#final-recommendation)

### Shipped fixed-four implementation

[Read the contributor decision and qualification details.](stiffness/method-decision.md#shipped-fixed-four-implementation)

### Production-hook evidence boundary

The historical candidate comparisons above used case-specific `5e-2` agreement
thresholds. They are distinct from current production-hook evidence:

| Evidence | Wrapper | Scope |
| --- | --- | --- |
| Cross-backend parity | `particula/gpu/kernels/tests/condensation_test.py` | The NumPy calculation for particle mass and gas concentration shares some CPU transport helpers. It covers one or more species in one or more 1 m³ boxes. |
| Conservation | `particula/gpu/kernels/tests/condensation_test.py` | Checks count-weighted particle mass against gas depletion in 1 m³ boxes at `rtol=1e-12`, plus mutation and output-buffer contracts. |
| Capture limitation | `particula/gpu/kernels/tests/condensation_graph_capture_test.py` | CPU capture is capability-skipped; on CUDA, only the public-step host-validation readback during capture is strict-xfailed. Setup and normal calls remain ordinary assertions. This is a limitation, not support. |
| Interior autodiff | `particula/gpu/kernels/tests/condensation_autodiff_test.py` | Raw-rate-only, one-box fp64 interior Tape derivative evidence; inventory finalization clamps and inventory limits remain outside the derivative claim. |

For a separate check of reduction order, run
`test_unequal_box_volumes_preserve_heat_and_vapor` in
`condensation_parallel_test.py`. It compares serial and chunked sums with
the scalar four-step calculation in `condensation_native_test._oracle`,
which evaluates the transport equations independently. The comparison
runs on Warp CPU and available CUDA devices.
The two volumes are 0.25 and 4 m³. The test compares remaining vapor and
signed energy separately for reference, optimized and mixed-precision
transport. Its mixed-precision tolerances apply to this fixture only.
The inventory check uses double precision in every mode.

Focused commands are:

```bash
pytest particula/gpu/kernels/tests/condensation_test.py -q -Werror
pytest particula/gpu/kernels/tests/condensation_parallel_test.py -q -Werror
pytest particula/gpu/kernels/tests/condensation_stiffness_test.py -q -Werror
pytest particula/gpu/kernels/tests/condensation_graph_capture_test.py -q -Werror
pytest particula/gpu/kernels/tests/condensation_autodiff_test.py -q -Werror

# Optional CUDA selections.
pytest particula/gpu/kernels/tests/condensation_test.py -q -m "warp and cuda" -Werror
pytest particula/gpu/kernels/tests/condensation_graph_capture_test.py -q -m "warp and cuda" -Werror
pytest particula/gpu/kernels/tests/condensation_autodiff_test.py -q -m "warp and cuda" -Werror
```

### Alternatives considered but not selected

- **Historical single-step explicit update:** retained only as historical baseline and candidate study
  comparison baseline; it is not the shipped production path.
- **`asymptotic_relaxation`:** retain as evidence-only. It remains interesting
  for differentiability because the algebra is smooth away from clamp
  boundaries, but the measured CPU-reference agreement is materially looser
  (`rtol <= 3.5e-1` / `max relative error <= 3.5e-1`) than the fixed-count
  candidate.
- **Adaptive or dynamic-loop schemes:** not part of this direct fixed-step
  interface. The separate [continuous-rate assessment](adaptive/index.md)
  documents adaptive owner support and its capture restrictions.

### Current gas-coupling boundary

The shipped direct kernel couples each finalized transfer to gas concentration;
later mass-transfer proposals observe that updated gas state. This is not
temperature feedback, a strategy or `Runnable` path, adaptive stepping, graph
capture/replay, autodiff support, or general CPU-strategy parity. A failed
aggregate inventory finalization preflight is atomic, while a later raw-proposal failure retains
completed earlier substeps rather than rolling back the whole call.

### Downstream gates and dependency boundaries

[Read the contributor decision and qualification details.](stiffness/method-decision.md#downstream-gates-and-dependency-boundaries)

## What This Record Does Not Publish

This record does **not** publish:

- adaptive or exhaustive timestep search results
- generalized stable timestep limits
- general CPU-strategy parity or accuracy claims beyond the documented direct
  kernel cases
- temperature-feedback, general graph-capture/replay, or general autodiff
  claims. The capture probe records an unsupported public-step capture constraint, and autodiff is
  raw-rate-only interior evidence. Issue #1272's caller-owned signed
  `energy_transfer` diagnostic is shipped bookkeeping, not temperature feedback.
- strategy/runnable-level latent-heat support

Later phases can build on this measured baseline and recommendation without
redefining case shapes, metric names, or threshold meaning.
