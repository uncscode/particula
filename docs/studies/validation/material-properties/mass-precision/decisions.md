# Mass Precision Recommendation Report

Keep each species mass in double precision. A small error in the total
mass can hide the loss of an entire particle. In the
[mixed-scale test](../mass-precision.md#candidate-evaluation-mixed-scale-fidelity-finding),
the 1.5 nm sphere and the 15 µm droplet have the same density. Their
radii differ by a factor of 10,000, so the droplet has a trillion times
the mass of the smaller sphere. Even losing the smaller mass entirely
would change the sum of those two masses by only about one part in a
trillion.

That comparison explains why the tests check the smallest particles
separately. It illustrates a failure that a total could hide. The study
did not observe that loss in the three candidates.

## Final recommendation

- Keep absolute per-species `np.float64` particle masses on CPU.
- Keep absolute per-species `wp.float64` particle masses on GPU/Warp mirrors.
- Treat this baseline as the accepted production policy until a later proposal
  proves that an alternative representation preserves the documented fidelity,
  conservation-sensitive behavior, and workflow constraints in this report.

## Recommendation boundaries

- This report summarizes only evidence already executed in the shipped baseline-candidate evaluation
  test surface.
- The recommendation is an approval gate for downstream dtype/schema proposals,
  not approval to change production defaults now.
- Optional benchmark evidence remains supplemental and opt-in; it does not by
  itself authorize a production migration.

## Deterministic cases

[Deterministic cases in the study](../mass-precision.md#deterministic-cases)

## Density assumptions

[Density assumptions in the study](../mass-precision.md#density-assumptions)

## Volume-fraction assumptions

[Volume-fraction assumptions in the study](../mass-precision.md#volume-fraction-assumptions)

## Construction rule

[Construction rule in the study](../mass-precision.md#construction-rule)

## Shipped evidence summary

<a id="baseline-coverage"></a>
<a id="precision-comparison-executed-candidates"></a>
<a id="candidate-evaluation-thresholds-and-conservation-sensitive-checks"></a>
<a id="candidate-evaluation-mixed-scale-fidelity-finding"></a>
<a id="candidate-evaluation-zero-mass-and-zero-volume-edge-handling"></a>
<a id="candidate-evaluation-clamp-accounting"></a>
<a id="candidate-evaluation-memory-footprint-examples"></a>
<a id="candidate-evaluation-throughput-evidence-availability"></a>
[Shipped evidence summary in the study](../mass-precision.md#shipped-evidence-summary)

## Executed but not recommended candidates

- `fp32_absolute_mass`
- `mixed_precision_mass_plus_density`
- `fp32_total_mass_fp32_mass_fraction`

All three candidates meet the [reconstruction thresholds](../mass-precision.md#candidate-evaluation-thresholds-and-conservation-sensitive-checks)
on the tested inputs. The tests convert the stored values back to
`float64` before evaluating derived quantities. They therefore leave open
how rounding would accumulate over repeated updates in a lower-precision
simulation.

Compare the [storage estimates](../mass-precision.md#candidate-evaluation-memory-footprint-examples)
on the same basis. For three species, absolute masses take 24 bytes per
particle in `float64` or 12 in `float32`. A `float32` total plus three
`float32` fractions takes 16 bytes. The mixed-precision row also counts
population, charge, volume and density. Include those fields on both
sides before estimating savings for a complete population.

## Unsupported candidates

Candidates that need new runtime schema fields, extra production metadata, or
public API expansion remain unsupported in this phase. They should be recorded
as documentation-only ideas rather than added to executable runtime code or the
focused test matrix.

## Deferred investigation areas

- Broader alternative mass representations such as log-mass or new reference-
  mass schemas.
- Production schema expansion that introduces new stored helper fields or new
  public migration obligations.
- Wider throughput campaigns beyond the focused opt-in benchmark surface.

These follow-up areas are out of scope for this issue.

## Downstream constraints for future dtype/schema proposals

Any future proposal that changes production defaults must, at minimum:

- preserve the deterministic baseline case coverage from NPF to droplet scale,
- satisfy the shipped candidate evaluation reconstruction and mixed-scale thresholds with exact
  candidate ids and warning-clean validation,
- demonstrate acceptable conservation-sensitive mass-transfer deltas,
- account for clamp behavior explicitly rather than hiding it inside aggregate
  error metrics,
- document storage/memory tradeoffs truthfully, and
- update downstream migration guidance in the same change so the
  canonical policy reference stays consistent.

## Reproducibility

[Reproducibility in the study](../mass-precision.md#reproducibility)

## Documentation cross-check checklist

- Candidate names in this page match the executable candidate ids.
- Threshold values match the fast metric assertions.
- Memory examples use the documented formulas and concrete shapes.
- Reproduction commands cover both fast checks and optional benchmark evidence.

## Publication-readiness validation

Check the links to the study and run `npm --prefix website run build`
after changing this record. To check a proposed representation, start
with the numerical comparisons below. Timing alone cannot establish
mass conservation.

## Reproduction commands

From the repository root, activate the [contributor environment](../../../../contribute/setup.md)
with Warp installed for the Warp CPU round trips. Run the baseline,
candidate and benchmark helper tests with warnings treated as errors.

```bash
python -m pytest -q -Werror particula/gpu/tests/mass_precision_cases_test.py \
  particula/gpu/tests/mass_precision_metrics_test.py \
  particula/gpu/tests/benchmark_helpers_test.py
```

For optional throughput measurements, use a CUDA device and check that
the selected benchmarks ran. A skip leaves throughput unmeasured.

```bash
python -m pytest particula/gpu/tests/benchmark_test.py --benchmark -k mass_precision -v -s
```
