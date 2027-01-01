# Fixed-Capacity Slot Exhaustion Primitives

## Complete direct-process context

When a source needs more records than a box has free slots, first check the
shortfall with [slot diagnostics](slots.md#cpu-slot-diagnostics). For example,
a request for three records with one slot free requires two additional slots.
If at least two slots can be released by resampling, the default CPU policy
selects a resampling plan. With fewer releasable slots, the default policy
rejects the request. Enabling representative-volume scaling allows the source
to consider a smaller represented sample in that case.

The [CPU nucleation guide](../processes/nucleation.md#execution-fixed-capacity-and-accounting)
shows how the runnable applies that decision per box during a substep. For
direct Warp use, the [explicit-transfer example](../../studies/tutorials/working-with-gpu/direct-kernels/gpu_complete_process_sequence.py)
shows where the caller allocates and retains the fixed-size work arrays.

## Native population boundary

Native resampling and representative-volume scaling operate on explicitly
tagged `particle_resolved` counts at a positive physical volume. PMF/PDF
storage is not interchangeable with those counts. A selected scale multiplies
existing counts, provisional source counts and volume together, preserving
pre-existing number/mass density and gas concentration. This is distinct from
physical volume evolution, which retains particle counts and dilutes gas.
The native source consumer supplies explicit ordered species mapping; see
[Nucleation and particle counts](../processes/index.md#nucleation-and-particle-counts).
Direct and prepared GPU exhaustion calls reject untagged, discrete, and PDF
metadata before payload access. Native source staging requires an explicit
species binding and carries raw event counts through scaling; final demand
density is computed from those counts and the current volume. The GPU import
snippets below require Warp.

## CPU planning contract

The CPU resolver exposes planning records only:

```python
from particula.particles.exhaustion import (
    ExhaustionControls,
    ExhaustionInputs,
    resolve_exhaustion,
)
```

`ExhaustionControls()` defaults to `resampling=True` and
`representative_volume_scaling=False`. `resolve_exhaustion()` validates all
input sidecars before returning an immutable plan and never writes particles.
It does not discover slots, activate slots, construct a source, or apply a
plan.

| Requested capacity | Controls and releasable capacity | Planning record |
| --- | --- | --- |
| `requested_count <= free_count` | Any control values | Activation-prefix record from the exact free-index prefix |
| Exhausted | Resampling enabled and releasable count is sufficient | Deferred resampling record |
| Exhausted | Resampling is unavailable or insufficient; scaling enabled | Deferred scaling record |
| Exhausted | Neither policy can represent the request | `ValueError` before a plan is returned |

Thus, resampling takes precedence over enabled scaling only for exhausted
capacity. These are CPU resolver selection rules, not runtime orchestration.
They do not silently truncate requested demand. Deferred records do not release
or activate slots; their release indices are empty and their scale factor is
`nan`.

`ExhaustionInputs` uses NumPy `int32` counts shaped `(B,)`.
`free_indices` is NumPy `int32` shaped `(B, N)`: each row has an ascending
free-index prefix followed by `-1` unused entries. The public plan records are
intentionally limited to the resolver contract.

## CPU resampling and scaling boundaries

`plan_resampling`, `apply_resampling`, and
`apply_representative_volume_scaling` are concrete helpers in
`particula.particles.exhaustion`; they are not package exports or a high-level
policy API. `plan_resampling` is read-only and returns a private detached
implementation plan, so applications must not expose or depend on
`_ResamplingPlan` or `_ResamplingBoxPlan`. `apply_resampling` validates every
box and the target state before its first assignment, then commits the complete
fixed-capacity remap.

CPU resampling consumes writable `ParticleData` NumPy `float64` arrays with these
schemas: `masses (B, N, S)`, `concentration (B, N)`, `charge (B, N)`,
`density (S,)`, and `volume (B,)`. The arrays must not share writable memory.
An inactive slot has zero concentration and literal-zero mass and charge.
These are CPU-only planning and commit helpers, not a CPU-to-Warp transfer or
parity interface.

CPU representative-volume scaling consumes writable, contiguous, nonaliasing NumPy sidecars:

| Sidecar | CPU dtype and shape |
| --- | --- |
| `provisional_source_demand`, `requested_scale`, `minimum_scale`, `minimum_volume`, `resolved_scale` | `float64 (B,)` |
| `scaling_required` | `bool (B,)` |

CPU representative-volume scaling rejects invalid schemas, physical values, bounds, aliasing, or selected
minimum volumes before diagnostic or particle writes. A row is selected only
when `scaling_required` is true and demand is positive. Even when no rows are
selected, a successful call writes `resolved_scale`: it is `1.0` for unselected
rows.

## Direct Warp primitives

The only exhaustion primitive exported by `particula.gpu.kernels` is:

```python
from particula.gpu.kernels import resampling_step_gpu
from particula.gpu.kernels.exhaustion import (
    ResamplingBuffers,
    representative_volume_scaling_step_gpu,
)
```

`ResamplingBuffers` and `representative_volume_scaling_step_gpu` are
concrete-module-only. The direct functions consume caller-owned, same-device,
fixed-shape particle state, counts, sidecars, and buffers. Callers perform
CPU/Warp transfer and synchronization. In particular, synchronize Warp before
observing successful asynchronous CUDA results.

Warp resampling accepts same-device `int32 (B,)` `required_release_counts`. Its
caller-owned `ResamplingBuffers` fields are all distinct, same-device arrays:

| Fields | dtype and shape |
| --- | --- |
| `retained_counts`, `released_counts`, `planning_status` | `int32 (B,)` |
| `retained_indices`, `released_indices`, `sorted_indices` | `int32 (B, N)` |
| `replacement_masses` | `float64 (B, N, S)` |
| `replacement_concentration`, `replacement_charge`, `source_radii` | `float64 (B, N)` |
| `radius_cubed_relative_error`, `mean_radius_relative_error`, `surface_relative_error`, `diversity_absolute_error` | `float64 (B,)` |

After successful nonzero-demand planning, unused index lanes are `-1` and
unused replacement lanes are zero. Resampling preflight rejects before caller writes.
A zero-demand call is write-free. Planning may alter documented buffer lanes;
if a planning diagnostic fails, particles remain unchanged and the commit is
skipped. No rollback is promised after a commit launch.

Warp representative-volume scaling sidecars are same-device, contiguous, nonaliasing arrays: all numeric
sidecars (`provisional_source_demand`, `requested_scale`, `minimum_scale`,
`minimum_volume`, and `resolved_scale`) are `float64 (B,)`, while
`scaling_required` is `int32 (B,)` containing `0` or `1`. Preflight rejects
before a caller write. Successful scaling writes `resolved_scale` as the requested
factor for selected rows and `1.0` otherwise; no-selected-row calls are
otherwise write-free.

## Mutation boundaries

CPU policy resolution and `plan_resampling` are read-only. On the CPU,
`apply_resampling` validates every target box and its detached plan before its
first assignment, then commits the all-box remap. CPU representative-volume scaling rejects invalid input
before writing either diagnostics or particle state.

Both Warp primitives preserve caller-owned state on preflight rejection. A
zero-demand Warp resampling call is write-free. A failed resampling diagnostic
may alter documented buffer lanes, but it preserves particles and skips the
commit. Neither direct Warp primitive promises rollback after a commit kernel
has launched.

## Accounting and diagnostics

The CPU ledger weights each slot by its represented particle count.

\[
N = \sum w, \qquad M_s = \sum w m_s, \qquad Q = \sum w q.
\]

Here, $w$ is the dimensionless computational particle weight/count, $m_s$ is
species mass `[kg]`, and $V$ is box volume `[m^3]`. Thus $N$, $M_s$, and $Q$
are box totals, while the helper-normalized values $N/V$, $M_s/V$, and $Q/V$
are their corresponding volume densities. Supported resolved storage contains
counts; apply volume normalization exactly once when comparing with gas density.

Resampling divides the ordered population into equal counts. Native CPU
uses `math.fsum` for the box count in planning and conservation checks.
Warp carries two residuals in the count sum so that a small contribution
can break a tie between adjacent totals. Each overlap specifies how many
particles a donor contributes to a survivor's mass, charge and additive fields.
The sweep subtracts the donor's remaining count from the survivor's unfilled
count. It keeps the difference and two rounding residuals in binary64.
When the rounded counts tie, those residuals can decide which survivor
receives a rare donor. The last survivor takes all remaining overlaps.
Every survivor must have finite, positive material volume. Planning fails
before commit if rounding subnormal counts leaves a survivor without a
donor or if all its weighted masses underflow to zero.

For each survivor and species, resampling sums the donor masses in kg
before dividing by the survivor count. Each signed overlap correction
contributes mass from the same donor. Native CPU uses `math.fsum` when
there are more than two terms. Warp keeps a running sum and a rounding
correction per species in the existing replacement buffer. This lets
many small contributions add up even when each would round away beside
a dominant donor. A large mass in another survivor can hide local error
in the box total.

Individual products and the stored mean still round to binary64. If
the products or their sum overflow, native CPU retries that survivor
with exact products. Both backends still require finite source and
replacement totals in their own arithmetic. In particular, Warp can
reject a box when rounded products overflow its species total.

For a survivor count below one, division can overflow even for identical
finite donors. Each survivor except the last has exactly its assigned
weight, so the planner can bound its mean by the largest finite mass.
The last survivor receives the remainder. Extra weight can push its mean
out of range, but a lighter donor can offset the excess. Rounded products
can also hide a true overflow behind a finite quotient. The planner checks
each final survivor species whose proposed mean is at least half the
largest finite mass, including a quotient that rounded to infinity.

Native CPU checks the mean with exact products. Warp makes one more pass
over that survivor's donors, including signed overlap corrections. It
scales the products by $2^{-64}$ and subtracts the scaled binary64
overflow midpoint times the assigned count. Warp keeps each product and
its signed rounding error in a sum of up to 64 nonoverlapping parts.
When fewer than two spaces remain, Warp combines fragments in place
using [Shewchuk’s two-pass compression algorithm (section 6.3.7)](https://www.cs.cmu.edu/~quake-papers/delaunay-refinement.pdf).
Both passes retain the signed rounding errors, so the sum stays unchanged.
The largest remaining part gives the sign even when larger terms cancel.
Any product bits lost to underflow count against the available margin.
A tie, an excess or an unresolved comparison fails before commit.
A finite quotient that passes this check keeps its value. For a spurious
division overflow, native CPU uses the recomputed mean and Warp uses the
largest finite mass.

Near the largest finite inventory, rounding can overflow either a survivor's
weighted mass or the sum across survivors. For that species the planner
first lowers the largest proposed mean by one binary64 step. If needed,
it tries up to three more steps on survivors carrying at least half the
largest finite box mass divided by the number of survivors. It checks
the total after each step. These adjustments precede the size and
diversity checks. A nonfinite source or a proposal that still overflows
fails before commit. Applying a detached CPU plan checks both totals
again without adjusting the plan.

Opposite charges or tracer values can cancel the leading terms of a
weighted sum. Resampling multiplies each signed overlap correction by
the same donor value before adding it to that survivor's inventory.
For mixed-sign charges, native CPU computes the local mean with exact
rational products. Warp tracks product residuals within the supported
range of its charge accumulator. To avoid overflow in a partial sum,
Warp halves both the numerator and denominator of the mean. It scales
the larger factor of each subsequent product and retains any subnormal
bits lost to scaling in the original charge units.

Warp accumulates each survivor's charge in three signed parts. Opposite
leading terms cancel exactly and free space for the remaining terms.
When an addition would lose bits, Warp also checks whether the two
leading terms can combine into one finite value without rounding.
It saves any remaining signed correction with the bits lost to scaling.
After cancellation, this correction can supply the entire numerator or
decide which way a midpoint rounds. If restoring the leading term alone
could overflow, Warp keeps it scaled and combines the smaller terms first.

The saved correction is itself a single binary64 value. If several
widely separated contributions reach it before cancellation, it can
lose the smallest one. The stored mean can then round to the other
side of a midpoint even when the box passes its inventory check.

Prepared Warp nucleation with additive fields reserves up to six transport
entries per slot for the overlaps and their corrections. Each entry stores
two indices and a binary64 count term (96 bytes per slot in total, shared
across fields).

The total, equal counts and stored means still round to binary64.
With widely separated weights, a contribution smaller than the precision
of both residuals can shift a boundary. A box inventory check alone cannot
establish which survivor received a rare component. For sensitive cases,
compare each survivor with independently computed count intervals.
Inventory tolerances apply per remap. Include births and removals in a
budget across multiple steps.

CPU resampling checks conservation within numerical tolerances. Its radius-cubed,
mean-radius, surface-area, and Riemer-diversity diagnostics are separate,
non-exact properties, not extra physics guarantees. The four configurable
bounds are `radius_cubed_relative_error`, `mean_radius_relative_error`,
`surface_relative_error`, and `diversity_absolute_error`. Warp resampling records the
result in `planning_status` (`0` is success; nonzero values identify inventory,
moment, diversity, or non-finite planning failures).

Native CPU resampling sums the count-weighted masses of each species
separately, with slots contiguous for pairwise summation. This reduces
roundoff when a single slot represents most of the particles. The remap
checks each species in kg per box with `rtol=1e-12` and `atol=1e-30`.
Native nucleation uses the same particle sums before dividing by volume
and checking the particle-plus-gas balance in kg/m³.

For signed charge, native and Warp resampling compare the net change per box
in elementary charges. A nonzero source net $Q$ keeps the limit
$10^{-30} + 10^{-12}|Q|$. When the source is demonstrably neutral, rounding
the count overlaps, weighted charges, sums and final means can leave a small
residual. The limit then becomes $10^{-30} + 4\epsilon\sum_i |w_i q_i|$,
where $\epsilon = 2^{-52}$ is binary64 machine epsilon. The check scales
each source magnitude before adding, so the unscaled sum of magnitudes can
exceed binary64 range. This allowance does not change the stored means or
require conservation of the sum of absolute charges.

The CPU resolves ambiguous balances with exact products of the stored inputs.
Individual products and intermediate signed sums must remain finite.
Warp keeps three signed binary64 parts for each sum so that residuals from
opposite charges can cancel. It recognizes multiplication by $\pm1$ as exact
and bounds any unresolved product or addition errors. If uncertainty remains
in the source sum, Warp cannot use the neutral allowance. This can reject
a balanced box even with ordinary fractional values, particularly across
many slots or widely separated scales. A tiny nonzero net, including one
from a previous remap, still faces the nonzero limit. Number, species mass
and additive tracers have separate checks.

For a row selected for representative-volume scaling, with $s = requested\_scale$,

\[
V_{new} = s V_{old}, \qquad w_{new} = s w_{old}, \qquad
demand_{new} = s\,demand_{old},
\]

where $0 < minimum\_scale \le requested\_scale = s \le 1$ and
`minimum_volume` is in `[m^3]`. `resolved_scale` is $s$ for a selected row and
`1.0` otherwise. Masses, charge, density, configuration sidecars, and
unselected rows are preserved. Later unscaled source work targets
`pre_state + source`; selected scaling work targets `s * pre_state + source`.
These primitives do not construct a source, deplete gas, activate slots, or
implement nucleation physics.

## Explicitly deferred capabilities

The primitives do not provide dynamic allocation, resizing, compaction,
particle-state transfers, CPU fallback, a high-level runnable, scheduler,
backend orchestration, graph capture, autodiff, performance guarantees, or
exact CPU/Warp/CUDA RNG replay. Validation and planning may perform bounded
scalar status readbacks. They do not establish a loop that invokes a policy
before exhaustion.

See [GPU support](support.md) for the available execution paths.

## Focused validation

```bash
pytest particula/particles/tests/exhaustion_test.py \
  particula/gpu/kernels/tests/exhaustion_test.py -q -Werror
npm --prefix website run build
```
