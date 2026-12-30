# Condensation

### Low-level Warp GPU condensation

#### Tagged native populations and species binding

Before transferring a discrete or particle-resolved population to Warp, record
the full gas-name order and the material order used to construct the particle
mass array. For example, suppose the gas contains `("tracer", "water")` and the
particle materials are `("water", "dry_core")`. Water moves from gas column 1
to particle column 0 during uptake. Encode that exchange as the
`(gas_index, particle_index)` pair `(1, 0)`. The tracer and dry core have no
exchange partner. Both arrays have two columns, so checking their widths alone
would miss a reversed mapping.

The following example builds one dry particle with a water mass column and
transfers it and the two-species gas to the Warp CPU device. Prepare the
binding from the transferred arrays and the original gas names.

```python
import numpy as np
import particula as par
from particula.dynamics.condensation.species_mapping import CondensationSpeciesMap
from particula.gpu import to_warp_gas_data, to_warp_particle_data
from particula.gpu.species_mapping import prepare_condensation_species_map

cpu_particles = par.particles.create_resolved_particle_data(
    masses=[[0.0, 1e-18]], density=[1000.0, 1500.0], population=[1.0], volume=1.0,
)
cpu_gas = par.gas.GasData(
    name=["tracer", "water"], molar_mass=np.array([0.040, 0.018]),
    concentration=np.array([[1e-6, 1e-3]]), partitioning=np.array([False, True]),
)
particles = to_warp_particle_data(cpu_particles, device="cpu")
gas = to_warp_gas_data(cpu_gas, device="cpu")
water_exchange = CondensationSpeciesMap(("tracer", "water"), ((1, 0),))
binding = prepare_condensation_species_map(
    particles, gas, gas_names=tuple(cpu_gas.name), species_map=water_exchange,
)
np.testing.assert_array_equal(binding.gas_to_particle.numpy(), [-1, 0])
```

The first entry, `-1`, leaves the tracer unmapped. The second entry sends
water to particle column 0. The [direct-kernel quick start](../../../studies/tutorials/working-with-gpu/direct-kernels/gpu_direct_kernels_quick_start.py)
shows how to advance condensation and compare particle uptake with gas depletion.

Pass `species_binding=binding` to the direct step. Preparation compares the
actual gas names with the map's expected order. Prepare a fresh binding after
replacing the Warp containers or arrays, or changing names, layout, population
metadata or mapping. The step reads current gas partitioning flags on each call.

| Native quantity | Species order / units |
|---|---|
| Particle masses and work/total transfer | Full material order; kg per particle, `(boxes, slots, materials)` |
| Activity kappas, reference molar masses and surface tension | Full material order; ideal and κ references match mapped gas species, BAT references define binary composition |
| Thermodynamics, accommodation, diffusion and latent/thermal arrays | Full gas order, including unused/nonpartitioning gas species |
| Demand/release/scale scratch and energy output | Full gas width, `(boxes, gas_species)` |
| Gas inventory coupling | kg/m³, transfer weighted by represented count divided by box volume for both resolved and discrete data |
| Native energy output | Extensive J: applied transfer weighted by counts and mapped latent heat |

#### Read the returned transfer as a box inventory

The native step reports the applied change in kg per particle. To compare
that output with a vapor measurement, multiply each slot’s transfer for the
mapped material by its represented count at entry, then sum over slots.
Use the entry counts even when a slot evaporates completely and its count
is cleared. Divide the sum by that box’s air volume to obtain the particle
gain in kg/m³. The corresponding gas change has the opposite sign.

For example, if 100 particles each gain 2 × 10⁻¹⁸ kg of water and 50
particles each lose 1 × 10⁻¹⁸ kg, the box gains 1.5 × 10⁻¹⁶ kg of
particle water. In 0.25 m³, gas water should fall by 6 × 10⁻¹⁶ kg/m³.
Compare that decrease in gas column 1 with transfer in material column 0
for the example map above. Use the accumulated whole-call transfer for
this check. A scratch proposal from the last substep omits earlier uptake
and can include transfer that the available inventory did not permit.

The direct and private prepared routes use the same four equal substeps. Each
refreshes full-gas vapor pressure, evaluates full particle composition, gates
mapped proposals, bounds evaporation and gas-limits uptake, then couples the
representable particle change to gas. Whole-call transfer and energy outputs
are cleared at entry and accumulated from the applied substeps. Discrete and resolved boxes can have any supported positive air volume.
Native radius-PDF microphysics runs on the CPU.

Resolved N/V must be finite at admission. Evaporation contributes only its
representable release to the uptake budget. Before either inventory update,
rounded positive additions are reconciled against available gas; a bounded
downward correction suppresses uptake if it cannot fit, and a nonfinite
reduction suppresses that species' transfer. Fully evaporated resolved slots
have their counts and charge cleared after whole-call gas and latent-energy
accounting. Empty gas storage with an empty map is a no-op that clears transfer
outputs and launches no gas-indexed work.

Setup validates configuration, physical state and nonoverlapping writers;
validation may launch read-only device scans and read private status flags.
Enqueue uses retained references without allocation, upload, readback,
synchronization or rebinding. No rollback is promised after a writer launches.
The standalone private inventory-finalization test helper remains legacy-only;
it is not a mapped native entry point. Untagged legacy direct/prepared callers
retain the same-width contract described below. Native transfer does not
establish resident/checkpoint support by itself. See the separately exercised
[resident walkthrough](https://github.com/uncscode/particula/blob/main/docs/studies/tutorials/working-with-gpu/resident/gpu_resident_multi_timestep.py) for explicit
exact-device restart and fresh species bindings.

Native scientific evidence is in
`particula/gpu/kernels/tests/condensation_native_test.py`: independent scalar
four-substep equations, separate particle/gas changes, V=.25/1/4 conservation,
unequal counts, unequal species widths, latent energy, activity/surface modes,
rejection snapshots and prepared execution. Warp CPU is required when Warp is
installed; CUDA is optional and skips explicitly when unavailable.

#### Temporary untagged direct path

This is a direct low-level Warp path, separate from the CPU strategies and the
[`MassCondensation` runnable](../../processes/condensation.md). Its canonical step import is:

```python
from particula.gpu.kernels import condensation_step_gpu
```

When reusable scratch is needed, import `CondensationScratchBuffers` only from
`particula.gpu.kernels.condensation`. That concrete-module-only sidecar is not
a second step entry point. Its transfer fields have shape
`(n_boxes, n_particles, n_species)` and its property fields have shape
`(n_boxes,)`. Each supplied field must be active-device, stable-shape
`wp.float64`; fields may be omitted independently and use fallback allocations.
Supplied buffers preserve identity and callers must keep them alive and
unmodified through launch completion.

Every successful call executes four equal substeps of `time_step / 4.0`.
Temperature and pressure stay fixed throughout the call, so optimized
kernels compute pure vapor pressure and carrier-gas properties once. Each
substep uses the current particle masses and gas concentrations. It updates
composition-dependent surface tension, limits evaporation to available
particle mass, and shares the available vapor among growing particles.

The returned transfer buffer accumulates the applied changes over all four
substeps. A caller-supplied buffer retains its identity. The work buffer
holds the final raw proposal, before inventory limits. Direct preparation
can synchronize the device to validate inputs and select kernels. Prepared
execution reuses that selection without downloading the particle state.

Invalid inventory or scratch storage fails preflight before mutation. If a
later substep fails, earlier transfers may already have been applied. Keep
a snapshot when a failed call must be retried from its original state.

This direct low-level GPU step uses an optional keyword-only caller-owned
active-device `wp.float64` `latent_heat` sidecar with shape `(n_gas,)` in
each fixed substep. Its shipped rate is
`dm_i/dt = isothermal_rate_i / correction_i`, where
`isothermal_rate_i = k_i * Delta_p_i * M_i / (R * T)`,
`R_specific_i = R / M_i`, and
`correction_i = thermal_factor_i / (R_specific_i * T)`. The source thermal
resistance expression is
`thermal_factor_i = (D_i * L_i * p_surface_i / (T * k_thermal)) * (L_i / (T * R_specific_i) - 1) + R_specific_i * T`,
using the activity- and Kelvin-adjusted `p_surface_i`. Omitting latent heat, or
setting a species entry to exactly zero, takes that species through the exact
isothermal branch.

This expression assumes heat and vapor share a transition factor.
For independent heat transfer, supply `heat_transition_factor` as an
active-device `wp.float64` vector of shape `(n_gas,)` in full gas order.
Entries in (0, 1] multiply bulk heat conductance. In the thermal term
alone, replace `D_i` by `D_i * f_v / f_h`. Each substep updates the vapor
factor with radius and keeps the prescribed heat factor fixed.
Omitted or zero latent heat still gives the isothermal rate. A nonpositive
or nonfinite independent thermal resistance raises an error.
See [Equation 5](../../../theory/dynamics/condensation-equations.md).

Issue #1272 also ships optional keyword-only caller-owned active-device
`wp.float64` `energy_transfer`, shape `(n_boxes, n_gas)`, as write-only
diagnostic output. It requires valid latent heat, is overwritten only after
successful preflight, and is not a third return item. Its signed whole-call
energy for a mapped gas is the sum over particles of the finalized
transfer per particle times its represented count and the gas latent heat.
Finalized transfer is in kg, `L` in J/kg and `Q` in J. Condensation is
positive and evaporation negative (`kg * J/kg = J`). The #1272 diagnostic uses strict
`rtol=1e-12, atol=1e-18` evidence. `thermal_work` is validated but remains
deferred and unused.

This is diagnostic bookkeeping, not temperature feedback, gas mutation or
gas/full-system conservation. The direct step couples finalized particle and
gas transfer through its stated inventory-limited direct coupling, but does not add strategy/
`Runnable` integration, adaptive stepping, graph capture/replay, autodiff
guarantees, or complete condensation parity cross-device certification.

The [GPU condensation parity walkthrough](https://github.com/uncscode/particula/blob/main/docs/studies/validation/condensation/direct-kernel/gpu_condensation_parity_walkthrough.py)
separately reports physics, conservation, and energy evidence for this
fixed-four-substep low-level direct-kernel comparison. Its
[condensation parity walkthrough ownership record](../../../studies/validation/condensation/direct-kernel/qualification.md)
keeps deferred capabilities explicit. Warp CPU is the installed-Warp baseline;
CUDA is optional additive evidence. The caller-owned, write-only
`energy_transfer` output is a diagnostic, not a return value and not temperature
feedback.

Focused fixed-four-substep direct-kernel evidence commands are:
`python docs/studies/validation/condensation/direct-kernel/gpu_condensation_parity_walkthrough.py` and
`pytest examples_tests/gpu_condensation_parity_walkthrough_test.py -q -Werror`.

#### Algorithm modes (`optimized`, `reference`, `mixed_precision`)

`condensation_step_gpu` accepts keyword-only `algorithm_mode` alongside
`reduction` (`"auto"`, `"serial"`, or `"chunked"`):

- `"optimized"` (default): algebraically equivalent FP64 execution that fuses
  proposal evaluation, gating, and evaporation bounding with hoisted
  reciprocals, Fuchs–Sutugin coefficients, static surface-tension-times-molar-mass
  factors, and per-box-gas transport prefactors. Reductions use fused serial
  Kahan passes (`"serial"`), block-cooperative tiled reductions (`"chunked"`),
  deterministic multi-block reductions for large low-box CUDA workloads
  (`n_particles >= 16,384` and `n_boxes * n_gas < 32`), or a single-launch
  four-substep cooperative CUDA kernel for compact single-vapor ideal/κ
  static-surface workloads (`n_particles <= 1,024`).
- `"reference"`: literal multi-stage textbook kernels retained for auditing,
  A/B parity verification, and exact pre-optimization replay.
- `"mixed_precision"` (opt-in): evaluates particle radius (with `1e18` mass
  rescaling to prevent FP32 subnormal underflow), Fuchs–Sutugin transition
  correction, and Kelvin exponential (with automatic FP64 fallback above Kelvin
  ratio 80) in FP32 while keeping activity, pressure difference, latent-heat
  correction, and inventory-limited mass/gas updates in exact FP64. Rejected
  for hybrid flux-guard activity providers and statistical GPU condensation.

See the [prepared GPU qualification benchmark tables](../../../studies/benchmarks/prepared-scaling/qualification.md#fixed-step-resolved-condensation-modes)
for measured RTX 5060 speedups, fusion ablations, and terminal parity bounds.

#### Direct-condensation evidence

| Evidence | Discoverable wrapper | Bounded result and backend |
| --- | --- | --- |
| Independent parity | `particula/gpu/kernels/tests/condensation_test.py` | An independent NumPy fixed-four-substep oracle separately compares final particle masses and gas concentrations for one/multi-box and multi-species cases. Warp CPU is the normal backend when Warp is installed; CUDA is optional additive evidence. |
| Conservation and contracts | `particula/gpu/kernels/tests/condensation_test.py` | Separate concentration-weighted particle-plus-gas inventory checks use `rtol=1e-12`, distinct from independent parity. The wrapper also covers in-place mutation and caller-owned output contracts. |
| Capture limit | `particula/gpu/kernels/tests/condensation_graph_capture_test.py` | Warp CPU capture is capability-skipped because Warp capture requires CUDA. On CUDA, only the public-step host-validation readback inside capture is strict-xfailed; setup and normal calls must still pass. This records an unsupported capability, not replay support. |
| Raw-rate autodiff | `particula/gpu/kernels/tests/condensation_autodiff_test.py` | A one-box fp64 out-of-place `condensation_mass_transfer_kernel` Tape derivative is compared with centered finite differences only in the interior, where inventory finalization positivity and inventory boundaries are inactive. Warp CPU is the normal backend; CUDA is optional. |

This matrix is evidence for `condensation_step_gpu` (proposal gating--thermal correction) or the raw
`condensation_mass_transfer_kernel` (validation) only. It establishes no CPU strategy
or `Runnable` equivalence, performance target, adaptive stepping, new API,
general graph replay, or general differentiability claim. For focused,
warning-clean coverage, run:

```bash
pytest particula/gpu/kernels/tests/condensation_test.py -q -Werror
pytest particula/gpu/kernels/tests/condensation_graph_capture_test.py -q -Werror
pytest particula/gpu/kernels/tests/condensation_autodiff_test.py -q -Werror

# Optional CUDA selections; unavailable CUDA must skip cleanly.
pytest particula/gpu/kernels/tests/condensation_test.py -q -m "warp and cuda" -Werror
pytest particula/gpu/kernels/tests/condensation_graph_capture_test.py -q -m "warp and cuda" -Werror
pytest particula/gpu/kernels/tests/condensation_autodiff_test.py -q -m "warp and cuda" -Werror
```

Warp-backed tests may skip when Warp is missing. CUDA evidence is optional when
CUDA is unavailable; a skip is not GPU execution. thermal correction's CPU skip and narrowly
scoped CUDA strict expected failure document the public-step host-readback
limitation rather than a successful capture replay.

## Backend-selected condensation

Selected condensation is a bounded concrete adapter layer over the existing
native CPU `MassCondensation` runnable and the direct
`condensation_step_gpu` boundary. It is not new physics, a new public runnable,
a scheduler, a resident session, or automatic backend selection. Ownership and
selection boundaries are described in the
[execution-selection guide](../execution.md#execution-selection)
and its [GPU thermodynamics and condensation refresh record](condensation-configuration.md#gpu-thermodynamics-and-condensation-refresh).

| Selection/backend case | Contract |
| --- | --- |
| CPU semantic catalogue | All 48 equal-step/staggered, latent, activity, and surface semantic combinations are declared, including `NONREPRESENTABLE` categories. This is catalogue support only. |
| Selected CPU execution | The concrete adapter accepts declared catalogue metadata but does not bind it to the supplied runnable; it is isothermal only (`latent_heat=False`) and calls the caller-owned `MassCondensation` once. Equal-step or staggered semantics remain CPU-side. |
| Selected Warp execution | Twelve declared profiles cover equal-step, latent heat enabled or disabled, ideal, κ or binary BAT activity, and static or composition-weighted surface tension. Profile preflight requires enabled latent-heat storage, checks activity/surface mode selectors, and validates their particle-width arrays. Native species bindings validate exact carrier ownership separately. |
| Unavailable selected Warp mapping | Staggered/Gauss-Seidel and activity or surface mappings classified as `NONREPRESENTABLE` reject during capability-profile preflight before lazy kernel resolution, native dispatch, or adapter-driven writes; no conversion, approximation, or fallback occurs. |

Warp delegation executes exactly four equal `time_step / 4.0` substeps. Each
substep overwrites and refreshes temperature-driven vapor pressure, then applies
inventory finalization inventory-limited particle/gas coupling. It mutates particle masses, gas
concentration, and derived GPU vapor pressure in place. The caller owns supplied
finalized total-transfer output, scratch/work storage, `latent_heat`, write-only
`energy_transfer`, and validated but deferred `thermal_work` sidecars. Omitted
optional scratch or output buffers may use direct-kernel fallback allocation;
validation may perform permitted device scans or status readbacks. Adapter
dispatch itself performs no hidden transfer, restore, retry, or CPU fallback,
and callers synchronize before host observation.

Bounded integration fixtures use an independent fixed-four-substep inventory finalization oracle
that separately compares particle mass and gas concentration at
`rtol=1e-10, atol=1e-30`. Inventory is checked separately. Warp CPU is the
installed-Warp baseline, and CUDA rows are optional guarded evidence. This does
not claim general
CPU-strategy parity, performance, adaptive stepping, graph capture/replay,
autodiff, multi-GPU, resizing, or full scheduler support. The
[execution guide](../execution.md#execution)
and resident guides define their separate scheduling and lifecycle scope.

