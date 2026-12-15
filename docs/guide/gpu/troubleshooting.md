# Troubleshooting

## Check the Python environment

Run `particula doctor` with Particula 0.5.0 or later. If Warp
is missing, [add the GPU extra](index.md#install-warp-for-your-project).
A successful Warp import only verifies that Python can load it. Use the
checks below to test device visibility and execution separately. On 0.4.1,
start with the import check in the table.

## Direct-kernel troubleshooting

A successful exit from the [direct condensation quick start](../../studies/tutorials/working-with-gpu/direct-kernels/gpu_direct_kernels_quick_start.py)
can mean that the example ran a kernel or only constructed the CPU input.
From the Particula checkout, run it in the environment used by your simulation
and check the reported device.

| Question | Command | How to read the result |
| --- | --- | --- |
| Does Warp see a CUDA device? | `python -c "import warp as wp; print(wp.get_cuda_device_count())"` | A missing `warp` import points to the Python installation. A count of zero means Warp loaded and found no CUDA devices. Check the NVIDIA driver and the environment selected by the launcher. |
| Can the direct workflow run on Warp CPU? | `python docs/studies/tutorials/working-with-gpu/direct-kernels/gpu_direct_kernels_quick_start.py` | `device=cpu, calls=2` identifies two Warp CPU kernel calls. “Warp is unavailable or disabled; no kernel ran” identifies the input-only path. |
| Can the same workflow run on the first CUDA device? | `python docs/studies/tutorials/working-with-gpu/direct-kernels/gpu_direct_kernels_quick_start.py --cuda` | `device=cuda:0, calls=2` confirms execution on that device. This mode requires CUDA and plots the result. |

- **Explicit CPU↔GPU transfer boundary**
  - Kernels operate on Warp-backed container mirrors, not CPU `ParticleData`,
    `GasData`, or `EnvironmentData` objects directly.
  - Move simulation state across the boundary explicitly with `to_warp_*` and
    `from_warp_*`; kernels and runnables do not perform hidden simulation-state
    transfers or top-level fallback imports. The public `prepare()` and
    `snapshot()` methods own those explicit boundaries for prepared runnables. Read-only device validation may
    synchronize and read back status to surface invalid values, including on
    CUDA.
- **Device mismatch across particle, gas, environment, and sidecar buffers**
  - Keep Warp arrays and sidecar buffers such as `rng_states` on the same
    device as the particle/gas/environment inputs used by the kernel call.
  - Treat device-mismatch `ValueError` failures as input validation, not as a
    signal that Particula will migrate arrays automatically.
- **Condensation scratch buffers**
  - Preserve leading `(n_boxes, ...)` layouts. Keep supplied
    `CondensationScratchBuffers` fields on the active device with their
    required stable `wp.float64` shapes: transfer fields use
    `(n_boxes, n_particles, n_species)` and property fields use `(n_boxes,)`.
    Only omitted fields allocate fallback storage independently.
  - Supplied fields preserve caller ownership and identity but are mutable
    work/output storage; do not expect a successful step to leave them
    unmodified.
- **Mixed `environment=` plus scalar `temperature`/`pressure` inputs**
  - Pass either `environment=` or direct temperature/pressure inputs.
  - Do not mix scalar or Warp-array `temperature` / `pressure` values with
    `environment=`; current kernels reject that combination explicitly.
  - When `environment=` is absent, provide both direct inputs. They must be
    positive finite physical values and any direct Warp arrays must be
    compatible with the active device.
- **Species metadata and thermodynamics sidecars**
  - Preserve ordered CPU gas-name metadata when restoring `GasData`, and keep
    thermodynamics-sidecar species order aligned with `gas.molar_mass`.
  - Confirm the configured water-species index addresses a valid species.
- **sequence validation transfer and energy diagnostics**
  - sequence validation inventory-limited applied transfers are expected bounded behavior, not
    CPU-strategy or runnable parity evidence.
  - `energy_transfer` is caller-owned whole-call inventory-limited output. Explicitly
    synchronize before observing it on the host.
- **Gas/environment restore expectations**
  - `from_warp_gas_data()` is intentionally lossy across the helper boundary:
    it restores ordered species names only when you supply them; otherwise it
    generates placeholder names such as `species_0`.
  - GPU-only helper state such as `vapor_pressure` is not restored onto CPU
    `GasData`.
  - `from_warp_environment_data(..., sync=False)` is an explicit expert path;
    manual synchronization remains the caller's responsibility before NumPy
    access.

### Diagnose a gas partitioning mask that cannot be restored

A CPU gas container shares one partitioning decision per species across all
boxes. A device mirror has a row per box. If a download fails after a
multi-box calculation, inspect the device mask before changing the gas data.
Start with `gpu_gas` and the ordered `gas_names` from the
[gas transfer example](transfers.md#verify-gas-species-identity-after-a-round-trip).
Check the shape and values before comparing boxes. Two identical
rows can both contain an invalid flag.

```python
import numpy as np

mask = gpu_gas.partitioning.numpy()
if mask.shape != gpu_gas.concentration.shape or mask.shape[0] == 0:
    raise ValueError("Expected a mask matching a nonempty gas array.")
invalid = np.argwhere(~np.isin(mask, [0, 1]))
if invalid.size:
    for box, column in invalid:
        print(int(box), gas_names[column], int(mask[box, column]))
    raise ValueError("Trace nonbinary flags back to the mask writer.")

boxes, species = np.nonzero(mask != mask[0])
differences = [(int(box), gas_names[column]) for box, column in zip(boxes, species)]
print(differences)
```

For two rows of `[0, 2]` the check reports `0 water 2` and `1 water 2`.
Casting the array to Boolean would silently turn each 2 into a true
flag. Correct the source of the values before attempting a restore.

For rows `[0, 1]` and `[1, 1]` ordered as tracer and water, the result is
`[(1, 'tracer')]`. If every box should use the same chemistry, trace the
first unexpected value back to the code that populated or updated the mask.
If the difference is intentional, retain the per-box values with the device
results. Selecting the first row for every box would silently change which
species can partition.

### Focused reproduction commands

These focused commands provide distinct evidence; none establishes either of
the other evidence classes.

| Command | Evidence |
| --- | --- |
| `pytest examples_tests/gpu_direct_kernels_example_test.py -q` | Quick-start regression. |
| `pytest particula/gpu/kernels/tests/condensation_test.py -q -Werror` | Primary direct CPU-oracle particle-mass/gas-concentration parity matrix. |
| `pytest particula/gpu/kernels/tests/condensation_stiffness_test.py -q -Werror` | Bounded direct-step stiffness coverage. |
| `pytest particula/gpu/kernels/tests/slot_management_test.py -q -Werror` | Fixed-slot activation mapping, caller-owned sidecars, and preflight state-safety coverage. |
| `pytest particula/gpu/dynamics/tests/coagulation_funcs_test.py -q -Werror` | Deterministic GPU coagulation pair-helper parity. |
| `pytest particula/gpu/kernels/tests/coagulation_test.py -q -Werror` | Direct coagulation coverage, including singleton sedimentation and ST1956 configurations, direct/environment inputs, caller-owned output/RNG behavior, conservation, and rejected-call state safety. |
| `pytest particula/gpu/kernels/tests/coagulation_validation_test.py -q -m "warp and gpu_parity" -Werror` | Fixed-mask deterministic/ownership evidence. |
| `pytest particula/gpu/kernels/tests/coagulation_stochastic_validation_test.py -q -m "warp and stochastic and not cuda" -Werror` | Stochastic evidence. |
| `pytest particula/integration_tests/condensation_latent_heat_conservation_test.py -q` | CPU integration/inventory-conservation evidence (separate particle-plus-gas inventory conservation checks); not direct-GPU validation. |
| `pytest particula/integration_tests/condensation_particle_resolved_test.py -q` | CPU integration evidence for particle-resolved condensation; not direct-GPU validation. |
| `pytest examples_tests/condensation_latent_heat_example_test.py -q -Werror` | CPU example runtime and latent-heat energy/bookkeeping checks; not direct-GPU validation. |

The required baseline is Warp `device="cpu"` when Warp is installed. The
parity matrix, inventory conservation checks, and latent-heat energy/bookkeeping
checks are separate: no one class proves either of the others.

**Optional/local CUDA evidence:**

```bash
pytest particula/gpu/kernels/tests/condensation_test.py -q -m "warp and cuda" -Werror
pytest particula/gpu/kernels/tests/coagulation_stochastic_validation_test.py -q -m "warp and cuda" -Werror
```

This is additive to the required Warp `device="cpu"` baseline and skips
cleanly when CUDA is unavailable.

The [GPU condensation parity walkthrough](../../studies/validation/condensation/direct-kernel/gpu_condensation_parity_walkthrough.py)
and its [condensation parity walkthrough ownership record](../../studies/validation/condensation/direct-kernel/qualification.md)
document bounded physics, conservation, and energy evidence only. They retain
the fixed-four-substep low-level direct-kernel boundary: Warp CPU is the
installed-Warp baseline and CUDA is optional additive evidence, not required
support. `energy_transfer` remains caller-owned, write-only diagnostic output,
not a return value or temperature feedback mechanism (`kg * J/kg = J`).

