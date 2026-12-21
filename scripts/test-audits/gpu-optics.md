# GPU budgets, conversions, profiling and optical references

[Issue #1947](https://github.com/uncscode/particula/issues/1947) asks which
defects can survive matching totals, round trips and plausible timings.
The revised checks preserve all earlier selectors. They also expose a
resource leak in the profiling harness. Each reader now closes its pipe
after EOF or excessive output. Simulation code and CI selections are unchanged.

## Inventory and reproduction

Each entry is a count of test families followed by collected cases. A family
is a file, any class and a function before its parameter suffix.

| Scope | 4279f669 | 726cd615 | Revised |
| --- | ---: | ---: | ---: |
| GPU | 114 / 324 | 114 / 324 | 115 / 326 |
| Conversion | 125 / 217 | 125 / 217 | 126 / 219 |
| Profiles | 159 / 262 | 159 / 262 | 160 / 263 |
| Optics | 101 / 331 | 102 / 332 | 103 / 333 |
| Additional shortwave transport | — | 11 / 11 | 11 / 11 |

All 1,134 pinned IDs survived. Main added the missing-order rejection in
angular_test.py and 11 shortwave cases. The large-sphere reference now
shares radial work across indices without changing selectors. This change
adds six cases, for 1,152 in 39 files. No test definition in these files
is absent from the opt-in inventory on the CUDA host. The default run
omits 31 benchmark cases and 16 safety cases because both modules import
the opt-in benchmark. The two Nsight nodes collect but skip by default.

Save this path list before switching revisions. Use the first 38 files for
the pin. Run from the repository root with the scientific test dependencies,
Warp and the same device availability. The full opt-in command below only
collects. Limit execution to the named benchmark selectors.

```bash
mapfile -t files < <(sed -n 's/^### `\(particula\/.*_test.py\)`$/\1/p' scripts/test-audits/gpu-optics.md)
export PYTHONPATH="$PWD:$PWD/packages/particula-aiomfac/src"
python -m pytest --collect-only --benchmark -Werror -q "${files[@]}"
python -m coverage run --branch --source=particula -m pytest -q -Werror -ra "${files[@]}"
python -m coverage json --include='particula/gpu/*,particula/optics/*,particula/execution/*' --omit='*/tests/*'
python -m pytest --benchmark -q -Werror -ra particula/gpu/tests/benchmark_safety_test.py particula/gpu/tests/benchmark_test.py::test_mass_precision_projection_benchmark
python -m pytest --benchmark -q -Werror -ra 'particula/gpu/tests/benchmark_test.py::test_condensation_scaling[1x1k]' 'particula/gpu/tests/benchmark_test.py::test_coagulation_scaling[1x500]' particula/gpu/tests/benchmark_test.py::test_wp_func_benchmarks particula/gpu/tests/profiling_smoke_test.py
```

On Linux with NumPy, Warp CPU and a GeForce RTX 5060, the default selection
passed 1,103 tests on each of Python 3.12, 3.13 and 3.14. Four skips include
two module skips and two Nsight nodes. The normal slow and performance
filter retained all 1,105 collected IDs. The safety and projection command
passed 19 more on each version. Python 3.12 also passed both small CUDA
benchmarks and the five Warp function timings with 100,000 CUDA evaluations
per function. Both Nsight probes skipped on unexpected version banners.
The probes previously raised unclosed pipe warnings under -Werror.
Neither the skipped tools nor fake bindings establish profiler measurements.
The other 25 opt-in benchmark cases were collected only. These results
do not measure hosted cost, speedup or the full PR suites.

The Python 3.12 default run on 726cd615 passed 1,097 tests. Comparing exact
sets of executed lines and branch pairs by path, both runs hit 6,282 lines
and 1,212 branches in gpu, 2,264 and 492 in optics, and 6,684 and 1,246
in execution. This excludes test helpers and compiled device instructions.

## Fault checks

Each row describes one temporary change in a separate source copy.
The indicated module or selection passed with the old checks and failed
with the revised ones. These are local comparisons within that selection.

| Perturbation | Detecting selection |
| --- | --- |
| Omit elapsed time from gross inflow only | communication_parity on CPU and CUDA |
| Halve the fraction exchanged between parcels | statistical_particles_resident on CPU and CUDA |
| Reverse uploaded box volumes | conversion on CPU and CUDA |
| Collapse the inspection mask to the last row | conversion with -k partitioning |
| Start the clock before the warmup barrier | benchmark_helpers with -k timing_helpers |
| Stop the diffusion clock before launch and synchronization | benchmark_helpers with -k benchmark_gpu_wp_funcs |
| Run one projection while reporting 5,000 | benchmark_helpers with -k projection_benchmark |
| Perform one operation per sample regardless of replay count | benchmark_helpers with -k profile_row |
| Return input fp64 masses for the absolute fp32 candidate | mass_precision_metrics with -k candidate_precision |
| Zero raw Mueller S12 below 1e-20 in magnitude | angular, weak dipole case |

The tests in `test(gpu): verify box budgets, timed work and weak optical
signals` still accepted all-zero collision pairs, distinct pairs with an
inactive slot and a missing wait after process overflow. The revised tests
reject both pair faults on Warp CPU and CUDA and detect the omitted wait.
Separate local subprocess probes with a 4 KiB cap and a two-second timeout
verified closed pipes and reaped children on both overflow and timeout.
All 109 cases in the two affected modules then passed on each Python
version without the perturbations.

A separate density alias fault already failed on main. The completed-child
and overflow pipe checks both failed against the old runner. Keep the
output cap and exact version checks in place even when a tool is unavailable.

## Evidence boundaries

- The communication examples use exactly representable fractions. Box
  volume converts kg/m³ to kg before transport. The statistical exchange
  uses extensive quantities. It does not exercise simultaneous failures in
  multiple active coagulation boxes or unequal-weight direct coagulation.
  CPU and CUDA sequences check the same invariants independently. A CUDA
  parameter can be absent at collection or skip on a CPU-only host.
- The copied upload guarantee concerns the original input. Warp CPU
  readback may expose views into mirror storage. Caller-supplied gas names
  stay on the host. The inspection-only mask loses box variation and is
  unsuitable for exact restart. The adaptive coagulation wrapper checks
  array schema before invoking the population guard, so the sentinel
  tests below establish only the named preparation boundaries.
- Scripted clocks cover call order, excluding fixture preparation and
  warmup from the interval. A first warmup may compile kernels. These tests
  do not isolate actual compilation latency, qualify WARP_PROFILE hooks
  or validate the full paired capture campaign. Precision projections
  exercise NumPy representations, not reduced-precision device arithmetic.
- The two PyMieScatt fixtures under particula/optics/tests/data record
  revision 1e79410c21fc9ef36088dd06fee83a31aa42b0dc and the same source
  digest. Check output order before comparing pressure and backscatter.
  The sphere table below x = 0.051 is excluded from the efficiency
  comparison. Selected inconsistent rows use the independent SciPy Bessel
  calculation. At x = 10000 and index 0.2 + 3i, high_precision_angular.json
  records 10,100 terms and checks at 2,000 and 2,200 decimal digits.
  These saved references were inspected, not regenerated.
- The new synthetic dipole uses x = 0.0001 in a nonabsorbing medium.
  The perpendicular differential area is k⁴r⁶ times the squared modulus
  of the dielectric contrast. Multiplying by 4π gives radar backscatter.
  Integrating the unpolarized pattern gives 8π/3 times that perpendicular
  area. The comparison allows first corrections of order x² and uses
  zero absolute tolerance on areas. It does not resolve every weak
  absorption or polarization component at large size parameters.

## Reading the decisions

Append two colons and an entire line from a block to its file heading to
form an exact pytest node ID. Keep parameter variants together with the
decision above them. Strengthen identifies new or revised checks.

## GPU

### `particula/gpu/tests/communication_parity_test.py`

Keep the direct communication kernels against NumPy ledgers. Closed paths check volume changes and ordering, open paths check separate inflow and outflow, and sparse slots check capacity and signed charge.

```text
test_gas_and_volume_match_independent_multibox_oracle[chain-expansion-cpu]
test_gas_and_volume_match_independent_multibox_oracle[chain-expansion-cuda]
test_gas_and_volume_match_independent_multibox_oracle[reciprocal-compression-cpu]
test_gas_and_volume_match_independent_multibox_oracle[reciprocal-compression-cuda]
test_open_boundary_accounting_matches_independent_oracle[cpu]
test_open_boundary_accounting_matches_independent_oracle[cuda]
test_repeated_one_dimensional_calls_match_sequential_oracles[registered-cpu]
test_repeated_one_dimensional_calls_match_sequential_oracles[registered-cuda]
test_repeated_one_dimensional_calls_match_sequential_oracles[permuted-cpu]
test_repeated_one_dimensional_calls_match_sequential_oracles[permuted-cuda]
test_particle_transport_conserves_sparse_multibox_inventories[cpu]
test_particle_transport_conserves_sparse_multibox_inventories[cuda]
```

Strengthen gas_communication_step_gpu with hand-calculated kilograms. Simultaneous boundary terms cancel in the total. Each gross ledger and internal donor must still use the original box inventory.

```text
test_simultaneous_boundary_and_internal_fluxes[cpu]
test_simultaneous_boundary_and_internal_fluxes[cuda]
```

### `particula/gpu/tests/cuda_availability_test.py`

Keep cuda_availability against injected probe outcomes. An absent device, a failed probe and an unrelated warning require distinct handling even when no kernel runs.

```text
test_cuda_available_ignores_warp_pack_warning
test_cuda_available_is_warning_clean_for_targeted_pack_warning
test_cuda_available_preserves_unrelated_deprecation_warnings
test_warp_devices_returns_cpu_only_without_cuda
test_warp_devices_returns_cpu_and_cuda_when_available
test_cuda_available_returns_false_when_probe_raises
test_warp_devices_remains_cpu_only_when_probe_raises
test_cuda_skip_reason_matches_shared_contract
```

### `particula/gpu/tests/kernel_exports_test.py`

Keep the kernels package export list and fresh-process checks. Public imports, private buffers and lazy access to one module exercise different ways eager imports could break unrelated kernels.

```text
test_gpu_top_level_does_not_reexport_kernel_steps
test_kernels_package_publishes_lazy_dilution_metadata
test_public_kernels_package_exports_supported_step_function[adaptive_coagulation_step_gpu]
test_public_kernels_package_exports_supported_step_function[coagulation_step_gpu]
test_public_kernels_package_exports_supported_step_function[activate_slots_gpu]
test_public_kernels_package_exports_supported_step_function[condensation_step_gpu]
test_public_kernels_package_exports_supported_step_function[dilution_step_gpu]
test_public_kernels_package_exports_supported_step_function[nucleation_step_gpu]
test_public_kernels_package_exports_supported_step_function[resampling_step_gpu]
test_public_kernels_package_exports_supported_step_function[wall_loss_step_gpu]
test_kernels_package_all_is_exact_supported_surface
test_kernels_package_keeps_resampling_buffers_concrete_module_only
test_kernels_package_keeps_p4_scaling_concrete_module_only
test_kernels_package_registers_resampling_as_a_lazy_public_step
test_kernels_package_keeps_dilution_module_lazy_in_fresh_process
test_kernels_package_keeps_nucleation_module_lazy_in_fresh_process
test_kernels_package_does_not_export_internal_helpers[brownian_coagulation_kernel]
test_kernels_package_does_not_export_internal_helpers[apply_coagulation_kernel]
test_kernels_package_does_not_export_internal_helpers[apply_mass_transfer_kernel]
test_kernels_package_does_not_export_internal_helpers[condensation_mass_transfer_kernel]
test_kernels_package_does_not_export_internal_helpers[initialize_coagulation_rng_states]
test_concrete_kernel_modules_still_expose_supported_and_internal_symbols
test_kernels_package_lazily_imports_only_requested_symbol
test_kernels_package_keeps_unrelated_broken_module_from_blocking_symbol
```

### `particula/gpu/tests/population_boundary_test.py`

Keep the metadata-only sentinel. Each preparation entry must reject an unsupported population or absent map before touching array data. These private entry points do not certify every public wrapper.

```text
test_staged_nucleation_requires_metadata_and_binding[0-nucleation-_preflight_nucleation]
test_staged_nucleation_requires_metadata_and_binding[1-nucleation-_preflight_nucleation]
test_staged_nucleation_requires_metadata_and_binding[2-nucleation-_preflight_nucleation]
test_staged_nucleation_requires_metadata_and_binding[3-nucleation-_preflight_nucleation]
test_native_condensation_requires_binding_before_payload_access
test_native_coagulation_rejects_unsupported_population_before_payload[1]
test_native_coagulation_rejects_unsupported_population_before_payload[2]
test_native_wall_loss_rejects_unsupported_population_before_payload[1]
test_native_wall_loss_rejects_unsupported_population_before_payload[2]
test_exhaustion_requires_native_metadata_before_payload[None-resampling_step_gpu]
test_exhaustion_requires_native_metadata_before_payload[None-_prepare_resampling_step_gpu]
test_exhaustion_requires_native_metadata_before_payload[None-representative_volume_scaling_step_gpu]
test_exhaustion_requires_native_metadata_before_payload[None-_prepare_representative_volume_scaling_step_gpu]
test_exhaustion_requires_native_metadata_before_payload[0-resampling_step_gpu]
test_exhaustion_requires_native_metadata_before_payload[0-_prepare_resampling_step_gpu]
test_exhaustion_requires_native_metadata_before_payload[0-representative_volume_scaling_step_gpu]
test_exhaustion_requires_native_metadata_before_payload[0-_prepare_representative_volume_scaling_step_gpu]
test_exhaustion_requires_native_metadata_before_payload[1-resampling_step_gpu]
test_exhaustion_requires_native_metadata_before_payload[1-_prepare_resampling_step_gpu]
test_exhaustion_requires_native_metadata_before_payload[1-representative_volume_scaling_step_gpu]
test_exhaustion_requires_native_metadata_before_payload[1-_prepare_representative_volume_scaling_step_gpu]
test_exhaustion_requires_native_metadata_before_payload[2-resampling_step_gpu]
test_exhaustion_requires_native_metadata_before_payload[2-_prepare_resampling_step_gpu]
test_exhaustion_requires_native_metadata_before_payload[2-representative_volume_scaling_step_gpu]
test_exhaustion_requires_native_metadata_before_payload[2-_prepare_representative_volume_scaling_step_gpu]
```

### `particula/gpu/tests/process_sequence_test.py`

Keep conversion guards, snapshots and fixture validation against authored layouts. Zero capacity, aliases, NaNs and replaced owners can defeat ordinary equality checks.

```text
test_conversion_guard_blocks_intermediate_restore_and_allows_final_restore
test_process_fixtures_have_repeatable_valid_schema[one_box_sparse]
test_process_fixtures_have_repeatable_valid_schema[multi_box_sparse]
test_process_fixture_species_arrays_are_independently_owned
test_fixture_schema_accepts_zero_box_and_zero_capacity[shape0]
test_fixture_schema_accepts_zero_box_and_zero_capacity[shape1]
test_snapshot_helpers_detect_replacement_mutation_and_nan_safely
test_snapshot_helpers_detect_representation_level_mutations
test_rejected_local_alias_validation_preserves_all_named_owners
test_dilution_and_slot_local_validation_rejects_without_mutation
test_malformed_local_fixtures_reject_without_mutation[masses-value0-masses must use]
test_malformed_local_fixtures_reject_without_mutation[volume-value1-volume must be]
test_malformed_local_fixtures_reject_without_mutation[gas_concentration-value2-gas_concentration must be]
test_warp_mirrors_fresh_fixture_and_preserves_stale_sidecars
```

Keep the local inventory, exponential dilution, removal, slot and exhaustion controls. Known outcomes distinguish a bad expectation from bad kernel results and check the equal-count fixture transformation.

```text
test_inventory_transfers_conserve_per_box_and_species[one_box_sparse]
test_inventory_transfers_conserve_per_box_and_species[multi_box_sparse]
test_dilution_wall_loss_and_slot_helpers_match_direct_expectations[one_box_sparse]
test_dilution_wall_loss_and_slot_helpers_match_direct_expectations[multi_box_sparse]
test_accounting_helpers_cover_charge_coagulation_and_boundaries
test_dilution_expectation_handles_scalar_per_box_and_no_op_cases
test_wall_loss_and_slot_expectations_cover_boundary_layouts
test_exhaustion_expectations_select_policies_and_preserve_failed_inputs
test_sequence_equal_weight_derivative_preserves_particle_inventories[one_box_sparse]
test_sequence_equal_weight_derivative_preserves_particle_inventories[multi_box_sparse]
```

Strengthen the five-process sequence on each device. Check each launch prefix against the previously active slots, reject self-pairs and compare surviving multiplicities. Unweighted per-slot sums alone miss count changes.

```text
test_resident_sequence_composes_five_direct_boundaries[one_box_sparse]
test_resident_sequence_composes_five_direct_boundaries[multi_box_sparse]
test_resident_sequence_composes_five_direct_boundaries_cuda[multi_box_sparse]
```

Keep direct positive, disabled and zero-work steps. Byte snapshots catch unwanted writes, precursor budgets catch free births and the binomial band checks aggregate neutral removal separately.

```text
test_condensation_preserves_disabled_original_fixture_lanes[one_box_sparse]
test_condensation_preserves_disabled_original_fixture_lanes[multi_box_sparse]
test_zero_time_direct_calls_are_byte_exact_no_op[one_box_sparse]
test_zero_time_direct_calls_are_byte_exact_no_op[multi_box_sparse]
test_positive_time_nucleation_admits_slots_removes_gas_and_conserves
test_zero_dilution_coefficient_is_byte_exact_no_op[one_box_sparse]
test_zero_dilution_coefficient_is_byte_exact_no_op[multi_box_sparse]
test_neutral_wall_loss_aggregate_removal_stays_within_binomial_band
```

Keep each preflight rejection against named storage snapshots. Bad inputs, output layout, unsupported counts and process configuration can fail at different write boundaries.

```text
test_condensation_preflight_rejects_invalid_metadata_without_mutation[scratch_buffers-value0-scratch_buffers must be a CondensationScratchBuffers]
test_condensation_preflight_rejects_invalid_metadata_without_mutation[thermodynamics-value1-thermodynamics must be a ThermodynamicsConfig]
test_coagulation_preflight_rejects_invalid_output_schema_without_mutation[collision_pairs-warp_float64-collision_pairs buffer must use dtype int32]
test_coagulation_preflight_rejects_invalid_output_schema_without_mutation[rng_states-warp_float64-rng_states buffer must use dtype uint32]
test_dilution_preflight_rejects_invalid_inputs_without_mutation[coefficient-warp_int32-coefficient must use]
test_dilution_preflight_rejects_invalid_inputs_without_mutation[coefficient--0.1-coefficient must be finite and nonnegative]
test_dilution_preflight_rejects_invalid_inputs_without_mutation[time_step--1.0-time_step]
test_wall_loss_preflight_rejects_invalid_configuration_without_mutation[config-None-config must be a NeutralWallLossConfig]
test_wall_loss_preflight_rejects_invalid_configuration_without_mutation[rng_states-warp_float64-rng_states must use dtype uint32]
test_nucleation_preflight_rejects_invalid_inputs_without_mutation[scratch-value0-scratch must be NucleationScratchBuffers]
test_nucleation_preflight_rejects_invalid_inputs_without_mutation[exhaustion_controls-value1-controls must be NucleationExhaustionControls]
test_original_unequal_weights_reject_coagulation_without_mutation[one_box_sparse]
test_original_unequal_weights_reject_coagulation_without_mutation[multi_box_sparse]
```

### `particula/gpu/tests/statistical_algorithm_mode_test.py`

Keep explicit algorithm admission. Unsupported names and conflicting carrier selections must fail before execution.

```text
test_invalid_algorithm_mode_fails_closed[fast]
test_invalid_algorithm_mode_fails_closed[OPT]
test_invalid_algorithm_mode_fails_closed[]
test_invalid_algorithm_mode_fails_closed[None]
test_invalid_algorithm_mode_fails_closed[1]
test_invalid_algorithm_mode_fails_closed[True]
test_direct_carriers_reject_conflicting_algorithm_mode
```

Keep statistical optimized versus reference execution across distinct processes, samplers and charged interactions. Different strategies, block layouts and continuation guards expose mode drift. Shared models limit physical independence.

```text
test_statistical_coagulation_opt_matches_ref[cpu-full_pairs]
test_statistical_coagulation_opt_matches_ref[cpu-size_first]
test_statistical_coagulation_opt_matches_ref[cuda:0-full_pairs]
test_statistical_coagulation_opt_matches_ref[cuda:0-size_first]
test_statistical_coagulation_general_mechanisms_opt_matches_ref[cpu-strategy0]
test_statistical_coagulation_general_mechanisms_opt_matches_ref[cpu-strategy1]
test_statistical_coagulation_general_mechanisms_opt_matches_ref[cpu-strategy2]
test_statistical_coagulation_general_mechanisms_opt_matches_ref[cpu-strategy3]
test_statistical_coagulation_general_mechanisms_opt_matches_ref[cuda:0-strategy0]
test_statistical_coagulation_general_mechanisms_opt_matches_ref[cuda:0-strategy1]
test_statistical_coagulation_general_mechanisms_opt_matches_ref[cuda:0-strategy2]
test_statistical_coagulation_general_mechanisms_opt_matches_ref[cuda:0-strategy3]
test_statistical_condensation_opt_matches_ref_and_checkpoint_guard[cpu-serial]
test_statistical_condensation_opt_matches_ref_and_checkpoint_guard[cpu-chunked]
test_statistical_condensation_opt_matches_ref_and_checkpoint_guard[cpu-auto]
test_statistical_condensation_opt_matches_ref_and_checkpoint_guard[cuda:0-serial]
test_statistical_condensation_opt_matches_ref_and_checkpoint_guard[cuda:0-chunked]
test_statistical_condensation_opt_matches_ref_and_checkpoint_guard[cuda:0-auto]
test_statistical_loss_opt_matches_ref_and_checkpoint_guard[cpu-<lambda>0-expected]
test_statistical_loss_opt_matches_ref_and_checkpoint_guard[cpu-<lambda>0-binomial]
test_statistical_loss_opt_matches_ref_and_checkpoint_guard[cpu-<lambda>1-expected]
test_statistical_loss_opt_matches_ref_and_checkpoint_guard[cpu-<lambda>1-binomial]
test_statistical_loss_opt_matches_ref_and_checkpoint_guard[cpu-<lambda>2-expected]
test_statistical_loss_opt_matches_ref_and_checkpoint_guard[cpu-<lambda>2-binomial]
test_statistical_loss_opt_matches_ref_and_checkpoint_guard[cpu-<lambda>3-expected]
test_statistical_loss_opt_matches_ref_and_checkpoint_guard[cpu-<lambda>3-binomial]
test_statistical_loss_opt_matches_ref_and_checkpoint_guard[cuda:0-<lambda>0-expected]
test_statistical_loss_opt_matches_ref_and_checkpoint_guard[cuda:0-<lambda>0-binomial]
test_statistical_loss_opt_matches_ref_and_checkpoint_guard[cuda:0-<lambda>1-expected]
test_statistical_loss_opt_matches_ref_and_checkpoint_guard[cuda:0-<lambda>1-binomial]
test_statistical_loss_opt_matches_ref_and_checkpoint_guard[cuda:0-<lambda>2-expected]
test_statistical_loss_opt_matches_ref_and_checkpoint_guard[cuda:0-<lambda>2-binomial]
test_statistical_loss_opt_matches_ref_and_checkpoint_guard[cuda:0-<lambda>3-expected]
test_statistical_loss_opt_matches_ref_and_checkpoint_guard[cuda:0-<lambda>3-binomial]
test_statistical_nucleation_opt_matches_ref_and_checkpoint_guard[cpu]
test_statistical_nucleation_opt_matches_ref_and_checkpoint_guard[cuda:0]
test_statistical_ions_and_coupled_pipeline_opt_matches_ref[cpu]
test_statistical_ions_and_coupled_pipeline_opt_matches_ref[cuda:0]
test_adaptive_statistical_condensation_opt_matches_ref[cpu-rk23]
test_adaptive_statistical_condensation_opt_matches_ref[cpu-ros3]
test_adaptive_statistical_condensation_opt_matches_ref[cuda:0-rk23]
test_adaptive_statistical_condensation_opt_matches_ref[cuda:0-ros3]
test_statistical_chemistry_opt_matches_ref_and_guards_resume[cpu-bulk]
test_statistical_chemistry_opt_matches_ref_and_guards_resume[cpu-uptake]
test_statistical_chemistry_opt_matches_ref_and_guards_resume[cuda:0-bulk]
test_statistical_chemistry_opt_matches_ref_and_guards_resume[cuda:0-uptake]
test_multiblock_chemistry_matches_reference[cpu]
test_multiblock_chemistry_matches_reference[cuda:0]
test_combined_mean_settling_multi_event_matches_reference[cpu]
test_combined_mean_settling_multi_event_matches_reference[cuda:0]
test_all_charged_models_multi_event_matches_reference[cpu-HardSphereKernelStrategy]
test_all_charged_models_multi_event_matches_reference[cpu-CoulombDyachkov2007KernelStrategy]
test_all_charged_models_multi_event_matches_reference[cpu-CoulombGatti2008KernelStrategy]
test_all_charged_models_multi_event_matches_reference[cpu-CoulombGopalakrishnan2012KernelStrategy]
test_all_charged_models_multi_event_matches_reference[cuda:0-HardSphereKernelStrategy]
test_all_charged_models_multi_event_matches_reference[cuda:0-CoulombDyachkov2007KernelStrategy]
test_all_charged_models_multi_event_matches_reference[cuda:0-CoulombGatti2008KernelStrategy]
test_all_charged_models_multi_event_matches_reference[cuda:0-CoulombGopalakrishnan2012KernelStrategy]
```

### `particula/gpu/tests/statistical_coagulation_test.py`

Keep statistical coagulation rates and event comparisons. Native tickets, daughter shapes, depletion, fractional tails and charged limiting rates exercise different parts of the sampling law.

```text
test_multiple_generations_match_native_tickets[cpu-count0]
test_multiple_generations_match_native_tickets[cpu-count1]
test_multiple_generations_match_native_tickets[cuda:0-count0]
test_multiple_generations_match_native_tickets[cuda:0-count1]
test_fractional_tail_and_device_limit[cpu]
test_fractional_tail_and_device_limit[cuda:0]
test_refined_flank_total_rate_and_daughter_shape[cpu]
test_refined_flank_total_rate_and_daughter_shape[cuda:0]
test_all_native_encounters_drive_the_weighted_race[cpu]
test_all_native_encounters_drive_the_weighted_race[cuda:0]
test_depleted_self_collision_matches_reference_hazard_and_budget[cpu]
test_depleted_self_collision_matches_reference_hazard_and_budget[cuda:0]
test_charged_hard_sphere_mfp_underflow_matches_reference[cpu]
test_charged_hard_sphere_mfp_underflow_matches_reference[cuda:0]
```

Keep staged failures, checkpoint ownership and workspace accounting. Counter overflow, rounded debits, rate overflow and mutable snapshots can each invalidate restart.

```text
test_staged_failure_preserves_parent_and_restart[cpu]
test_staged_failure_preserves_parent_and_restart[cuda:0]
test_unrepresentable_clock_counter_and_charge_preserve_state[cpu]
test_unrepresentable_clock_counter_and_charge_preserve_state[cuda:0]
test_single_unit_debit_cannot_round_to_two[cpu]
test_single_unit_debit_cannot_round_to_two[cuda:0]
test_exported_checkpoint_owns_every_array[cpu]
test_exported_checkpoint_owns_every_array[cuda:0]
test_inexact_fractional_cross_debit_rolls_back[cpu]
test_inexact_fractional_cross_debit_rolls_back[cuda:0]
test_multiblock_rate_overflow_preserves_state[cpu]
test_multiblock_rate_overflow_preserves_state[cuda:0]
test_optimized_workspace_bytes_accounts_for_scratch[cpu]
test_optimized_workspace_bytes_accounts_for_scratch[cuda:0]
```

### `particula/gpu/tests/statistical_loss_test.py`

Keep WarpStatisticalLoss against native sink accounting, expected survival and binomial ensembles. Retirement, subnormal survivors, overflow and gas dilution are separate numerical limits. Spherical loss uses its documented coefficient allowance.

```text
test_resident_survival_common_reference_and_checkpoint[cpu-expected-None]
test_resident_survival_common_reference_and_checkpoint[cpu-expected-strategy1]
test_resident_survival_common_reference_and_checkpoint[cpu-expected-strategy2]
test_resident_survival_common_reference_and_checkpoint[cpu-expected-strategy3]
test_resident_survival_common_reference_and_checkpoint[cpu-expected-strategy4]
test_resident_survival_common_reference_and_checkpoint[cpu-expected-strategy5]
test_resident_survival_common_reference_and_checkpoint[cpu-expected-strategy6]
test_resident_survival_common_reference_and_checkpoint[cpu-expected-strategy7]
test_resident_survival_common_reference_and_checkpoint[cpu-expected-strategy8]
test_resident_survival_common_reference_and_checkpoint[cpu-expected-strategy9]
test_resident_survival_common_reference_and_checkpoint[cpu-binomial-None]
test_resident_survival_common_reference_and_checkpoint[cpu-binomial-strategy1]
test_resident_survival_common_reference_and_checkpoint[cpu-binomial-strategy2]
test_resident_survival_common_reference_and_checkpoint[cpu-binomial-strategy3]
test_resident_survival_common_reference_and_checkpoint[cpu-binomial-strategy4]
test_resident_survival_common_reference_and_checkpoint[cpu-binomial-strategy5]
test_resident_survival_common_reference_and_checkpoint[cpu-binomial-strategy6]
test_resident_survival_common_reference_and_checkpoint[cpu-binomial-strategy7]
test_resident_survival_common_reference_and_checkpoint[cpu-binomial-strategy8]
test_resident_survival_common_reference_and_checkpoint[cpu-binomial-strategy9]
test_resident_survival_common_reference_and_checkpoint[cuda:0-expected-None]
test_resident_survival_common_reference_and_checkpoint[cuda:0-expected-strategy1]
test_resident_survival_common_reference_and_checkpoint[cuda:0-expected-strategy2]
test_resident_survival_common_reference_and_checkpoint[cuda:0-expected-strategy3]
test_resident_survival_common_reference_and_checkpoint[cuda:0-expected-strategy4]
test_resident_survival_common_reference_and_checkpoint[cuda:0-expected-strategy5]
test_resident_survival_common_reference_and_checkpoint[cuda:0-expected-strategy6]
test_resident_survival_common_reference_and_checkpoint[cuda:0-expected-strategy7]
test_resident_survival_common_reference_and_checkpoint[cuda:0-expected-strategy8]
test_resident_survival_common_reference_and_checkpoint[cuda:0-expected-strategy9]
test_resident_survival_common_reference_and_checkpoint[cuda:0-binomial-None]
test_resident_survival_common_reference_and_checkpoint[cuda:0-binomial-strategy1]
test_resident_survival_common_reference_and_checkpoint[cuda:0-binomial-strategy2]
test_resident_survival_common_reference_and_checkpoint[cuda:0-binomial-strategy3]
test_resident_survival_common_reference_and_checkpoint[cuda:0-binomial-strategy4]
test_resident_survival_common_reference_and_checkpoint[cuda:0-binomial-strategy5]
test_resident_survival_common_reference_and_checkpoint[cuda:0-binomial-strategy6]
test_resident_survival_common_reference_and_checkpoint[cuda:0-binomial-strategy7]
test_resident_survival_common_reference_and_checkpoint[cuda:0-binomial-strategy8]
test_resident_survival_common_reference_and_checkpoint[cuda:0-binomial-strategy9]
test_rejected_device_step_and_complete_retirement[cpu]
test_rejected_device_step_and_complete_retirement[cuda:0]
test_representable_tiny_survivors_and_capped_binomial_work[cpu]
test_representable_tiny_survivors_and_capped_binomial_work[cuda:0]
test_physical_member_binomial_ensemble[cpu]
test_physical_member_binomial_ensemble[cuda:0]
test_subnormal_expected_survival_rounding[cpu-706.0]
test_subnormal_expected_survival_rounding[cpu-708.0]
test_subnormal_expected_survival_rounding[cpu-744.0]
test_subnormal_expected_survival_rounding[cpu-745.0]
test_subnormal_expected_survival_rounding[cpu-746.0]
test_subnormal_expected_survival_rounding[cuda:0-706.0]
test_subnormal_expected_survival_rounding[cuda:0-708.0]
test_subnormal_expected_survival_rounding[cuda:0-744.0]
test_subnormal_expected_survival_rounding[cuda:0-745.0]
test_subnormal_expected_survival_rounding[cuda:0-746.0]
test_diluted_gas_keeps_subnormal_precision[cpu-744.0]
test_diluted_gas_keeps_subnormal_precision[cpu-745.0]
test_diluted_gas_keeps_subnormal_precision[cpu-746.0]
test_diluted_gas_keeps_subnormal_precision[cuda:0-744.0]
test_diluted_gas_keeps_subnormal_precision[cuda:0-745.0]
test_diluted_gas_keeps_subnormal_precision[cuda:0-746.0]
test_expected_dilution_overflow_depth_matches_reference[cpu]
test_expected_dilution_overflow_depth_matches_reference[cuda:0]
```

### `particula/gpu/tests/statistical_particles_resident_test.py`

Keep packed state round trips, role admission and prepared binding. Mixed occupancy exposes lost rows, aliasing and accidental conversion to resolved storage.

```text
test_resident_round_trip_empty_partial_and_full_buffer_bit_for_bit[cpu]
test_resident_round_trip_empty_partial_and_full_buffer_bit_for_bit[cuda:0]
test_activate_buffer_slot_enforces_buffer_role_capacity[cpu]
test_activate_buffer_slot_enforces_buffer_role_capacity[cuda:0]
test_preparation_context_binds_resident_statistical_particles_directly[cpu]
test_preparation_context_binds_resident_statistical_particles_directly[cuda:0]
```

Strengthen buffer activation and transport. Compare all boxes after activation and each exported parcel after both exchanges and regrouping. Literal weighted sums catch cross-parcel leakage even when global totals and pointers agree.

```text
test_resident_inventory_reduction_and_in_place_buffer_activation[cpu]
test_resident_inventory_reduction_and_in_place_buffer_activation[cuda:0]
test_transport_reuses_fixed_staging_buffers_without_reallocation[cpu]
test_transport_reuses_fixed_staging_buffers_without_reallocation[cuda:0]
```

### `particula/gpu/tests/statistical_size_first_test.py`

Strengthen size-first restart against native draws and distributions. Sum slots only for counts. Retain the box and species axes for mass, water and signed charge to expose cancellation.

```text
test_resident_size_first_common_tickets_and_restart[cpu]
test_resident_size_first_common_tickets_and_restart[cuda:0]
```

Keep event and proposal limits, scratch growth, zero work, rate scaling and empty boxes. Checkpoint comparisons and retained rate arrays expose partial updates and overwritten observations.

```text
test_refinement_crosses_exact_work_limit_and_rolls_back[cpu]
test_refinement_crosses_exact_work_limit_and_rolls_back[cuda:0]
test_rejected_size_candidates_exhaust_proposal_budget[cpu]
test_rejected_size_candidates_exhaust_proposal_budget[cuda:0]
test_device_slots_grow_across_individually_legal_steps[cpu]
test_device_slots_grow_across_individually_legal_steps[cuda:0]
test_zero_step_clears_events_only[cpu-full_pairs]
test_zero_step_clears_events_only[cpu-size_first]
test_zero_step_clears_events_only[cuda:0-full_pairs]
test_zero_step_clears_events_only[cuda:0-size_first]
test_large_count_and_volume_preserve_rate[cpu-1e+160]
test_large_count_and_volume_preserve_rate[cpu-1e+200]
test_large_count_and_volume_preserve_rate[cuda:0-1e+160]
test_large_count_and_volume_preserve_rate[cuda:0-1e+200]
test_rate_queries_do_not_alias_cached_buffer_and_empty_box_completes[cpu]
test_rate_queries_do_not_alias_cached_buffer_and_empty_box_completes[cuda:0]
```

### `particula/gpu/tests/statistical_source_test.py`

Keep source admission against CPU births, explicit emitted counts and saved state. Splitting, refilling, representability limits and capacity failure can independently change slot ownership or spend precursor.

```text
test_resident_fractional_birth_then_emission_and_restart[cpu-ActivationNucleationStrategy]
test_resident_fractional_birth_then_emission_and_restart[cpu-KineticNucleationStrategy]
test_resident_fractional_birth_then_emission_and_restart[cuda:0-ActivationNucleationStrategy]
test_resident_fractional_birth_then_emission_and_restart[cuda:0-KineticNucleationStrategy]
test_split_source_fills_matching_then_vacant_slots[cpu]
test_split_source_fills_matching_then_vacant_slots[cuda:0]
test_source_overflow_preserves_resident_state_and_gas[cpu]
test_source_overflow_preserves_resident_state_and_gas[cuda:0]
test_unrepresentable_point_never_commits[cpu]
test_unrepresentable_point_never_commits[cuda:0]
test_source_handoff_refills_only_slot[cpu-True]
test_source_handoff_refills_only_slot[cpu-False]
test_source_handoff_refills_only_slot[cuda:0-True]
test_source_handoff_refills_only_slot[cuda:0-False]
test_direct_statistical_source_rejects_custom_law_atomically[cpu]
test_direct_statistical_source_rejects_custom_law_atomically[cuda:0]
test_source_checkpoint_does_not_alias_live_or_restored_state[cpu]
test_source_checkpoint_does_not_alias_live_or_restored_state[cuda:0]
test_download_preserves_exact_refill_after_expected_dilution[cpu]
test_download_preserves_exact_refill_after_expected_dilution[cuda:0]
test_device_source_never_publishes_subnormal_slot[cpu]
test_device_source_never_publishes_subnormal_slot[cuda:0]
```

## Conversion

### `particula/gpu/tests/conversion_test.py`

Keep direct tagged uploads and mask migration against literal arrays. Fractional counts, free slots, rejected PDFs and shared versus box masks exercise different interpretations.

```text
test_p1_raw_particle_transfer_characterization[discrete-0.25-cpu]
test_p1_raw_particle_transfer_characterization[discrete-0.25-cuda]
test_p1_raw_particle_transfer_characterization[discrete-1.0-cpu]
test_p1_raw_particle_transfer_characterization[discrete-1.0-cuda]
test_p1_raw_particle_transfer_characterization[discrete-4.0-cpu]
test_p1_raw_particle_transfer_characterization[discrete-4.0-cuda]
test_p1_raw_particle_transfer_characterization[resolved-0.25-cpu]
test_p1_raw_particle_transfer_characterization[resolved-0.25-cuda]
test_p1_raw_particle_transfer_characterization[resolved-1.0-cpu]
test_p1_raw_particle_transfer_characterization[resolved-1.0-cuda]
test_p1_raw_particle_transfer_characterization[resolved-4.0-cpu]
test_p1_raw_particle_transfer_characterization[resolved-4.0-cuda]
test_p1_raw_particle_transfer_characterization[pdf_transfer_only-0.25-cpu]
test_p1_raw_particle_transfer_characterization[pdf_transfer_only-0.25-cuda]
test_p1_raw_particle_transfer_characterization[pdf_transfer_only-1.0-cpu]
test_p1_raw_particle_transfer_characterization[pdf_transfer_only-1.0-cuda]
test_p1_raw_particle_transfer_characterization[pdf_transfer_only-4.0-cpu]
test_p1_raw_particle_transfer_characterization[pdf_transfer_only-4.0-cuda]
test_to_per_box_partitioning_migrates_legacy_shared_mask
test_to_per_box_partitioning_preserves_current_per_box_mask
```

Strengthen copied uploads with raw values before restoration. Distinct air volumes expose swapped boxes. Reusing host arrays tests ownership, including the vapor pressure sidecar that is absent after restore.

```text
test_sparse_unequal_volumes_preserve_copied_slot_state[cpu]
test_sparse_unequal_volumes_preserve_copied_slot_state[cuda]
test_p1_full_gas_and_environment_transfer_characterization[mask0-0.25-cpu]
test_p1_full_gas_and_environment_transfer_characterization[mask0-0.25-cuda]
test_p1_full_gas_and_environment_transfer_characterization[mask0-1.0-cpu]
test_p1_full_gas_and_environment_transfer_characterization[mask0-1.0-cuda]
test_p1_full_gas_and_environment_transfer_characterization[mask0-4.0-cpu]
test_p1_full_gas_and_environment_transfer_characterization[mask0-4.0-cuda]
test_p1_full_gas_and_environment_transfer_characterization[mask1-0.25-cpu]
test_p1_full_gas_and_environment_transfer_characterization[mask1-0.25-cuda]
test_p1_full_gas_and_environment_transfer_characterization[mask1-1.0-cpu]
test_p1_full_gas_and_environment_transfer_characterization[mask1-1.0-cuda]
test_p1_full_gas_and_environment_transfer_characterization[mask1-4.0-cpu]
test_p1_full_gas_and_environment_transfer_characterization[mask1-4.0-cuda]
```

Keep the one- and multi-box shape, default, mask and vapor pressure checks. Verify independence separately from value equality.

```text
TestToWarpParticleData::test_to_warp_particle_data_default
TestToWarpParticleData::test_particle_data_shapes_preserved
TestToWarpParticleData::test_particle_data_copy_true_independence
TestToWarpGasData::test_to_warp_gas_data_default
TestToWarpGasData::test_to_warp_gas_data_preserves_shapes_and_dtypes
TestToWarpGasData::test_to_warp_gas_data_converts_partitioning_bool_to_int32
TestToWarpGasData::test_to_warp_gas_data_preserves_explicit_vapor_pressure_values
TestToWarpGasData::test_to_warp_gas_data_defaults_vapor_pressure_to_zeros
TestToWarpGasData::test_to_warp_gas_data_accepts_array_like_vapor_pressure
TestToWarpGasData::test_to_warp_gas_data_rejects_invalid_vapor_pressure_values[vapor_pressure0-finite values]
TestToWarpGasData::test_to_warp_gas_data_rejects_invalid_vapor_pressure_values[vapor_pressure1-finite values]
TestToWarpGasData::test_to_warp_gas_data_rejects_invalid_vapor_pressure_values[vapor_pressure2-nonnegative values]
TestMultiBoxScenarios::test_multi_box_particle_data
TestMultiBoxScenarios::test_multi_box_gas_data
TestMultiBoxScenarios::test_single_box_particle_data
TestMultiBoxScenarios::test_single_box_gas_data
```

Strengthen raw transfers with exact value comparisons across copy modes, slot counts and box layouts. Matching values with copy=False alone does not prove shared storage.

```text
TestToWarpParticleData::test_particle_data_values_preserved
TestToWarpParticleData::test_particle_data_copy_false_behavior
TestToWarpGasData::test_gas_data_copy_false_behavior
TestMultiBoxScenarios::test_multi_box_particle_data_round_trip
TestMultiBoxScenarios::test_multi_box_gas_data_round_trip
TestMultiBoxScenarios::test_single_box_round_trip
TestMultiBoxScenarios::test_single_particle_round_trip
```

Keep environment transfers and backend admission. Compare SI values and Warp dtypes, distinguish missing Warp from device lookup failure and restrict the compatibility retry to the unsupported copy keyword.

```text
TestToWarpEnvironmentData::test_package_exports_environment_helpers_when_warp_unavailable
TestToWarpEnvironmentData::test_environment_data_warp_unavailable_error
TestToWarpEnvironmentData::test_to_warp_environment_data_default
TestToWarpEnvironmentData::test_environment_data_single_box_shapes_and_values
TestToWarpEnvironmentData::test_environment_data_multi_box_shapes_and_values
TestToWarpEnvironmentData::test_environment_data_invalid_device_error
TestToWarpEnvironmentData::test_environment_data_copy_true_independence
TestToWarpEnvironmentData::test_environment_data_copy_false_cpu_behavior
TestToWarpEnvironmentData::test_environment_data_copy_false_uses_wp_from_numpy_copy_false
TestDeviceSelection::test_device_cpu_particle_data
TestDeviceSelection::test_device_cpu_gas_data
TestDeviceSelection::test_invalid_device_error
TestErrorHandling::test_warp_unavailable_error
TestErrorHandling::test_to_warp_gas_data_raises_value_error_for_invalid_vapor_pressure_shapes[wrong_shape_vp0-(3,)]
TestErrorHandling::test_to_warp_gas_data_raises_value_error_for_invalid_vapor_pressure_shapes[wrong_shape_vp1-(3, 2)]
TestErrorHandling::test_to_warp_gas_data_raises_value_error_for_invalid_vapor_pressure_shapes[wrong_shape_vp2-(2, 4)]
TestErrorHandling::test_to_warp_gas_data_array_like_invalid_shape_raises_value_error
TestValidateDevice::test_validate_device_returns_lookup_result
TestValidateDevice::test_validate_device_ignores_warp_pack_warning[APICLaunchParamRecord]
TestValidateDevice::test_validate_device_ignores_warp_pack_warning[APICLaunchPtrLocation]
TestValidateDevice::test_validate_device_preserves_unrelated_deprecations
TestValidateDevice::test_validate_device_wraps_lookup_errors[RuntimeError]
TestValidateDevice::test_validate_device_wraps_lookup_errors[ValueError]
TestFromNumpyZeroCopy::test_from_numpy_zero_copy_prefers_explicit_copy_false
TestFromNumpyZeroCopy::test_from_numpy_zero_copy_falls_back_when_copy_keyword_unsupported
TestFromNumpyZeroCopy::test_from_numpy_zero_copy_reraises_unrelated_type_errors
```

Keep type, rank, automatic synchronization and context entry checks. A correctly shaped array alone does not establish a correct transfer.

```text
TestFromWarpParticleData::test_from_warp_particle_data_basic
TestFromWarpParticleData::test_particle_data_shapes_preserved_roundtrip
TestFromWarpParticleData::test_sync_true_default
TestGpuContext::test_gpu_context_basic
TestGpuContext::test_gpu_context_yields_warp_data
TestGpuContext::test_gpu_context_default_device
```

Strengthen direct and context-managed restores with exact masses and manual gas readback with exact molar masses. Decimal rounding can accept zero for a nonzero particle.

```text
TestFromWarpParticleData::test_particle_data_round_trip
TestFromWarpParticleData::test_sync_false_manual
TestGpuContext::test_gpu_context_transfer_inside
TestGpuContext::test_gpu_context_transfer_after
TestGpuContext::test_gpu_context_simulation_loop
TestFromWarpGasData::test_gas_data_sync_false
```

Keep gas restore against explicit names, placeholder order and a shared binary mask. Reject malformed metadata before constructing state and preserve the option to retry without the device-only field.

```text
TestRestorePartitioningBool::test_restore_partitioning_bool_accepts_binary_values
TestRestorePartitioningBool::test_restore_partitioning_bool_rejects_non_binary_values
TestFromWarpGasData::test_from_warp_gas_data_basic
TestFromWarpGasData::test_from_warp_gas_data_restores_supplied_names
TestFromWarpGasData::test_from_warp_gas_data_generates_placeholder_names_when_name_missing
TestFromWarpGasData::test_from_warp_gas_data_treats_name_none_as_placeholder_path
TestFromWarpGasData::test_from_warp_gas_data_rejects_invalid_name_types_before_sync[Water-list of strings or None]
TestFromWarpGasData::test_from_warp_gas_data_rejects_invalid_name_types_before_sync[name1-list of strings or None]
TestFromWarpGasData::test_from_warp_gas_data_rejects_invalid_name_types_before_sync[name2-only string entries]
TestFromWarpGasData::test_from_warp_gas_data_converts_partitioning_int32_to_bool
TestFromWarpGasData::test_from_warp_gas_data_rejects_partitioning_shape_mismatch[partitioning0]
TestFromWarpGasData::test_from_warp_gas_data_rejects_partitioning_shape_mismatch[partitioning1]
TestFromWarpGasData::test_from_warp_gas_data_rejects_partitioning_shape_mismatch[partitioning2]
TestFromWarpGasData::test_from_warp_gas_data_rejects_partitioning_shape_mismatch[partitioning3]
TestFromWarpGasData::test_from_warp_gas_data_rejects_partitioning_shape_mismatch[partitioning4]
TestFromWarpGasData::test_from_warp_gas_data_restores_valid_multi_box_enabled_mask
TestFromWarpGasData::test_from_warp_gas_data_partitioning_failure_is_atomic
TestFromWarpGasData::test_from_warp_gas_data_allows_retry_after_partitioning_failure
TestFromWarpGasData::test_from_warp_gas_data_drops_gpu_only_vapor_pressure
TestFromWarpGasData::test_from_warp_gas_data_preserves_multi_box_round_trip
TestFromWarpGasData::test_from_warp_gas_data_raises_value_error_for_name_length_mismatch
TestFromWarpGasData::test_from_warp_gas_data_rejects_name_length_mismatch_before_sync
TestFromWarpGasData::test_from_warp_gas_data_allows_retry_after_name_length_failure
TestFromWarpGasData::test_from_warp_gas_data_raises_value_error_for_empty_name_list
```

Keep ordinary rejection of nonbinary mask values before conversion to booleans.

```text
TestFromWarpGasData::test_from_warp_gas_data_rejects_non_binary_partitioning_values
```

Strengthen mask rejection with the checkpoint-only inspection exception. Require box zero for the lossy shared view, preserve both device rows and reject a corrupt second row even when inspection is enabled.

```text
TestFromWarpGasData::test_from_warp_gas_data_rejects_partitioning_that_differs_by_box
```

Keep temperature, pressure and saturation restoration on single and multiple boxes. Explicit shape errors and manual synchronization protect the leading axis and readback boundary.

```text
TestFromWarpEnvironmentData::test_from_warp_environment_data_basic_single_box
TestFromWarpEnvironmentData::test_environment_data_round_trip_single_box
TestFromWarpEnvironmentData::test_environment_data_round_trip_multi_box
TestFromWarpEnvironmentData::test_environment_data_round_trip_available_warp_devices[cpu]
TestFromWarpEnvironmentData::test_environment_data_round_trip_available_warp_devices[cuda]
TestFromWarpEnvironmentData::test_from_warp_environment_data_sync_true
TestFromWarpEnvironmentData::test_from_warp_environment_data_sync_false_manual
TestFromWarpEnvironmentData::test_from_warp_environment_data_invalid_saturation_ratio_shape_raises_value_error
```

### `particula/gpu/tests/population_metadata_test.py`

Keep population codes and restoration against hand-summed species inventories and pre-probe sentinels. PMF, resolved counts, default tags and unsupported representations must remain distinguishable.

```text
test_resolved_raw_round_trip_and_independent_inventory[cpu-True-0.25]
test_resolved_raw_round_trip_and_independent_inventory[cpu-True-1.0]
test_resolved_raw_round_trip_and_independent_inventory[cpu-True-4.0]
test_resolved_raw_round_trip_and_independent_inventory[cpu-False-0.25]
test_resolved_raw_round_trip_and_independent_inventory[cpu-False-1.0]
test_resolved_raw_round_trip_and_independent_inventory[cpu-False-4.0]
test_resolved_raw_round_trip_and_independent_inventory[cuda-True-0.25]
test_resolved_raw_round_trip_and_independent_inventory[cuda-True-1.0]
test_resolved_raw_round_trip_and_independent_inventory[cuda-True-4.0]
test_resolved_raw_round_trip_and_independent_inventory[cuda-False-0.25]
test_resolved_raw_round_trip_and_independent_inventory[cuda-False-1.0]
test_resolved_raw_round_trip_and_independent_inventory[cuda-False-4.0]
test_pmf_round_trip_preserves_meaning[cpu-discrete-1]
test_pmf_round_trip_preserves_meaning[cuda-discrete-1]
test_restore_rejects_bad_or_unsupported_tag_before_probe[-1]
test_restore_rejects_bad_or_unsupported_tag_before_probe[0]
test_restore_rejects_bad_or_unsupported_tag_before_probe[2]
test_restore_rejects_bad_or_unsupported_tag_before_probe[4]
test_restore_rejects_bad_or_unsupported_tag_before_probe[3.5]
test_restore_rejects_bad_or_unsupported_tag_before_probe[True]
test_restore_rejects_bad_or_unsupported_tag_before_probe[None]
test_restore_rejects_bad_or_unsupported_tag_before_probe[3]
test_default_warp_tag_cannot_be_interpreted[cpu]
test_default_warp_tag_cannot_be_interpreted[cuda]
test_untagged_upload_rejects_before_backend_probe[True]
test_untagged_upload_rejects_before_backend_probe[False]
test_missing_restore_tag_rejects_before_backend_probe
```

Keep prepare_condensation_species_map against explicit inverse indices, forbidden uploads and stale identities. Nonidentity gas order and skipped lanes expose silent compaction.

```text
test_explicit_binding_preserves_full_orders[cpu-skip0-forward0-reverse0]
test_explicit_binding_preserves_full_orders[cpu-skip1-forward1-reverse1]
test_explicit_binding_preserves_full_orders[cpu-skip2-forward2-reverse2]
test_explicit_binding_preserves_full_orders[cuda-skip0-forward0-reverse0]
test_explicit_binding_preserves_full_orders[cuda-skip1-forward1-reverse1]
test_explicit_binding_preserves_full_orders[cuda-skip2-forward2-reverse2]
test_binding_rejects_before_configuration_upload[cpu-names]
test_binding_rejects_before_configuration_upload[cpu-short_names]
test_binding_rejects_before_configuration_upload[cpu-target]
test_binding_rejects_before_configuration_upload[cpu-bool_skip]
test_binding_rejects_before_configuration_upload[cpu-outside_skip]
test_binding_rejects_before_configuration_upload[cpu-untagged]
test_binding_rejects_before_configuration_upload[cpu-pdf]
test_binding_rejects_before_configuration_upload[cpu-unknown]
test_binding_rejects_before_configuration_upload[cpu-dtype]
test_binding_rejects_before_configuration_upload[cpu-shape]
test_binding_rejects_before_configuration_upload[cuda-names]
test_binding_rejects_before_configuration_upload[cuda-short_names]
test_binding_rejects_before_configuration_upload[cuda-target]
test_binding_rejects_before_configuration_upload[cuda-bool_skip]
test_binding_rejects_before_configuration_upload[cuda-outside_skip]
test_binding_rejects_before_configuration_upload[cuda-untagged]
test_binding_rejects_before_configuration_upload[cuda-pdf]
test_binding_rejects_before_configuration_upload[cuda-unknown]
test_binding_rejects_before_configuration_upload[cuda-dtype]
test_binding_rejects_before_configuration_upload[cuda-shape]
test_binding_rejects_stale_reuse[cpu-carrier]
test_binding_rejects_stale_reuse[cpu-storage]
test_binding_rejects_stale_reuse[cpu-metadata]
test_binding_rejects_stale_reuse[cuda-carrier]
test_binding_rejects_stale_reuse[cuda-storage]
test_binding_rejects_stale_reuse[cuda-metadata]
test_binding_validation_has_no_device_work[cpu]
test_binding_validation_has_no_device_work[cuda]
```

### `particula/gpu/tests/warp_types_test.py`

Keep Warp struct construction and field access against declared shapes, values and dtypes. Particle, gas and environment ranks differ. Python attribute checks alone cannot establish kernel ABI compatibility.

```text
TestWarpParticleDataCreation::test_warp_particle_data_creation
TestWarpParticleDataCreation::test_warp_particle_data_field_shapes
TestWarpParticleDataCreation::test_single_box_particle_data
TestWarpParticleDataCreation::test_multi_box_particle_data
TestWarpParticleDataCreation::test_particle_data_field_dtypes
TestWarpParticleDataCreation::test_particle_data_with_numpy_values
TestWarpGasDataCreation::test_warp_gas_data_creation
TestWarpGasDataCreation::test_warp_gas_data_field_shapes
TestWarpGasDataCreation::test_single_box_gas_data
TestWarpGasDataCreation::test_multi_box_gas_data
TestWarpGasDataCreation::test_gas_data_field_dtypes
TestWarpGasDataCreation::test_gas_data_with_numpy_values
TestWarpEnvironmentDataCreation::test_warp_environment_data_creation
TestWarpEnvironmentDataCreation::test_warp_environment_data_field_shapes
TestWarpEnvironmentDataCreation::test_single_box_environment_data
TestWarpEnvironmentDataCreation::test_multi_box_environment_data
TestWarpEnvironmentDataCreation::test_environment_data_field_dtypes
TestWarpEnvironmentDataCreation::test_environment_data_with_numpy_values_round_trip
TestWarpDataFieldAccess::test_particle_data_3d_array_access
TestWarpDataFieldAccess::test_particle_data_2d_array_access
TestWarpDataFieldAccess::test_particle_data_1d_array_access
TestWarpDataFieldAccess::test_gas_data_partitioning_int32
```

Keep optional import behavior and exports against mocked import failures. A missing package and a broken installed module require distinguishable diagnostics.

```text
TestWarpAvailability::test_check_warp_available_returns_true_when_warp_imports
TestWarpAvailability::test_check_warp_available_returns_false_on_import_error
TestWarpAvailability::test_check_warp_available_returns_false_on_non_import_exception
TestWarpAvailability::test_import_particula_gpu_degrades_gracefully_on_non_import_error
TestWarpAvailability::test_deferred_warp_type_access_reports_original_import_failure
TestWarpAvailability::test_warp_available_sentinel
TestWarpAvailability::test_module_exports
```

## Profiles

### `particula/gpu/tests/benchmark_helpers_test.py`

Keep isolated benchmark loading, CUDA admission and hook selection against injected backends. Import order and missing or failing probes can silently enable work. Mock hooks do not qualify graph capture.

```text
test_benchmark_module_requires_explicit_opt_in
test_benchmark_module_skips_before_warp_import_without_opt_in
test_benchmark_enabled_detects_opt_in_flag
test_benchmark_enabled_reads_shared_resolved_option_state
test_benchmark_loader_preserves_canonical_module_entry
test_skip_if_no_cuda_skips_when_cuda_unavailable
test_skip_if_no_cuda_skips_when_warp_is_missing
test_skip_if_no_cuda_returns_when_cuda_is_available
test_skip_if_no_cuda_surfaces_unexpected_probe_errors
test_skip_if_no_cuda_uses_shared_reason_when_warp_is_missing
test_skip_if_no_cuda_uses_shared_reason_when_cuda_is_unavailable
test_warp_profiled_without_profile_env_is_passthrough
test_warp_profiled_uses_capture_hooks_when_available
test_warp_profiled_falls_back_to_profiler_object
test_benchmark_module_imports_without_warp_when_opted_in
test_warp_profiled_yields_when_no_capture_or_profiler_available
```

Keep bounded filenames, metadata, allocation guards and seed setup against explicit sizes and call records. Test each large buffer and both successful and failed writes.

```text
test_parse_positive_int_env_uses_default_without_override
test_parse_positive_int_env_rejects_invalid_overrides[0]
test_parse_positive_int_env_rejects_invalid_overrides[-1]
test_parse_positive_int_env_rejects_invalid_overrides[not-an-int]
test_sanitize_benchmark_output_name_keeps_filename_only
test_sanitize_benchmark_output_name_rejects_empty_candidates[]
test_sanitize_benchmark_output_name_rejects_empty_candidates[   ]
test_sanitize_benchmark_output_name_rejects_empty_candidates[.]
test_sanitize_benchmark_output_name_rejects_empty_candidates[..]
test_get_benchmark_output_path_stays_within_artifact_directory
test_summarize_warp_device_keeps_bounded_json_safe_fields
test_build_benchmark_metadata_records_command_and_device_context
test_build_benchmark_metadata_reports_warp_unavailable
test_build_benchmark_metadata_records_cuda_probe_error
test_save_results_writes_json_snapshot
test_save_results_creates_parent_directories
test_save_results_surfaces_write_failures
test_benchmark_budget_helpers_estimate_and_gate_large_cases
test_preflight_condensation_case_allocations_checks_largest_buffers
test_preflight_coagulation_case_allocations_checks_largest_buffers
test_wp_func_benchmark_input_builder_returns_expected_shapes
test_preflight_large_allocation_skips_when_limit_is_exceeded
test_wp_zeros_with_guard_skips_allocation_failures
test_seed_coagulation_rng_states_once_launches_and_synchronizes
test_allocation_helpers_compute_sizes_and_delegate_preflight
test_byte_sizing_helpers_cover_numpy_and_warp_paths
test_warp_dtype_nbytes_rejects_unsupported_dtype
```

Strengthen loop timing, mass projections and resident sampling. Scripted clocks distinguish fixture setup, warmup and completion. Count all real projections and every requested enqueue or replay, including synchronization placement. For each GPU function, require its own kernel and barrier between clock reads. Distinct intervals expose swapped duration labels.

```text
test_timing_helpers_run_expected_iterations
test_benchmark_gpu_wp_funcs_uses_fake_warp_backend
test_mass_precision_projection_benchmark_records_bounded_result
test_profile_row_keeps_host_launch_synchronization_outside_clocks
test_profile_row_synchronizes_once_inside_elapsed_interval
```

Keep speedup, deterministic fixture data, projection shapes and CPU reference steps. Zero inputs, repeated buffers, empty pairs and unsupported candidates exercise different numerical and reporting paths.

```text
test_compute_speedup_returns_ratio_and_skips_invalid_data
test_benchmark_data_builders_return_expected_shapes
test_cpu_mass_transfer_handles_zero_concentration_and_zero_volume
test_cpu_condensation_step_clamps_negative_updated_mass
test_build_kernel_radius_handles_empty_and_nonempty_inputs
test_cpu_coagulation_step_updates_colliding_particles
test_print_timing_emits_speedup_summary
test_project_mass_precision_candidate_reconstructs_expected_shapes
test_project_mass_precision_candidate_handles_zero_total_mass
test_project_mass_precision_candidate_rejects_unsupported_candidate
test_cpu_mass_transfer_reuses_output_buffer_for_active_particles
test_cpu_coagulation_step_handles_empty_collision_pairs
test_benchmark_cpu_wp_funcs_returns_timing_keys
```

Keep replay-major normalization and artifact publication against raw samples, generation files and injected failures. Reject bad clocks and preserve provenance when a tool or revision is unavailable.

```text
test_profile_row_retains_replay_major_order_and_normalized_durations
test_profile_row_rejects_nonincreasing_clock_without_samples[ticks0]
test_profile_row_rejects_nonincreasing_clock_without_samples[ticks1]
test_profile_artifact_publication_restores_complete_previous_set
test_profile_artifact_publication_points_to_one_complete_generation
test_source_revision_records_git_revision_and_dirty_state[abc123\n--git:abc123-dirty-false]
test_source_revision_records_git_revision_and_dirty_state[abc123\n- M file.py\n-git:abc123-dirty-true]
test_source_revision_uses_labeled_fallback_when_git_is_unavailable
test_source_revision_uses_fallback_when_git_command_fails[os-0]
test_source_revision_uses_fallback_when_git_command_fails[os-1]
test_source_revision_uses_fallback_when_git_command_fails[exit-0]
test_source_revision_uses_fallback_when_git_command_fails[exit-1]
test_source_revision_uses_fallback_when_git_command_fails[timeout-0]
test_source_revision_uses_fallback_when_git_command_fails[timeout-1]
test_source_revision_uses_fallback_for_empty_revision
test_profiling_method_sanitizes_command_provenance[host_launch]
test_profiling_method_sanitizes_command_provenance[synchronized_elapsed]
test_unavailable_profile_collection_never_invokes_fixture_or_clock
test_profile_collector_publishes_complete_fake_cuda_generation
```

Keep scaling and function routing against recorded calls and summary keys. CPU comparisons, GPU-only paths and persistent RNG initialization differ. Mock timing results do not establish speed.

```text
test_condensation_scaling_records_cpu_and_gpu_paths
test_coagulation_scaling_records_cpu_and_gpu_paths
test_make_coagulation_particle_data_builds_deterministic_mixed_scale_fixture[1-4-1]
test_make_coagulation_particle_data_builds_deterministic_mixed_scale_fixture[10-500-2]
test_coagulation_scaling_uses_coagulation_only_helper
test_coagulation_scaling_reuses_persistent_rng_states_without_seed_drift
test_wp_func_benchmarks_records_summary_without_cuda
```

Keep actual Warp CPU workloads, four-step NumPy condensation and forced collision pairs. Per-material accounting and rejected unequal counts catch invalid fixtures even if the timing path returns a number.

```text
test_native_coagulation_benchmark_workload_executes_on_warp_cpu
test_native_condensation_benchmark_matches_numpy_and_conserves[1e-06-1e-08]
test_native_condensation_benchmark_matches_numpy_and_conserves[1e-06-800.0]
test_native_condensation_benchmark_matches_numpy_and_conserves[0.5-1e-08]
test_native_condensation_benchmark_matches_numpy_and_conserves[0.5-800.0]
test_native_cpu_benchmark_coagulation_preserves_each_material[pairs0]
test_native_cpu_benchmark_coagulation_preserves_each_material[pairs1]
test_native_cpu_benchmark_coagulation_preserves_each_material[pairs2]
```

### `particula/gpu/tests/benchmark_safety_test.py`

Keep path, byte and allocation limits on the canonical opt-in import. These overlap isolated helper checks but exercise process-level option resolution and real dtype sizes.

```text
test_sanitize_benchmark_output_name_keeps_filename_only
test_sanitize_benchmark_output_name_rejects_empty_filename
test_get_benchmark_output_path_stays_under_artifact_root
test_parse_positive_int_env_rejects_invalid_values
test_warp_nbytes_uses_warp_dtype_sizes
test_condensation_budget_grows_with_cpu_copy_buffers
test_validate_benchmark_budget_skips_oversized_case
```

Keep resident matrix admission and failure handling against injected availability, signature and close counts. A skipped case, budget refusal and a failed measurement must not publish the same result.

```text
test_resident_provenance_uses_fixture_signature_and_device
test_resident_matrix_records_unavailability_with_one_probe
test_resident_matrix_records_fixture_skip_as_unavailable
test_resident_matrix_forwards_exact_dimensions_and_reuses_bindings
test_resident_matrix_uses_configured_estimate_for_each_exact_shape
test_resident_matrix_retains_provenance_for_each_executed_case
test_resident_matrix_failure_closes_once_without_an_artifact[validation]
test_resident_matrix_failure_closes_once_without_an_artifact[timing]
test_resident_comparison_does_not_write_after_matrix_failure
```

### `particula/gpu/tests/benchmark_test.py`

Keep opt-in condensation, coagulation and function timings for different problem sizes and CPU costs. Treat these as execution and reporting probes. Use the separate workload controls for numerical results.

```text
test_condensation_scaling[1x1k]
test_condensation_scaling[1x10k]
test_condensation_scaling[10x1k]
test_condensation_scaling[100x1k]
test_condensation_scaling[1x100k]
test_condensation_scaling[1x500k]
test_condensation_scaling[1x1M]
test_condensation_scaling[1x2M]
test_condensation_scaling[10x10k]
test_condensation_scaling[10x100k]
test_condensation_scaling[100x10k]
test_condensation_scaling[100x100k]
test_coagulation_scaling[1x500]
test_coagulation_scaling[1x2k]
test_coagulation_scaling[1x5k]
test_coagulation_scaling[10x500]
test_coagulation_scaling[10x1k]
test_coagulation_scaling[1x10k]
test_coagulation_scaling[1x20k]
test_coagulation_scaling[1x50k]
test_coagulation_scaling[10x5k]
test_coagulation_scaling[10x10k]
test_coagulation_scaling[50x1k]
test_coagulation_scaling[50x5k]
test_coagulation_scaling[100x1k]
test_wp_func_benchmarks
```

Keep projection timing, launch samples and paired resident comparisons distinct. Check outputs against their own reporting contracts. A Python projection interval cannot validate device precision or captured replay.

```text
test_mass_precision_projection_benchmark[npf_cluster-0-fp32_absolute_mass]
test_mass_precision_projection_benchmark[accumulation_mode-2-fp32_total_mass_fp32_mass_fraction]
test_mass_precision_projection_benchmark[cloud_droplet-3-mixed_precision_mass_plus_density]
test_resident_launch_profile_evidence
test_resident_scaling_memory_captured_replay_comparison
```

### `particula/gpu/tests/mass_precision_cases_test.py`

Keep study case construction and fp64 defaults against specified radius bands, shapes and raw round trips. Small clusters and droplets exercise different scales. Local validator checks cover fixture preparation only.

```text
test_mass_precision_cases_cover_expected_study_bands
test_mass_precision_case_builders_are_deterministic
test_mass_precision_case_shapes_and_values[npf_cluster]
test_mass_precision_case_shapes_and_values[five_to_ten_nm]
test_mass_precision_case_shapes_and_values[accumulation_mode]
test_mass_precision_case_shapes_and_values[cloud_droplet]
test_mass_precision_cases_construct_particle_data[npf_cluster]
test_mass_precision_cases_construct_particle_data[five_to_ten_nm]
test_mass_precision_cases_construct_particle_data[accumulation_mode]
test_mass_precision_cases_construct_particle_data[cloud_droplet]
test_mass_precision_case_radii_match_expected_scale_order
test_mass_precision_case_rejects_malformed_particle_data_shape
test_mass_precision_case_validator_rejects_invalid_masses[<lambda>-baseline masses must be nonnegative]
test_mass_precision_case_validator_rejects_invalid_masses[<lambda>-baseline masses must be finite]
test_mass_precision_baseline_policy_preserves_fp64_on_cpu_and_warp[npf_cluster]
test_mass_precision_baseline_policy_preserves_fp64_on_cpu_and_warp[accumulation_mode]
test_mass_precision_baseline_policy_preserves_fp64_on_cpu_and_warp[cloud_droplet]
test_mass_precision_case_warp_round_trip_preserves_values_exactly[npf_cluster]
test_mass_precision_case_warp_round_trip_preserves_values_exactly[accumulation_mode]
test_mass_precision_case_warp_round_trip_preserves_values_exactly[cloud_droplet]
```

### `particula/gpu/tests/mass_precision_metrics_test.py`

Strengthen candidate precision across every size and encoding. Decode actual projected values and require nonzero rounding before comparing radii and mass transfer. Returning the original fp64 values would satisfy error ceilings alone.

```text
test_candidate_precision[npf_cluster-fp32_absolute_mass]
test_candidate_precision[npf_cluster-mixed_precision_mass_plus_density]
test_candidate_precision[npf_cluster-fp32_total_mass_fp32_mass_fraction]
test_candidate_precision[five_to_ten_nm-fp32_absolute_mass]
test_candidate_precision[five_to_ten_nm-mixed_precision_mass_plus_density]
test_candidate_precision[five_to_ten_nm-fp32_total_mass_fp32_mass_fraction]
test_candidate_precision[accumulation_mode-fp32_absolute_mass]
test_candidate_precision[accumulation_mode-mixed_precision_mass_plus_density]
test_candidate_precision[accumulation_mode-fp32_total_mass_fp32_mass_fraction]
test_candidate_precision[cloud_droplet-fp32_absolute_mass]
test_candidate_precision[cloud_droplet-mixed_precision_mass_plus_density]
test_candidate_precision[cloud_droplet-fp32_total_mass_fp32_mass_fraction]
```

Keep separate particle and aggregate error limits, zero denominators, clamp bookkeeping, unsupported IDs and dtype defaults. Aggregate mass can hide the smallest particle. Study bookkeeping alone cannot establish production precision.

```text
test_mixed_scale_smallest_particle_mass_error_is_bounded[fp32_absolute_mass]
test_mixed_scale_smallest_particle_mass_error_is_bounded[mixed_precision_mass_plus_density]
test_mixed_scale_smallest_particle_mass_error_is_bounded[fp32_total_mass_fp32_mass_fraction]
test_mixed_scale_aggregate_mass_error_is_bounded_separately[fp32_absolute_mass]
test_mixed_scale_aggregate_mass_error_is_bounded_separately[mixed_precision_mass_plus_density]
test_mixed_scale_aggregate_mass_error_is_bounded_separately[fp32_total_mass_fp32_mass_fraction]
test_mixed_scale_smallest_particle_radius_error_is_bounded[fp32_absolute_mass]
test_mixed_scale_smallest_particle_radius_error_is_bounded[mixed_precision_mass_plus_density]
test_mixed_scale_smallest_particle_radius_error_is_bounded[fp32_total_mass_fp32_mass_fraction]
test_projection_helper_invalid_candidate_raises_value_error
test_candidate_ids_return_supported_executable_candidates
test_total_mass_fraction_candidate_handles_zero_total_mass_without_warnings
test_zero_volume_and_zero_effective_radius_reference_paths_are_warning_clean
test_mixed_precision_candidate_reference_uses_candidate_concentration
test_clamp_accounting_distinguishes_raw_transfer_from_clamp_delta[fp32_absolute_mass]
test_clamp_accounting_distinguishes_raw_transfer_from_clamp_delta[mixed_precision_mass_plus_density]
test_clamp_accounting_distinguishes_raw_transfer_from_clamp_delta[fp32_total_mass_fp32_mass_fraction]
test_unsupported_candidates_remain_doc_only
test_study_helpers_leave_cpu_defaults_at_float64
test_study_helpers_leave_warp_defaults_at_float64
test_safe_relative_error_keeps_zero_baseline_deviations_visible
test_mass_transfer_reference_zero_concentration_is_warning_clean
```

### `particula/gpu/tests/profiling_smoke_test.py`

Keep both native profiler smoke selectors. Systems traces and Compute metrics have distinct tools and report formats. A skip supplies no kernel evidence.

```text
test_native_cuda_nsight_small_worker_smoke[nsys-systems.csv]
test_native_cuda_nsight_small_worker_smoke[ncu-compute.csv]
```

### `particula/gpu/tests/profiling_support_test.py`

Keep profiling_support schema and canonical serialization against literal workloads and malformed records. Duplicates, altered modes and missing measurements can otherwise look like valid comparable evidence.

```text
test_default_matrix_preserves_frozen_e8_f6_settings
test_host_only_import_does_not_load_warp
test_analysis_records_reject_mutable_provenance_and_portable_proposals
test_analysis_records_reject_wrong_type_modes
test_analysis_rejects_duplicate_nsight_row_identity
test_proposal_textual_numerical_tolerance_requires_correctness_plan
test_analysis_unavailable_returns_no_fabricated_measurements
test_artifact_round_trips_to_byte_identical_canonical_json
test_deserialization_rejects_invalid_envelopes[{]
test_deserialization_rejects_invalid_envelopes[{"schema_version":2,"artifact":{"evidence":[]}}]
test_deserialization_rejects_invalid_envelopes[{"schema_version":1,"artifact":{"rows":[]}}]
test_deserialization_rejects_invalid_envelopes[[[[[[[[[[[[[[[[[[]
test_records_reject_invalid_scalar_and_closed_vocabularies[<lambda>0]
test_records_reject_invalid_scalar_and_closed_vocabularies[<lambda>1]
test_records_reject_invalid_scalar_and_closed_vocabularies[<lambda>2]
test_records_reject_invalid_scalar_and_closed_vocabularies[<lambda>3]
test_records_reject_invalid_scalar_and_closed_vocabularies[<lambda>4]
test_records_reject_invalid_scalar_and_closed_vocabularies[<lambda>5]
test_records_reject_invalid_scalar_and_closed_vocabularies[<lambda>6]
test_machine_provenance_rejects_path_like_metadata
test_workloads_and_executed_rows_fail_closed
test_fixed_rows_reject_altered_workloads_and_incomplete_evidence
test_deserialization_rejects_duplicate_json_keys[{"schema_version":1,"schema_version":1,"artifact":{"evidence":[]}}]
test_deserialization_rejects_duplicate_json_keys[{"schema_version":1,"artifact":{"evidence":[],"evidence":[]}}]
test_unavailable_evidence_retains_requested_workload_only
```

Keep report containment and reread checks against changed bytes, size limits and links. A stored filename or digest alone does not prove which report was parsed.

```text
test_raw_provenance_is_contained_streamed_and_reverified
test_raw_provenance_rejects_same_size_rewrite_during_hash
test_raw_provenance_rejects_unsafe_names[]
test_raw_provenance_rejects_unsafe_names[.]
test_raw_provenance_rejects_unsafe_names[..]
test_raw_provenance_rejects_unsafe_names[../trace]
test_raw_provenance_rejects_unsafe_names[/report]
test_raw_provenance_rejects_unsafe_names[a/b]
test_raw_provenance_rejects_oversized_and_external_symlink
test_raw_root_rejects_symlinked_parent
```

Keep tool qualification and bounded command outcomes against exact banners, injected launches and CSV records. Distinguish unavailable workers, parser failures and unsafe destinations.

```text
test_nsight_qualification_requires_exact_literal_banner
test_nsight_qualification_normalizes_launch_os_errors[error0]
test_nsight_qualification_normalizes_launch_os_errors[error1]
test_command_outcome_normalizes_launch_os_errors[error0]
test_command_outcome_normalizes_launch_os_errors[error1]
test_collect_nsight_evidence_uses_closed_commands_and_parser
test_collect_ncu_evidence_uses_closed_metrics_and_parser
test_collect_nsight_normalizes_documented_worker_unavailable
test_collect_nsight_rejects_unsafe_report_before_worker
```

Strengthen run_profile_command with a real child and bounded in-memory streams. Both readers must close on normal output and overflow. The parent must wait for the process. Holding references exposes leaks before garbage collection.

```text
test_profile_runner_closes_completed_pipes
test_profile_runner_terminates_when_one_stream_exceeds_cap
```

Keep recommendation gates against identity, attribution and correctness plans. Reject evidence mixed across generations even when individual samples look valid.

```text
test_analysis_reconciles_explicit_evidence_and_ranks_recommendation
test_reconciled_decision_rejects_forged_provenance[<lambda>0]
test_reconciled_decision_rejects_forged_provenance[<lambda>1]
test_reconciled_decision_rejects_forged_provenance[<lambda>2]
test_analysis_rejects_cross_generation_evidence
test_protected_proposals_require_nonempty_correctness_plan[None-numerical-change this machine workload implementation]
test_protected_proposals_require_nonempty_correctness_plan[None-kernel-adjust solver tolerance for this machine workload]
test_protected_proposals_require_nonempty_correctness_plan[None-kernel-change process-order for this machine workload]
test_protected_proposals_require_nonempty_correctness_plan[-numerical-change this machine workload implementation]
test_protected_proposals_require_nonempty_correctness_plan[-kernel-adjust solver tolerance for this machine workload]
test_protected_proposals_require_nonempty_correctness_plan[-kernel-change process-order for this machine workload]
test_protected_proposals_require_nonempty_correctness_plan[   -numerical-change this machine workload implementation]
test_protected_proposals_require_nonempty_correctness_plan[   -kernel-adjust solver tolerance for this machine workload]
test_protected_proposals_require_nonempty_correctness_plan[   -kernel-change process-order for this machine workload]
test_analysis_rejects_unattributed_kernel_evidence
```

### `particula/gpu/tests/profiling_workload_runner_test.py`

Keep the worker argument, unavailable and replay sequences against a recorded binding lifecycle. Wrong dimensions or warmup order could profile a different workload. No CUDA measurement comes from this fake.

```text
test_invalid_arguments_reject_before_cuda_import
test_worker_argument_shape_is_closed
test_unavailable_cuda_capture_returns_bounded_status
test_available_worker_executes_closed_reset_warmup_and_sample
```

## Optics

### `particula/optics/tests/angular_test.py`

Keep complex amplitudes, quadrature, Jones fields and rejection paths. A reference table catches phase errors, the angular integral tests energy, and invalid angles or missing multipoles must fail before recurrence.

```text
test_raw_angular_reference[case0]
test_raw_angular_reference[case1]
test_raw_angular_reference[case2]
test_raw_angular_reference[case3]
test_raw_angular_reference[case4]
test_raw_angular_reference[case5]
test_raw_angular_reference[case6]
test_raw_angular_reference[case7]
test_raw_angular_reference[case8]
test_raw_angular_reference[case9]
test_raw_angular_reference[case10]
test_raw_angular_reference[case11]
test_raw_angular_reference[case12]
test_raw_angular_reference[case13]
test_raw_angular_reference[case14]
test_raw_angular_reference[case15]
test_raw_angular_reference[case16]
test_raw_angular_reference[case17]
test_raw_angular_reference[case18]
test_raw_angular_reference[case19]
test_raw_angular_reference[case20]
test_raw_angular_reference[case21]
test_raw_angular_reference[case22]
test_raw_angular_reference[case23]
test_raw_angular_reference[case24]
test_raw_angular_reference[case25]
test_raw_angular_reference[case26]
test_raw_angular_reference[case27]
test_raw_angular_reference[case28]
test_raw_angular_reference[case29]
test_raw_angular_reference[case30]
test_raw_angular_reference[case31]
test_raw_angular_reference[case32]
test_raw_angular_reference[case33]
test_raw_angular_reference[case34]
test_raw_angular_reference[case35]
test_raw_angular_reference[case36]
test_raw_angular_reference[case37]
test_raw_angular_reference[case38]
test_raw_angular_reference[case39]
test_raw_angular_reference[case40]
test_raw_angular_reference[case41]
test_angular_energy_and_asymmetry[1e-05]
test_angular_energy_and_asymmetry[0.05]
test_angular_energy_and_asymmetry[0.5]
test_angular_energy_and_asymmetry[1.0]
test_angular_energy_and_asymmetry[10.0]
test_angular_energy_and_asymmetry[100.0]
test_jones_stokes_equivalence
test_zero_and_broadcast_angular_cases
test_invalid_angles[-0.1]
test_invalid_angles[3.241592653589793]
test_invalid_angles[nan]
test_invalid_angles[angle3]
test_angular_recurrence_rejects_missing_orders
```

Strengthen dipole scattering with absolute polarized areas in a medium, radar backscatter and normalized phase elements. The sign of the cosine term distinguishes forward and backward hemispheres even for equal intensity.

```text
test_weak_dipole_polarization_and_radar_area_in_water
```

### `particula/optics/tests/bulk_workspace_test.py`

Keep prepare_population_mie against CPU weighted sums and rejected metadata. Streaming across tiles and inactive weights can corrupt bulk reductions even when individual spheres match.

```text
test_streamed_population[False-cpu]
test_streamed_population[False-cuda:0]
test_streamed_population[True-cpu]
test_streamed_population[True-cuda:0]
test_population_metadata_rejection
```

### `particula/optics/tests/cross_sections_test.py`

Keep cross_sections against squared complex magnitudes, wavelength scaling and geometric area. Invalid angular input, overflow and upstream device status require separate outcomes.

```text
test_polarized_differential_cross_sections
test_differential_rejection[s10-s20-1-1]
test_differential_rejection[1-1-1-1]
test_differential_rejection[s12-s22-1-1]
test_differential_rejection[s13-s23-0-1]
test_differential_rejection[s14-s24-1-0]
test_differential_rejection[s15-s25-1-(1+0j)]
test_differential_overflow
test_device_particle_cross_sections[cpu]
test_device_particle_cross_sections[cuda:0]
```

### `particula/optics/tests/failure_contract_test.py`

Keep Mie domain and failure checks. Index matching, unresolved nonzero scattering, invalid coefficients and order boundaries distinguish valid zeros from silent arithmetic failure. Nonnegative absorption alone cannot resolve a vanishing imaginary index.

```text
test_complex_physical_coordinates_rejected[radius]
test_complex_physical_coordinates_rejected[wavelength]
test_complex_physical_coordinates_rejected[medium_index]
test_extreme_zero_and_unresolved_cases
test_cpu_rejects_unphysical_or_nonfinite_efficiencies[(2+0j)]
test_cpu_rejects_unphysical_or_nonfinite_efficiencies[(1e+200+0j)]
test_device_efficiency_failure_status[cpu]
test_device_efficiency_failure_status[cuda:0]
test_device_order_boundary_and_weak_absorption[cpu]
test_device_order_boundary_and_weak_absorption[cuda:0]
test_population_and_opacity_overflow
```

### `particula/optics/tests/humidity_test.py`

Keep subsaturated_growth and hydrate_index against equilibrium and dry limits. A finite wet size need not satisfy the equilibrium equation.

```text
test_subsaturated_growth
test_dry_limits
```

### `particula/optics/tests/large_angular_test.py`

Keep AMOS and Jacobi amplitudes and independent angular quadrature. NumPy, Warp CPU and CUDA each need off-forward checks. Different panel widths check resolution of the forward peak.

```text
test_large_angular_independent[numpy-(1.33+1e-08j)-100.0]
test_large_angular_independent[numpy-(1.33+1e-08j)-1000.0]
test_large_angular_independent[numpy-(1.33+1e-08j)-3000.0]
test_large_angular_independent[numpy-(1.33+1e-08j)-10000.0]
test_large_angular_independent[numpy-(1.5+0.1j)-100.0]
test_large_angular_independent[numpy-(1.5+0.1j)-1000.0]
test_large_angular_independent[numpy-(1.5+0.1j)-3000.0]
test_large_angular_independent[numpy-(1.5+0.1j)-10000.0]
test_large_angular_independent[numpy-(0.2+3j)-100.0]
test_large_angular_independent[numpy-(0.2+3j)-1000.0]
test_large_angular_independent[numpy-(0.2+3j)-3000.0]
test_large_angular_independent[numpy-(0.2+3j)-10000.0]
test_large_angular_independent[cpu-(1.33+1e-08j)-100.0]
test_large_angular_independent[cpu-(1.33+1e-08j)-1000.0]
test_large_angular_independent[cpu-(1.33+1e-08j)-3000.0]
test_large_angular_independent[cpu-(1.33+1e-08j)-10000.0]
test_large_angular_independent[cpu-(1.5+0.1j)-100.0]
test_large_angular_independent[cpu-(1.5+0.1j)-1000.0]
test_large_angular_independent[cpu-(1.5+0.1j)-3000.0]
test_large_angular_independent[cpu-(1.5+0.1j)-10000.0]
test_large_angular_independent[cpu-(0.2+3j)-100.0]
test_large_angular_independent[cpu-(0.2+3j)-1000.0]
test_large_angular_independent[cpu-(0.2+3j)-3000.0]
test_large_angular_independent[cpu-(0.2+3j)-10000.0]
test_large_angular_independent[cuda:0-(1.33+1e-08j)-100.0]
test_large_angular_independent[cuda:0-(1.33+1e-08j)-1000.0]
test_large_angular_independent[cuda:0-(1.33+1e-08j)-3000.0]
test_large_angular_independent[cuda:0-(1.33+1e-08j)-10000.0]
test_large_angular_independent[cuda:0-(1.5+0.1j)-100.0]
test_large_angular_independent[cuda:0-(1.5+0.1j)-1000.0]
test_large_angular_independent[cuda:0-(1.5+0.1j)-3000.0]
test_large_angular_independent[cuda:0-(1.5+0.1j)-10000.0]
test_large_angular_independent[cuda:0-(0.2+3j)-100.0]
test_large_angular_independent[cuda:0-(0.2+3j)-1000.0]
test_large_angular_independent[cuda:0-(0.2+3j)-3000.0]
test_large_angular_independent[cuda:0-(0.2+3j)-10000.0]
test_large_sphere_angular_integral[20-1000.0]
test_large_sphere_angular_integral[20-10000.0]
test_large_sphere_angular_integral[40-1000.0]
test_large_sphere_angular_integral[40-10000.0]
```

### `particula/optics/tests/mie_test.py`

Keep sphere efficiencies against saved values, direct SciPy Bessel calculations and Rayleigh limits. Medium scaling and input rejection catch normalization and domain errors separately from the reference comparison.

```text
test_reference_efficiencies[case0]
test_reference_efficiencies[case1]
test_reference_efficiencies[case2]
test_reference_efficiencies[case3]
test_reference_efficiencies[case4]
test_reference_efficiencies[case5]
test_reference_efficiencies[case6]
test_reference_efficiencies[case7]
test_reference_efficiencies[case8]
test_reference_efficiencies[case9]
test_reference_efficiencies[case10]
test_reference_efficiencies[case11]
test_reference_efficiencies[case12]
test_reference_efficiencies[case13]
test_reference_efficiencies[case14]
test_reference_efficiencies[case15]
test_reference_efficiencies[case16]
test_reference_efficiencies[case17]
test_reference_efficiencies[case18]
test_reference_efficiencies[case19]
test_reference_efficiencies[case20]
test_reference_efficiencies[case21]
test_reference_efficiencies[case22]
test_reference_efficiencies[case23]
test_reference_efficiencies[case24]
test_reference_efficiencies[case25]
test_reference_efficiencies[case26]
test_reference_efficiencies[case27]
test_reference_efficiencies[case28]
test_reference_efficiencies[case29]
test_reference_efficiencies[case30]
test_reference_efficiencies[case31]
test_reference_efficiencies[case32]
test_reference_efficiencies[case33]
test_reference_efficiencies[case34]
test_reference_efficiencies[case35]
test_reference_efficiencies[case36]
test_reference_efficiencies[case37]
test_reference_efficiencies[case38]
test_reference_efficiencies[case39]
test_reference_efficiencies[case40]
test_reference_efficiencies[case41]
test_reference_efficiencies[case42]
test_reference_efficiencies[case43]
test_reference_efficiencies[case44]
test_reference_efficiencies[case45]
test_reference_efficiencies[case46]
test_reference_efficiencies[case47]
test_reference_efficiencies[case48]
test_reference_efficiencies[case49]
test_reference_efficiencies[case50]
test_reference_efficiencies[case51]
test_reference_efficiencies[case52]
test_reference_efficiencies[case53]
test_reference_efficiencies[case54]
test_reference_efficiencies[case55]
test_reference_efficiencies[case56]
test_reference_efficiencies[case57]
test_reference_efficiencies[case58]
test_reference_efficiencies[case59]
test_reference_efficiencies[case60]
test_reference_efficiencies[case61]
test_reference_efficiencies[case62]
test_reference_efficiencies[case63]
test_reference_efficiencies[case64]
test_reference_efficiencies[case65]
test_reference_efficiencies[case66]
test_reference_efficiencies[case67]
test_reference_efficiencies[case68]
test_reference_efficiencies[case69]
test_reference_efficiencies[case70]
test_reference_efficiencies[case71]
test_reference_efficiencies[case72]
test_reference_efficiencies[case73]
test_reference_efficiencies[case74]
test_reference_efficiencies[case75]
test_reference_efficiencies[case76]
test_reference_efficiencies[case77]
test_reference_efficiencies[case78]
test_reference_efficiencies[case79]
test_reference_efficiencies[case80]
test_reference_efficiencies[case81]
test_reference_efficiencies[case82]
test_reference_efficiencies[case83]
test_reference_efficiencies[case84]
test_reference_efficiencies[case85]
test_reference_efficiencies[case86]
test_reference_efficiencies[case87]
test_reference_efficiencies[case88]
test_reference_efficiencies[case89]
test_reference_efficiencies[case90]
test_rayleigh_and_zero_limits
test_medium_equivalence_and_broadcasting
test_invalid_inputs[1.5--1]
test_invalid_inputs[1.5-10001]
test_invalid_inputs[(1.5-0.1j)-1]
test_invalid_inputs[0-1]
test_invalid_inputs[nan-1]
test_invalid_inputs[1.5-inf]
```

### `particula/optics/tests/optical_retrieval_science_test.py`

Keep retrieval setup against geometric bin widths and independently summed volume. Sizing water, growth and species density act at different stages and can cancel in an aggregate fit.

```text
test_integrated_diameter_bins_use_geometric_midpoints_without_rescaling
test_effective_population_removes_sizing_water_before_optical_growth
test_mixing_population_retains_each_dry_species_volume_by_bin
test_dry_volume_fractions_use_material_density_for_each_species
```

Keep detector projection, covariance whitening and normalized residuals. Explicit matrices distinguish channel selection, shared calibration and the direction of an adjoint.

```text
test_detector_projection_uses_selected_channels_and_group_weights
test_whitening_retains_shared_channel_calibration_uncertainty
test_residual_calculation_projects_adjoint_then_normalizes_by_uncertainty
```

Keep device growth and partition derivatives against mass balance, equilibrium roots and perturbed responses. A correct forward prediction does not establish a correct sensitivity.

```text
test_device_effective_population_hydrates_measured_growth_by_volume[cpu]
test_device_effective_population_hydrates_measured_growth_by_volume[cuda:0]
test_device_partition_adjoint_preserves_number_and_resolves_band[cpu]
test_device_partition_adjoint_preserves_number_and_resolves_band[cuda:0]
test_device_water_ratio_satisfies_curved_subsaturated_equilibrium[cpu]
test_device_water_ratio_satisfies_curved_subsaturated_equilibrium[cuda:0]
test_device_water_adjoint_matches_independent_subsaturated_root[cpu]
test_device_water_adjoint_matches_independent_subsaturated_root[cuda:0]
```

### `particula/optics/tests/optics_scientific_regressions_test.py`

Keep modal unitarity, Stokes rotation, polarizer frames and volume refractivity. Analytic identities isolate coefficient loss, sign reversal and dilution of the imaginary component.

```text
test_lossless_mie_conserves_energy_in_each_multipole
test_stokes_rotation_has_signed_double_angle
test_mueller_polarizer_uses_distinct_incident_and_exit_frames
test_hydrated_index_conserves_complex_volume_refractivity
```

Keep column, surface and shortwave budgets against slant lengths, scattering moments, pressure, Fresnel reflection and flux balance. Remapping and intensive scaling can fail while total depth stays plausible.

```text
test_slant_column_attenuates_along_layer_axis
test_population_column_uses_box_mapping_and_hg_moments
test_column_mixture_conserves_scattering_optical_depth_and_moments
test_column_scaling_preserves_intensive_optics
test_molecular_column_uses_pressure_mass_and_rayleigh_phase
test_ocean_brdf_matches_normal_incidence_fresnel_limit
test_shortwave_absorption_closes_atmosphere_and_surface_budget
```

### `particula/optics/tests/population_test.py`

Keep population weights against resolved counts, discrete bins, PDF integration and saved distributions. Incoherent angular sums, opacity units, empty populations and input rejection need separate controls.

```text
test_resolved_discrete_equivalence
test_pdf_product_quadrature
test_spectral_and_empty_reductions
test_incoherent_mueller_sum
test_column_and_opacity
test_invalid_measures[bad-kwargs0]
test_invalid_measures[discrete-kwargs1]
test_invalid_measures[particle_resolved-kwargs2]
test_invalid_measures[particle_resolved-kwargs3]
test_invalid_measures[continuous_pdf-kwargs4]
test_invalid_measures[continuous_pdf-kwargs5]
test_invalid_geometry_and_opacity
test_saved_pymiescatt_populations
```

### `particula/optics/tests/retrieval_test.py`

Keep synthetic retrieval closure and non-identifiability. Known growth and bin counts constrain the forward model. Indistinguishable species and extinction-only data expose spurious uniqueness.

```text
test_fit_index_and_growth[cpu]
test_fit_index_and_growth[cuda:0]
test_extinction_only_does_not_identify_n_and_k
test_mixing_fractions_preserve_dry_bin_counts_and_recover[cpu]
test_mixing_fractions_preserve_dry_bin_counts_and_recover[cuda:0]
test_diameter_measure_and_prescribed_growth
test_identical_species_yield_flat_mixing_profile
```

### `particula/optics/tests/shortwave_boundary_science_test.py`

Keep solar interpolation, partial bins, absorber columns and profile conservation. Direct integration catches wavelength-unit errors and transmission averaging before layer aggregation.

```text
test_solar_irradiance_interpolates_nm_and_returns_density_per_m
test_solar_band_energy_counts_fractional_native_bins
test_profile_grid_conserves_layer_depth_and_extends_by_pressure
test_gas_band_equivalent_preserves_solar_weighted_column_transmission
test_profile_gas_optical_depth_integrates_each_species_number_density
```

Keep signed geometry, Ross–Li, shadow, glint, flux and sensor response checks. Analytic angles and weighted bands isolate sign, variance and missing quadrature factors.

```text
test_dot_retains_signed_horizontal_projection
test_land_kernels_match_ross_li_in_two_closed_form_geometries
test_shadow_matches_projected_gaussian_tail
test_ocean_surface_glint_peak_scales_with_total_slope_variance
test_flux_difference_keeps_signed_physical_components
test_sensor_band_radiance_weights_both_response_and_node_width
```

### `particula/optics/tests/shortwave_test.py`

Keep solar_position, solve_shortwave and sensor integration against reference angles, slab limits and surface cases. Polar night, subdivision, partial bands and alignment errors exercise different boundaries.

```text
test_solar_geometry[67.3-26.6-2022-07-15T10:00-45.915728-173.643801]
test_solar_geometry[-45-179.9-2024-12-21T18:00-73.466944-106.851411]
test_solar_geometry[80-0-2024-12-21T12:00-103.441008-180.402982]
test_solar_geometry[-80--179.9-2024-12-21T20:00-61.803186-63.783868]
test_solar_geometry[35--106-2024-06-21T11:50-90.936773-60.196061]
test_solar_reference_energy_and_polar_night
test_absorbing_slab_and_energy_units
test_conservative_scattering_and_slab_subdivision[0.0001]
test_conservative_scattering_and_slab_subdivision[0.4]
test_conservative_scattering_and_slab_subdivision[30.0]
test_lambertian_radiance_sensor_and_response_order
test_surface_models
test_reject_misaligned_axes_and_invalid_bounds
test_partial_bands_and_profile_fields
test_ocean_angular_quadrature_and_reflection
test_sounding_absorber_number_column
```

### `particula/optics/tests/state_test.py`

Keep population_optics against grid quadrature and discrete equivalents. An empty box must stay empty and radius-grid nodes must remain optical sizes.

```text
test_pdf_uses_radius_grid_as_quadrature_and_optical_size[0.25]
test_pdf_uses_radius_grid_as_quadrature_and_optical_size[1.0]
test_pdf_uses_radius_grid_as_quadrature_and_optical_size[4.0]
test_resolved_boxes_and_empty_population_match_discrete_optics
```

### `particula/optics/tests/statistical_optics_test.py`

Keep core-shell and heating checks against homogeneous, dipole, occupancy and limiting cases. Different core fractions expose cancellation. These limits do not validate every finite-size coated sphere.

```text
test_invisible_shell
test_coated_rayleigh_limit
test_pure_spheres[0.0]
test_pure_spheres[1.0]
test_layer_heating[rank]
test_layer_heating[subgroup]
test_coating_domain
test_tiny_core_large_shell
test_core_shell_occupancy
test_matched_layers_are_homogeneous[8-(1.85+0.5j)]
test_matched_layers_are_homogeneous[60-1.5]
test_shell_absorption_at_limit
```

Keep statistical observation history, resident fluxes, streaming and fixed-node sensitivities. Ordered boxes, CPU reductions and derivative comparisons catch reordering, stale buffers and lost gradients.

```text
test_statistical_optical_history[numpy]
test_statistical_optical_history[cpu]
test_statistical_optical_history[cuda:0]
test_resident_column[cpu]
test_resident_column[cuda:0]
test_fixed_node_adjoint[cpu]
test_fixed_node_adjoint[cuda:0]
test_optical_history_rejects_reordered_boxes
test_streaming_spectral_reduction[None]
test_streaming_spectral_reduction[0]
```

### `particula/optics/tests/workspace_test.py`

Keep prepare_mie tiling, metadata and prepared-stream checks. Compare CPU efficiencies and device outputs across tile sizes. Replay and initialization require actual CUDA stream handling.

```text
test_workspace_tiles_and_reuse[cpu]
test_workspace_tiles_and_reuse[cuda:0]
test_workspace_metadata_rejection
test_workspace_replay_uses_prepared_cuda_stream[False-False]
test_workspace_replay_uses_prepared_cuda_stream[False-True]
test_workspace_replay_uses_prepared_cuda_stream[True-False]
test_workspace_replay_uses_prepared_cuda_stream[True-True]
test_workspace_initializes_on_prepared_stream[False-False]
test_workspace_initializes_on_prepared_stream[False-True]
test_workspace_initializes_on_prepared_stream[True-False]
test_workspace_initializes_on_prepared_stream[True-True]
```

### `particula/optics/tests/shortwave_transport_science_test.py`

Keep the added transport controls. Analytic phase moments, attenuation, source and reflection terms, Fresnel limits, band weights and signed net flux isolate errors that can cancel in whole-column energy closure.

```text
test_phase_basis_reconstructs_first_three_degrees
test_thin_exponential_coupled_attenuation
test_slab_transports_linear_isotropic_source
test_surface_modes_project_mean_and_first_harmonic
test_mode_interfaces_sum_repeated_surface_reflections
test_transport_optics_removes_only_forward_scattering
test_forward_only_scattering_preserves_horizontal_irradiance
test_glint_spectrum_at_brewster_and_normal_incidence
test_sampled_interval_clips_both_sides_of_spectral_peak
test_quadrature_combines_whole_bands_with_unequal_node_weights
test_net_flux_retains_upward_surface_source
```
