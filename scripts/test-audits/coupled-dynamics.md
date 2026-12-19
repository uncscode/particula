# Coupled condensation, parcel and transport checks

[Issue #1946](https://github.com/uncscode/particula/issues/1946) asked which
errors can survive a passing mass budget. The added tests check individual
gas species, both signs of transfer, heat, elapsed time and box identity.
The calculations in the library are unchanged.

| Scope | Pinned families / cases | Main families / cases | Revised families / cases |
| --- | --- | --- | --- |
| Coupled condensation | 156 / 360 | 156 / 360 | 159 / 366 |
| Parcels | 63 / 143 | 64 / 144 | 65 / 146 |
| Dynamics | 110 / 414 | 110 / 414 | 112 / 416 |
| Direct condensation wrapper | 137 / 283 | 137 / 283 | 137 / 283 |
| Companion parallel reductions | 4 / 58 | 4 / 58 | 5 / 70 |

The first four rows cover the 30 files in the issue. Comparing pytest
IDs from `4279f669` to `71ad0796` found one addition,
`parcel_rk23_test.py::test_cpu_trial_commands_match_direct_launches`.
Every original file and case survives. The companion module already
compared chunked heat to the scalar reference on main, an assertion added
after the pin. It hosts the new unequal-volume comparisons because it
owns the partial-chunk fixtures. No case was deleted. Hosted runtime
and the cost of the added cases have not been measured.

## Reproduce the selection

Save the file list from this revision before comparing checkouts. Run from
the repository root with the scientific test dependencies, Warp and the
local AIOMFAC package. Use the first 30 paths for the issue alone.

```bash
mapfile -t files < <(sed -n 's/^### `\(particula\/.*_test.py\)`$/\1/p' scripts/test-audits/coupled-dynamics.md)
export PYTHONPATH="$PWD:$PWD/packages/particula-aiomfac/src"
python -m pytest -Werror --collect-only -q "${files[@]}"
python -m coverage run --branch --source=particula -m pytest -Werror -ra "${files[@]}"
python -m coverage json --include='particula/dynamics/*,particula/gpu/kernels/*,particula/runnable.py,particula/_cpu_batch.py' --omit='*/tests/*'
python -m pytest -Werror -ra particula/gpu/kernels/tests/condensation_{stiffness,autodiff,graph_capture}_test.py
```

The pinned revision was collected for inventory. On Linux, Python 3.12
passed 1,256 cases on main. The revised selection passed 1,278 on each of
3.12, 3.13 and 3.14. Three historical host-readback checks skipped on
each run. The normal `not slow and not performance` filter selects 1,247
of 1,281 cases. The full three-version PR workflow is unchanged.
The additional three GPU modules passed 21 checks on 3.12 with one CPU
capture skip and the expected CUDA public-step capture failure.

The runs included native CPU, Warp CPU and an NVIDIA RTX 5060. A
`cpu` label can mean SciPy for parcel trajectories or Warp CPU for
direct kernels. The direct wrapper's `device` fixture means Warp CPU.
Its `warp and cuda` marker selects 31 entries, omitting some device
mismatch checks that request CUDA inside the test. Use the full selection
above to exercise them. For the companion test, select
`-k unequal_box_volumes` and inspect the literal device IDs below.
Different mode requests can share an implementation, including serial
optimized and reference execution on Warp CPU.

Compare the sets of executed lines and branch pairs by file in the two
Python 3.12 coverage reports. This measures Python control flow, including
launch preparation. Device arithmetic is checked through downloaded
results. It does not measure CUDA instruction coverage.

No hit was lost. The table uses per-file covered_lines and covered_branches
from the coverage summary, excluding non-statement lines.

| Python implementation | Lines hit on main | Lines hit now | Branches hit on main | Branches hit now |
| --- | ---: | ---: | ---: | ---: |
| Condensation | 1390 | 1392 | 393 | 395 |
| Other dynamics | 5130 | 5131 | 1153 | 1154 |
| GPU kernels | 2527 | 2536 | 393 | 399 |
| Batch and runnable | 165 | 165 | 43 | 43 |

## Fault detection

Each row represents one temporary edit tested separately in a disposable
checkout. Counts are failures in the affected file on main and with the
change. They describe only that selection. The parallel comparison used
`-k 'chunk_reduction or unequal_box_volumes'`.

| Deliberate change | Before | After | Distinguishing check |
| --- | ---: | ---: | --- |
| Use the first mapped latent heat for every gas | 0 | 2 | Opposite fluxes at both volumes |
| Use initial vapor for every staggered rate | 3 | 6 | Both sweeps across all three measures |
| Divide tracer uptake equally across bins | 0 | 2 | Count-weighted endpoint pulse on CPU and CUDA |
| Evaluate every batched rate on box zero | 0 | 1 | Unequal-volume dilution rates |
| Exchange conduction and radiation in the CPU heat ledger | 3 | 4 | Individual components against the temperature root |
| Use box zero volume for every chunked reference reduction | 0 | 2 | Unequal-volume reference on Warp CPU and CUDA |

## What the references establish

- CPU condensation uses the explicit transport equations in
  `native_step_test._independent_rates` and staged mass accounting in
  `native_staggered_test._oracle`. Both import the shared state from
  `species_mapping_test`. Several older latent checks reuse production
  helpers, so they remain integration checks.
- The GPU wrapper publishes 136 functions from
  `_condensation_test_support.py` plus one export check. Its four-step
  NumPy calculation assumes unit volume and shares some physical helpers
  with the CPU library.
  For independent transport use `condensation_native_test._oracle` via
  `condensation_parallel_test`. The new case checks remaining gas and
  its change separately. It also derives joules from the actual particle
  mass change times represented counts and latent heat. The mixed case
  retains vapor. Exhaustion and rounding have separate fixtures.
  The 257-slot comparison does not exercise the large multiblock or
  single-gas CUDA paths or discrete populations at unequal volumes.
- Commit `44a0438ece7` removed an exhausted-uptake case from the older
  parity matrix. Do not count that dormant branch as evidence. The
  skipped tests date to `d6b4f29000f` and assume host checks during
  prepared enqueue. Stiffness, graph capture and autodiff import the
  same support module. The stiffness wrapper collects two other support
  functions, `test_condensation_production_stiffness_recorded_contract`
  and `test_condensation_production_stiffness_cuda_slice`. The remaining
  23 historical definitions are listed at the end. No test definition in
  the 30 issue files was missing from collection.
- These checks do not establish a general stable timestep, agreement
  across arbitrary precision regimes or graph capture of the public step.
  Builder validation after partial configuration and historical candidate
  qualification are separate questions.

## Reading the inventory

Each group below identifies the implementation or operation, comparison
and fault it protects against. Keep all listed selectors. **Strengthen**
marks added or revised checks. Append `::` and one complete line from a
block to its file heading, preserving any class name and parameter suffix.

## Coupled condensation

### `particula/dynamics/condensation/condensation_builder/tests/condensation_isothermal_staggered_builder_test.py`

Keep the staggered builder defaults, setter domains and fluent build. Literal modes, batch bounds, shuffle flags and seed forms expose lost controls. Only construction checks missing required state.

```text
test_builder_instantiation_defaults
test_set_theta_mode_valid_modes
test_set_theta_mode_invalid_raises
test_set_num_batches_valid
test_set_num_batches_invalid[0]
test_set_num_batches_invalid[-1]
test_set_shuffle_each_step_toggle
test_set_random_state_values[42]
test_set_random_state_values[None]
test_method_chaining_and_build_returns_strategy
test_build_without_required_parameters_raises
```

### `particula/dynamics/condensation/tests/condensation_latent_heat_builder_test.py`

Keep latent builder construction and exports. Scalar, strategy, default and competing inputs distinguish precedence from validation and gas updates.

```text
test_build_with_latent_heat_strategy_returns_condensation_latent_heat
test_build_missing_required_parameters_raises_value_error
test_set_latent_heat_strategy_passes_strategy_through
test_set_latent_heat_accepts_positive_scalar
test_set_latent_heat_rejects_none
test_set_latent_heat_rejects_invalid_values[value0-latent_heat must be a positive finite scalar, got array-like value]
test_set_latent_heat_rejects_invalid_values[nan-latent_heat must be a positive finite scalar, got non-finite value]
test_set_latent_heat_rejects_invalid_values[inf-latent_heat must be a positive finite scalar, got non-finite value]
test_set_latent_heat_rejects_invalid_values[0.0-latent_heat must be a positive finite scalar, got non-positive value]
test_set_latent_heat_rejects_invalid_values[-1.0-latent_heat must be a positive finite scalar, got non-positive value]
test_update_gases_defaults_true_and_can_be_overridden
test_set_latent_heat_strategy_rejects_invalid_objects
test_build_with_strategy_and_scalar_preserves_constructor_precedence
test_unset_latent_heat_keeps_constructor_default
test_builder_package_export_imports_cleanly
```

Keep dictionary loading and reset. Explicit and implicit SI units, omitted fields and missing or extra keys expose stale configuration and ignored keys.

```text
test_set_parameters_accepts_optional_latent_heat_keys
test_set_parameters_uses_default_units_when_unit_keys_are_omitted
test_set_parameters_clears_omitted_optional_latent_heat_state
test_set_parameters_resets_omitted_update_gases_state
test_set_parameters_missing_required_key_raises_value_error
test_set_parameters_rejects_unknown_keys
test_reset_optional_latent_heat_state_clears_optional_fields
```

### `particula/dynamics/condensation/tests/native_latent_condensation_test.py`

Keep CondensationLatentHeat initialization, inherited API and strategy resolution. Type, logging and initial energy distinguish constant, strategy and isothermal fallbacks.

```text
TestCondensationLatentHeat::test_base_class_params_forwarded
TestCondensationLatentHeat::test_inherited_methods_work
TestCondensationLatentHeat::test_instantiation_isothermal_fallback
TestCondensationLatentHeat::test_instantiation_with_constant_fallback
TestCondensationLatentHeat::test_instantiation_with_strategy
TestCondensationLatentHeat::test_last_latent_heat_energy_initialized
TestCondensationLatentHeat::test_resolution_priority_strategy_over_constant
TestCondensationLatentHeat::test_resolution_with_array_latent_heat_logs_and_falls_back
TestCondensationLatentHeat::test_resolution_with_negative_latent_heat_logs_and_falls_back
```

Keep surface pressure and transport checks. Species widths, viscosity, skips and concentration scaling catch lane or shape errors. Isothermal parity and the non-increase bound alone cannot prove a thermal correction.

```text
TestCondensationLatentHeat::test_get_vapor_pressure_surface_multi_species
TestCondensationLatentHeat::test_get_vapor_pressure_surface_rejects_nonfinite_kelvin
TestCondensationLatentHeat::test_get_vapor_pressure_surface_single_species
TestCondensationLatentHeat::test_mass_transfer_rate_isothermal_parity
TestCondensationLatentHeat::test_mass_transfer_rate_multi_species
TestCondensationLatentHeat::test_mass_transfer_rate_reduced_with_latent_heat
TestCondensationLatentHeat::test_mass_transfer_rate_single_species
TestCondensationLatentHeat::test_rate_isothermal_parity
TestCondensationLatentHeat::test_rate_respects_skip_partitioning
TestCondensationLatentHeat::test_rate_scales_by_concentration
TestCondensationLatentHeat::test_rate_skip_partitioning_out_of_bounds_raises
TestCondensationLatentHeat::test_step_dynamic_viscosity_pass_through
```

Keep the invalid-input paths. Pressure differences have a sanitization rule while invalid temperature-dependent properties, time and storage must reject.

```text
TestCondensationLatentHeat::test_nonfinite_latent_heat_raises
TestCondensationLatentHeat::test_nonfinite_pressure_delta_matches_isothermal
TestCondensationLatentHeat::test_nonfinite_pressure_delta_sanitized
TestCondensationLatentHeat::test_nonfinite_thermal_conductivity_raises
TestCondensationLatentHeat::test_nonfinite_vapor_pressure_surface_raises
TestCondensationLatentHeat::test_small_negative_concentration_rejects_without_mutation
TestCondensationLatentHeat::test_step_rejects_invalid_concentration_for_norm_conc
TestCondensationLatentHeat::test_step_rejects_invalid_time_step
TestCondensationLatentHeat::test_step_rejects_nonpositive_volume
```

Keep the native step and runnable checks. Mass totals, positivity, updated gas, types and object identity detect lost writes across one and multiple species. Totals can hide compensating errors.

```text
TestCondensationLatentHeat::test_step_clamps_gas_concentration_nonnegative
TestCondensationLatentHeat::test_step_isothermal_parity
TestCondensationLatentHeat::test_step_mass_condensation_runnable_compatibility
TestCondensationLatentHeat::test_step_mass_conservation_data_only
TestCondensationLatentHeat::test_step_mass_conservation_multi_species
TestCondensationLatentHeat::test_step_mass_conservation_single_species
TestCondensationLatentHeat::test_step_retains_native_objects
TestCondensationLatentHeat::test_step_returns_correct_types_data
TestCondensationLatentHeat::test_step_updates_gas_when_enabled
```

Keep sign and energy diagnostics for enabled, skipped and fixed-reservoir runs. Several derive mass from production rates and therefore test bookkeeping only.

```text
TestCondensationLatentHeat::test_step_energy_sign_convention
TestCondensationLatentHeat::test_step_energy_tracking_data_inputs
TestCondensationLatentHeat::test_step_energy_tracking_matches_dm_times_l
TestCondensationLatentHeat::test_step_energy_tracking_skip_partitioning
TestCondensationLatentHeat::test_step_energy_tracking_update_gases_false
```

Strengthen the single-step reference with scalar kinetic and thermal equations, unequal gas heats and an inert lane. Opposing transfers at two volumes distinguish wrong gas order from a second volume division. This latent heat case uses resolved particles. The separate staggered case covers all three population measures without heat feedback.

```text
test_mapped_opposing_fluxes_release_signed_heat[0.25]
test_mapped_opposing_fluxes_release_signed_heat[4.0]
```

### `particula/dynamics/condensation/tests/native_staggered_test.py`

Keep the two-sweep scalar comparison. Step fractions, batch splits, clipped evaporation, refreshed gas and frozen gas exercise different terms. The PDF uses full-grid trapezoids even for a subset.

```text
test_native_staggered_scalar_oracle[True-1-half-particle_resolved-0.25]
test_native_staggered_scalar_oracle[True-1-half-particle_resolved-1.0]
test_native_staggered_scalar_oracle[True-1-half-particle_resolved-4.0]
test_native_staggered_scalar_oracle[True-1-half-discrete-1.0]
test_native_staggered_scalar_oracle[True-1-half-continuous_pdf-1.0]
test_native_staggered_scalar_oracle[True-1-random-particle_resolved-0.25]
test_native_staggered_scalar_oracle[True-1-random-particle_resolved-1.0]
test_native_staggered_scalar_oracle[True-1-random-particle_resolved-4.0]
test_native_staggered_scalar_oracle[True-1-random-discrete-1.0]
test_native_staggered_scalar_oracle[True-1-random-continuous_pdf-1.0]
test_native_staggered_scalar_oracle[True-1-batch-particle_resolved-0.25]
test_native_staggered_scalar_oracle[True-1-batch-particle_resolved-1.0]
test_native_staggered_scalar_oracle[True-1-batch-particle_resolved-4.0]
test_native_staggered_scalar_oracle[True-1-batch-discrete-1.0]
test_native_staggered_scalar_oracle[True-1-batch-continuous_pdf-1.0]
test_native_staggered_scalar_oracle[True-2-half-particle_resolved-0.25]
test_native_staggered_scalar_oracle[True-2-half-particle_resolved-1.0]
test_native_staggered_scalar_oracle[True-2-half-particle_resolved-4.0]
test_native_staggered_scalar_oracle[True-2-half-discrete-1.0]
test_native_staggered_scalar_oracle[True-2-half-continuous_pdf-1.0]
test_native_staggered_scalar_oracle[True-2-random-particle_resolved-0.25]
test_native_staggered_scalar_oracle[True-2-random-particle_resolved-1.0]
test_native_staggered_scalar_oracle[True-2-random-particle_resolved-4.0]
test_native_staggered_scalar_oracle[True-2-random-discrete-1.0]
test_native_staggered_scalar_oracle[True-2-random-continuous_pdf-1.0]
test_native_staggered_scalar_oracle[True-2-batch-particle_resolved-0.25]
test_native_staggered_scalar_oracle[True-2-batch-particle_resolved-1.0]
test_native_staggered_scalar_oracle[True-2-batch-particle_resolved-4.0]
test_native_staggered_scalar_oracle[True-2-batch-discrete-1.0]
test_native_staggered_scalar_oracle[True-2-batch-continuous_pdf-1.0]
test_native_staggered_scalar_oracle[True-9-half-particle_resolved-0.25]
test_native_staggered_scalar_oracle[True-9-half-particle_resolved-1.0]
test_native_staggered_scalar_oracle[True-9-half-particle_resolved-4.0]
test_native_staggered_scalar_oracle[True-9-half-discrete-1.0]
test_native_staggered_scalar_oracle[True-9-half-continuous_pdf-1.0]
test_native_staggered_scalar_oracle[True-9-random-particle_resolved-0.25]
test_native_staggered_scalar_oracle[True-9-random-particle_resolved-1.0]
test_native_staggered_scalar_oracle[True-9-random-particle_resolved-4.0]
test_native_staggered_scalar_oracle[True-9-random-discrete-1.0]
test_native_staggered_scalar_oracle[True-9-random-continuous_pdf-1.0]
test_native_staggered_scalar_oracle[True-9-batch-particle_resolved-0.25]
test_native_staggered_scalar_oracle[True-9-batch-particle_resolved-1.0]
test_native_staggered_scalar_oracle[True-9-batch-particle_resolved-4.0]
test_native_staggered_scalar_oracle[True-9-batch-discrete-1.0]
test_native_staggered_scalar_oracle[True-9-batch-continuous_pdf-1.0]
test_native_staggered_scalar_oracle[False-1-half-particle_resolved-0.25]
test_native_staggered_scalar_oracle[False-1-half-particle_resolved-1.0]
test_native_staggered_scalar_oracle[False-1-half-particle_resolved-4.0]
test_native_staggered_scalar_oracle[False-1-half-discrete-1.0]
test_native_staggered_scalar_oracle[False-1-half-continuous_pdf-1.0]
test_native_staggered_scalar_oracle[False-1-random-particle_resolved-0.25]
test_native_staggered_scalar_oracle[False-1-random-particle_resolved-1.0]
test_native_staggered_scalar_oracle[False-1-random-particle_resolved-4.0]
test_native_staggered_scalar_oracle[False-1-random-discrete-1.0]
test_native_staggered_scalar_oracle[False-1-random-continuous_pdf-1.0]
test_native_staggered_scalar_oracle[False-1-batch-particle_resolved-0.25]
test_native_staggered_scalar_oracle[False-1-batch-particle_resolved-1.0]
test_native_staggered_scalar_oracle[False-1-batch-particle_resolved-4.0]
test_native_staggered_scalar_oracle[False-1-batch-discrete-1.0]
test_native_staggered_scalar_oracle[False-1-batch-continuous_pdf-1.0]
test_native_staggered_scalar_oracle[False-2-half-particle_resolved-0.25]
test_native_staggered_scalar_oracle[False-2-half-particle_resolved-1.0]
test_native_staggered_scalar_oracle[False-2-half-particle_resolved-4.0]
test_native_staggered_scalar_oracle[False-2-half-discrete-1.0]
test_native_staggered_scalar_oracle[False-2-half-continuous_pdf-1.0]
test_native_staggered_scalar_oracle[False-2-random-particle_resolved-0.25]
test_native_staggered_scalar_oracle[False-2-random-particle_resolved-1.0]
test_native_staggered_scalar_oracle[False-2-random-particle_resolved-4.0]
test_native_staggered_scalar_oracle[False-2-random-discrete-1.0]
test_native_staggered_scalar_oracle[False-2-random-continuous_pdf-1.0]
test_native_staggered_scalar_oracle[False-2-batch-particle_resolved-0.25]
test_native_staggered_scalar_oracle[False-2-batch-particle_resolved-1.0]
test_native_staggered_scalar_oracle[False-2-batch-particle_resolved-4.0]
test_native_staggered_scalar_oracle[False-2-batch-discrete-1.0]
test_native_staggered_scalar_oracle[False-2-batch-continuous_pdf-1.0]
test_native_staggered_scalar_oracle[False-9-half-particle_resolved-0.25]
test_native_staggered_scalar_oracle[False-9-half-particle_resolved-1.0]
test_native_staggered_scalar_oracle[False-9-half-particle_resolved-4.0]
test_native_staggered_scalar_oracle[False-9-half-discrete-1.0]
test_native_staggered_scalar_oracle[False-9-half-continuous_pdf-1.0]
test_native_staggered_scalar_oracle[False-9-random-particle_resolved-0.25]
test_native_staggered_scalar_oracle[False-9-random-particle_resolved-1.0]
test_native_staggered_scalar_oracle[False-9-random-particle_resolved-4.0]
test_native_staggered_scalar_oracle[False-9-random-discrete-1.0]
test_native_staggered_scalar_oracle[False-9-random-continuous_pdf-1.0]
test_native_staggered_scalar_oracle[False-9-batch-particle_resolved-0.25]
test_native_staggered_scalar_oracle[False-9-batch-particle_resolved-1.0]
test_native_staggered_scalar_oracle[False-9-batch-particle_resolved-4.0]
test_native_staggered_scalar_oracle[False-9-batch-discrete-1.0]
test_native_staggered_scalar_oracle[False-9-batch-continuous_pdf-1.0]
test_repeated_evaporation_cannot_spend_original_mass_twice[0.25]
test_repeated_evaporation_cannot_spend_original_mass_twice[1.0]
test_repeated_evaporation_cannot_spend_original_mass_twice[4.0]
test_staggered_uptake_reads_gas_updated_by_preceding_batches
```

Keep RNG advancement and rejection boundaries. Compare both NumPy streams with independent draws and snapshots before invalid controls and injected late failure.

```text
test_staggered_reuses_caller_random_state_without_reseeding[default_rng]
test_staggered_reuses_caller_random_state_without_reseeding[RandomState]
test_mutated_controls_reject_before_random_draw_or_state_write[theta_mode-unknown]
test_mutated_controls_reject_before_random_draw_or_state_write[num_batches-0]
test_mutated_controls_reject_before_random_draw_or_state_write[num_batches-1.5]
test_mutated_controls_reject_before_random_draw_or_state_write[num_batches-True]
test_mutated_controls_reject_before_random_draw_or_state_write[shuffle_each_step-yes]
test_late_staggered_failure_does_not_publish_earlier_batches
```

Strengthen both sweeps with simultaneous uptake and evaporation in successive batches. Match per-slot increments and both gas changes at a quarter cubic metre for counts and radius ordinates.

```text
test_opposing_transfers_use_updated_gas_in_both_sweeps[particle_resolved]
test_opposing_transfers_use_updated_gas_in_both_sweeps[discrete]
test_opposing_transfers_use_updated_gas_in_both_sweeps[continuous_pdf]
```

### `particula/dynamics/condensation/tests/species_mapping_test.py`

Keep CondensationSpeciesMap provenance and full-width validation. Literal indices and immutable snapshots detect compaction, accidental identity maps and admission of unsupported boxes.

```text
test_explicit_permutation_unequal_width_and_detached_indices
test_full_gas_flags_and_skip_do_not_compact_storage[flags0-skip0-expected0]
test_full_gas_flags_and_skip_do_not_compact_storage[flags1-None-expected1]
test_full_gas_flags_and_skip_do_not_compact_storage[flags2-None-expected2]
test_explicit_empty_map_is_valid_and_omitted_map_is_not
test_map_rejects_ambiguous_provenance[names0-pairs0]
test_map_rejects_ambiguous_provenance[names1-pairs1]
test_map_rejects_ambiguous_provenance[AB-pairs2]
test_map_rejects_ambiguous_provenance[names3-pairs3]
test_map_rejects_ambiguous_provenance[names4-pairs4]
test_map_rejects_ambiguous_provenance[names5-pairs5]
test_map_rejects_ambiguous_provenance[names6-pairs6]
test_map_rejects_ambiguous_provenance[names7-pairs7]
test_map_rejects_ambiguous_provenance[names8-pairs8]
test_map_rejects_ambiguous_provenance[names9-pairs9]
test_map_rejects_ambiguous_provenance[names10-pairs10]
test_map_rejects_ambiguous_provenance[names11-pairs11]
test_map_detaches_caller_sequences_and_is_immutable
test_invalid_skip_indices[skip0]
test_invalid_skip_indices[skip1]
test_invalid_skip_indices[skip2]
test_invalid_skip_indices[skip3]
test_mapping_validates_particle_bounds_even_when_all_gas_disabled
test_valid_multibox_state_is_rejected_before_scientific_work
```

Keep native input admission and builder propagation. Malformed arrays, thermodynamic domains, factory and fluent paths probe silent repair, retained aliases and lost configuration.

```text
test_mutated_gas_rejects_without_repair[concentration-value0]
test_mutated_gas_rejects_without_repair[concentration-value1]
test_mutated_gas_rejects_without_repair[concentration-value2]
test_mutated_gas_rejects_without_repair[concentration-value3]
test_mutated_gas_rejects_without_repair[molar_mass-value4]
test_mutated_gas_rejects_without_repair[molar_mass-value5]
test_mutated_gas_rejects_without_repair[partitioning-value6]
test_mutated_gas_rejects_without_repair[name-value7]
test_mutated_particle_rejects_without_repair[volume-value0]
test_mutated_particle_rejects_without_repair[masses-value1]
test_mutated_particle_rejects_without_repair[charge-value2]
test_mutated_particle_rejects_without_repair[concentration-value3]
test_mutated_particle_rejects_without_repair[density-value4]
test_mutated_particle_rejects_without_repair[distribution_type-None]
test_invalid_environment[0-101325]
test_invalid_environment[nan-101325]
test_invalid_environment[298-inf]
test_invalid_environment[298--1]
test_invalid_environment[temperature4-101325]
test_native_strategy_configuration_rejects_without_mutation[species_map-None-CondensationIsothermal]
test_native_strategy_configuration_rejects_without_mutation[species_map-None-CondensationIsothermalStaggered]
test_native_strategy_configuration_rejects_without_mutation[species_map-None-CondensationLatentHeat]
test_native_strategy_configuration_rejects_without_mutation[molar_mass-value1-CondensationIsothermal]
test_native_strategy_configuration_rejects_without_mutation[molar_mass-value1-CondensationIsothermalStaggered]
test_native_strategy_configuration_rejects_without_mutation[molar_mass-value1-CondensationLatentHeat]
test_native_strategy_configuration_rejects_without_mutation[diffusion_coefficient-value2-CondensationIsothermal]
test_native_strategy_configuration_rejects_without_mutation[diffusion_coefficient-value2-CondensationIsothermalStaggered]
test_native_strategy_configuration_rejects_without_mutation[diffusion_coefficient-value2-CondensationLatentHeat]
test_native_strategy_configuration_rejects_without_mutation[accommodation_coefficient-value3-CondensationIsothermal]
test_native_strategy_configuration_rejects_without_mutation[accommodation_coefficient-value3-CondensationIsothermalStaggered]
test_native_strategy_configuration_rejects_without_mutation[accommodation_coefficient-value3-CondensationLatentHeat]
test_native_strategy_configuration_rejects_without_mutation[activity_strategy-None-CondensationIsothermal]
test_native_strategy_configuration_rejects_without_mutation[activity_strategy-None-CondensationIsothermalStaggered]
test_native_strategy_configuration_rejects_without_mutation[activity_strategy-None-CondensationLatentHeat]
test_native_strategy_configuration_rejects_without_mutation[surface_strategy-None-CondensationIsothermal]
test_native_strategy_configuration_rejects_without_mutation[surface_strategy-None-CondensationIsothermalStaggered]
test_native_strategy_configuration_rejects_without_mutation[surface_strategy-None-CondensationLatentHeat]
test_native_strategy_configuration_rejects_without_mutation[vapor_pressure_strategy-None-CondensationIsothermal]
test_native_strategy_configuration_rejects_without_mutation[vapor_pressure_strategy-None-CondensationIsothermalStaggered]
test_native_strategy_configuration_rejects_without_mutation[vapor_pressure_strategy-None-CondensationLatentHeat]
test_factory_and_fluent_builder_preserve_native_configuration[isothermal]
test_factory_and_fluent_builder_preserve_native_configuration[isothermal_staggered]
test_factory_and_fluent_builder_preserve_native_configuration[latent_heat]
test_native_builder_type_failure_keeps_prior_configuration[species_map]
test_native_builder_type_failure_keeps_prior_configuration[activity_strategy]
test_native_builder_type_failure_keeps_prior_configuration[surface_strategy]
test_native_builder_type_failure_keeps_prior_configuration[vapor_pressure_strategy]
test_vapor_sequence_is_detached_and_keeps_gas_order
```

Keep condensation_population_weights against counts divided by volume and the nonuniform trapezoid rule. Unit volume alone masks repeated normalization. The historical `test_discrete_weights_are_already_density` selector checks numerical equality at 1 m³ only. Its non-unit companions verify the volume division.

```text
test_resolved_inventory_weights_have_one_volume_division[0.25]
test_resolved_inventory_weights_have_one_volume_division[1.0]
test_resolved_inventory_weights_have_one_volume_division[4.0]
test_nonunit_binned_weights_scale_inversely_with_volume[0.25-discrete]
test_nonunit_binned_weights_scale_inversely_with_volume[0.25-continuous_pdf]
test_nonunit_binned_weights_scale_inversely_with_volume[4.0-discrete]
test_nonunit_binned_weights_scale_inversely_with_volume[4.0-continuous_pdf]
test_pdf_integrates_mass_times_density_on_nonuniform_radius_grid
test_discrete_weights_are_already_density
```

Keep mapped rate equations, density conversion, inactive slots and unmapped material. Explicit radius, composition and transport calculations distinguish dropped solute from a disabled gas lane.

```text
test_native_mapped_rates_against_independent_equations[0.25-CondensationIsothermal]
test_native_mapped_rates_against_independent_equations[0.25-CondensationIsothermalStaggered]
test_native_mapped_rates_against_independent_equations[0.25-CondensationLatentHeat]
test_native_mapped_rates_against_independent_equations[1.0-CondensationIsothermal]
test_native_mapped_rates_against_independent_equations[1.0-CondensationIsothermalStaggered]
test_native_mapped_rates_against_independent_equations[1.0-CondensationLatentHeat]
test_native_mapped_rates_against_independent_equations[4.0-CondensationIsothermal]
test_native_mapped_rates_against_independent_equations[4.0-CondensationIsothermalStaggered]
test_native_mapped_rates_against_independent_equations[4.0-CondensationLatentHeat]
test_native_rate_density_and_disabled_lanes[CondensationIsothermal]
test_native_rate_density_and_disabled_lanes[CondensationIsothermalStaggered]
test_native_rate_density_and_disabled_lanes[CondensationLatentHeat]
test_native_activity_retains_unmapped_particle_material
test_inactive_nodes_have_no_native_mass_rate
```

### `particula/dynamics/condensation/tests/staggered_controls_test.py`

Keep staggered theta construction. Half, batch and random fractions have distinct limits. Empty and singleton arrays, API errors, repeat seeds and different seeds detect wrong shapes and accidental reseeding.

```text
TestStaggeredControls::test_defaults
TestStaggeredControls::test_get_theta_values_batch_mode_returns_ones
TestStaggeredControls::test_get_theta_values_half_mode_returns_half
TestStaggeredControls::test_get_theta_values_invalid_theta_mode_raises_value_error
TestStaggeredControls::test_get_theta_values_random_mode_accepts_generator
TestStaggeredControls::test_get_theta_values_random_mode_accepts_random_state
TestStaggeredControls::test_get_theta_values_random_mode_different_seed
TestStaggeredControls::test_get_theta_values_random_mode_range_and_shape
TestStaggeredControls::test_get_theta_values_random_mode_reproducible
TestStaggeredControls::test_get_theta_values_single_particle_all_modes
TestStaggeredControls::test_get_theta_values_zero_particles_returns_empty
TestStaggeredControls::test_invalid_theta_mode_raises
TestStaggeredControls::test_theta_mode_batch_stores_batches
TestStaggeredControls::test_theta_mode_random_stores_seed
```

Keep batch partition and validation. Index coverage, order, clipping logs and reproducibility distinguish missing nodes, empty chunks and unexpected shuffles across RNG types.

```text
TestStaggeredControls::test_make_batches_correct_count
TestStaggeredControls::test_make_batches_generator_shuffle_path
TestStaggeredControls::test_make_batches_more_batches_than_particles
TestStaggeredControls::test_make_batches_no_shuffle_when_disabled
TestStaggeredControls::test_make_batches_preserves_all_indices
TestStaggeredControls::test_make_batches_random_state_shuffle_path
TestStaggeredControls::test_make_batches_reproducible
TestStaggeredControls::test_make_batches_shuffles_when_enabled
TestStaggeredControls::test_make_batches_single_batch
TestStaggeredControls::test_make_batches_single_particle
TestStaggeredControls::test_make_batches_zero_particles_returns_empty
TestStaggeredControls::test_num_batches_equals_particles_no_log
TestStaggeredControls::test_num_batches_exceeds_particles_clips_and_logs_info
TestStaggeredControls::test_num_batches_less_than_one_raises
TestStaggeredControls::test_num_batches_one_creates_single_batch
TestStaggeredControls::test_validate_num_batches_negative_raises_value_error
TestStaggeredControls::test_validate_num_batches_zero_raises_value_error
TestStaggeredControls::test_zero_particles_returns_empty_batches_no_log
```

### `particula/dynamics/condensation/tests/staggered_mass_conservation_test.py`

Keep single, repeated and long-step integration checks. Compare particle plus gas kg against initial mass for each sweep setting. The large-step bound is a coarse drift screen.

```text
TestMassConservation::test_mass_conservation_single_step[half-1]
TestMassConservation::test_mass_conservation_single_step[half-100]
TestMassConservation::test_mass_conservation_single_step[half-1000]
TestMassConservation::test_mass_conservation_single_step[half-10000]
TestMassConservation::test_mass_conservation_single_step[random-1]
TestMassConservation::test_mass_conservation_single_step[random-100]
TestMassConservation::test_mass_conservation_single_step[random-1000]
TestMassConservation::test_mass_conservation_single_step[random-10000]
TestMassConservation::test_mass_conservation_single_step[batch-1]
TestMassConservation::test_mass_conservation_single_step[batch-100]
TestMassConservation::test_mass_conservation_single_step[batch-1000]
TestMassConservation::test_mass_conservation_single_step[batch-10000]
TestMassConservation::test_mass_conservation_multi_step[half-10-100]
TestMassConservation::test_mass_conservation_multi_step[half-10-1000]
TestMassConservation::test_mass_conservation_multi_step[half-100-100]
TestMassConservation::test_mass_conservation_multi_step[half-100-1000]
TestMassConservation::test_mass_conservation_multi_step[random-10-100]
TestMassConservation::test_mass_conservation_multi_step[random-10-1000]
TestMassConservation::test_mass_conservation_multi_step[random-100-100]
TestMassConservation::test_mass_conservation_multi_step[random-100-1000]
TestMassConservation::test_mass_conservation_multi_step_slow
TestMassConservation::test_mass_conservation_large_timestep[1.0-batch]
TestMassConservation::test_mass_conservation_large_timestep[1.0-half]
TestMassConservation::test_mass_conservation_large_timestep[10.0-batch]
TestMassConservation::test_mass_conservation_large_timestep[10.0-half]
TestMassConservation::test_mass_conservation_large_timestep[100.0-batch]
TestMassConservation::test_mass_conservation_large_timestep[100.0-half]
```

Keep the original synthetic Kelvin stress cases for small diameters across gas loadings. Their imposed planar pressure is a numerical fixture. The 1 kg/m³ loading exceeds the vapor concentration permitted by the total pressure at 298 K. Sign checks distinguish simultaneous growth and shrinkage. A total alone can round away the smallest changes.

```text
TestKelvinEffectConservation::test_kelvin_small_particles_evaporation
TestKelvinEffectConservation::test_kelvin_higher_gas_loading_conservation
TestKelvinEffectConservation::test_kelvin_subsaturation_evaporation
TestKelvinEffectConservation::test_kelvin_mixed_supersaturation_subsaturation
TestKelvinEffectConservation::test_kelvin_baseline_loading_mass_change
```

Strengthen the mixed Kelvin case with enough represented particles to resolve gas depletion. At 298 K the imposed 4.5 kPa lies between the Kelvin pressures for the 5 and 7 nm droplets. The planar saturation ratio of 1.43 is a stress condition. Check zero mass and count after retirement and use the represented counts at each endpoint.

```text
TestKelvinEffectConservation::test_kelvin_mixed_transfer_closes_resolved_budget
```

### `particula/dynamics/condensation/tests/staggered_performance_test.py`

Keep the native smoke path, deterministic data and fixture guards. Shapes and same-seed equality detect broken workload generation before timing.

```text
test_staggered_condensation_smoke
test_create_test_system_is_deterministic
test_invalid_num_batches_or_n_particles_raises_value_error
```

Keep separate size reports, mode ratios and simultaneous comparison. The three reports are informational. The ratio and runtime bounds detect gross regressions on the local machine.

```text
test_performance_1k_particles
test_performance_10k_particles
test_performance_100k_particles
test_performance_mode_comparison
test_performance_vs_simultaneous
```

Strengthen the scaling comparison by dividing elapsed time by iteration count. Three repeats at the largest size would otherwise look artificially fast against five at the smaller sizes.

```text
test_performance_scaling_is_linear
```

### `particula/dynamics/condensation/tests/staggered_stability_test.py`

Keep finite mass and variance screens across step, mode and batch count. They catch blowups but a fully evaporated population also has zero variance.

```text
TestStabilityBenchmarks::test_stability_large_time_step[1.0]
TestStabilityBenchmarks::test_stability_large_time_step[10.0]
TestStabilityBenchmarks::test_stability_large_time_step[100.0]
TestStabilityBenchmarks::test_stability_variance_comparison
TestStabilityBenchmarks::test_stability_mode_comparison[half]
TestStabilityBenchmarks::test_stability_mode_comparison[random]
TestStabilityBenchmarks::test_stability_mode_comparison[batch]
TestStabilityBenchmarks::test_stability_batch_count_effect[1]
TestStabilityBenchmarks::test_stability_batch_count_effect[2]
TestStabilityBenchmarks::test_stability_batch_count_effect[5]
TestStabilityBenchmarks::test_stability_batch_count_effect[10]
```

Strengthen zero-duration and empty-population checks by actually calling the strategy. Compare gas values with pre-step copies so a shape-preserving write cannot pass.

```text
TestStabilityBenchmarks::test_stability_zero_time_step_noop
TestStabilityBenchmarks::test_stability_zero_particles_safe
```

## Parcels

### `particula/dynamics/tests/multivapor_parcel_science_test.py`

Keep multivapor trajectory, tendency and hydrostatic balances. Independent sums of gas moles, liquid, signed heat and expansion work expose swapped materials and omitted loading.

```text
test_trajectory_extensive_volume_and_water_partial_pressure
test_tendencies_close_simultaneous_species_and_enthalpy_budgets
test_unpack_preserves_per_vapor_inventory_with_reordered_lanes[cpu]
test_unpack_preserves_per_vapor_inventory_with_reordered_lanes[cuda]
test_hydro_uses_all_gas_moles_and_loaded_air_weight[cpu]
test_hydro_uses_all_gas_moles_and_loaded_air_weight[cuda]
test_accumulate_combines_signed_latent_heat_and_expansion_work[cpu]
test_accumulate_combines_signed_latent_heat_and_expansion_work[cuda]
```

Keep the surface solution, uncertainty and depletion guards. Manufactured thermal balance and boundary perturbations catch cross-vapor errors hidden by net flux.

```text
test_uncertain_fluxes_includes_cross_vapor_heat_error
test_fluxes_recover_common_surface_temperature_solution[cpu]
test_fluxes_recover_common_surface_temperature_solution[cuda]
test_flux_guard_follows_vapor_lanes_and_shared_temperature[cpu]
test_flux_guard_follows_vapor_lanes_and_shared_temperature[cuda]
test_perturb_respects_vapor_depletion_on_the_liquid_boundary[cpu]
test_perturb_respects_vapor_depletion_on_the_liquid_boundary[cuda]
```

Keep the linearization and ROS3 stage solves. Explicit small matrix references isolate the diagonal shift and the sign of a prior increment.

```text
test_linearize_builds_shifted_conservative_exchange_jacobian[cpu]
test_linearize_builds_shifted_conservative_exchange_jacobian[cuda]
test_solve_carries_the_prior_ros3_mass_increment_with_its_sign[cpu]
test_solve_carries_the_prior_ros3_mass_increment_with_its_sign[cuda]
```

### `particula/dynamics/tests/multivapor_parcel_test.py`

Keep run_parcel multivapor limits. No exchange, one active organic, water-only and unsupported layouts separate adiabatic work, latent heat and input ownership.

```text
test_no_exchange_ascent
test_only_organic_exchanges_and_heats
test_water_only_continuum_limit
test_freeze_and_reject_unsupported_layouts
```

### `particula/dynamics/tests/parcel_cluster_test.py`

Keep ParcelCluster geometry, capacity and schedule checks. Face counts, isolated histories and extensive donor budgets expose double transfers, missed contacts and time-grid substitution.

```text
test_regular_and_independent_histories[shape0-3]
test_regular_and_independent_histories[shape1-5]
test_regular_and_independent_histories[shape2-17]
test_regular_and_independent_histories[shape3-12]
test_extensive_transfer_and_capacity[cpu]
test_extensive_transfer_and_capacity[cuda:0]
test_contacts_and_distinct_native_schedules
```

Keep flow and humidity derivatives against numerical perturbations. Passive transport and uptake exercise different dependencies.

```text
test_flow_ad_passive_and_uptake[cpu]
test_flow_ad_passive_and_uptake[cuda:0]
test_cluster_humidity_derivative[cpu]
test_cluster_humidity_derivative[cuda:0]
```

### `particula/dynamics/tests/parcel_motion_test.py`

Strengthen advance_motion with both absolute crossing times from relative velocity. A full and restarted run can agree while recording the wrong second event. Retain capacity and incompatible restart failures.

```text
test_moving_frame_crossing_restart_and_capacity[cpu]
test_moving_frame_crossing_restart_and_capacity[cuda:0]
```

Keep open, depositing, periodic and retaining ledgers. Carried particle records distinguish loss from retained contact after a geometry change.

```text
test_boundary_ledgers[cpu-open]
test_boundary_ledgers[cpu-deposit]
test_boundary_ledgers[cpu-periodic]
test_boundary_ledgers[cpu-retain]
test_boundary_ledgers[cuda:0-open]
test_boundary_ledgers[cuda:0-deposit]
test_boundary_ledgers[cuda:0-periodic]
test_boundary_ledgers[cuda:0-retain]
test_retained_contact_restart_and_separating_geometry[cpu]
test_retained_contact_restart_and_separating_geometry[cuda:0]
```

Strengthen event timing against unit speed and distance to each face. Both corner crossings occur at 0.5 s. Sliding contact starts at 0.25 s and crosses into the adjacent cell at 0.5 s. Event order alone cannot detect a shift in time.

```text
test_corner_crosses_adjacent_faces[cpu]
test_corner_crosses_adjacent_faces[cuda:0]
test_sliding_contact_across_cells[cpu--1.0-retain-0.75-events0]
test_sliding_contact_across_cells[cpu-1.0-retain-1.0-events1]
test_sliding_contact_across_cells[cpu-1.0-open-None-events2]
test_sliding_contact_across_cells[cuda:0--1.0-retain-0.75-events0]
test_sliding_contact_across_cells[cuda:0-1.0-retain-1.0-events1]
test_sliding_contact_across_cells[cuda:0-1.0-open-None-events2]
```

### `particula/dynamics/tests/parcel_replay_test.py`

Keep ParcelTrace unit and identity checks and replay checkpoint cuts. Explicit source sums, water balance and reversed columns expose misplaced pulses, lane swaps and repeated sources on resume.

```text
test_trace_roundtrip_and_units
test_source_pulse_restart_and_species[cpu]
test_source_pulse_restart_and_species[cuda:0]
```

Keep the humidity gradient against two centered differences. A correct forward budget does not check the reverse pass.

```text
test_humidity_sensitivity[cpu]
test_humidity_sensitivity[cuda:0]
```

Strengthen replay with a single right-endpoint impulse. Exponential survival and the two-to-one count split expose premature uptake and equal division across unequal bins on both devices.

```text
test_endpoint_pulse_decays_only_after_arrival[cpu]
test_endpoint_pulse_decays_only_after_arrival[cuda:0]
```

### `particula/dynamics/tests/parcel_rk23_test.py`

Keep adaptive RK23 and ROS3 against the reference trajectory, independent water reconstruction, dry limit and perturbations. Decimal output grids and reverse sensitivities probe separate errors.

```text
test_adaptive_ascent_and_reverse[warp:cpu-ParcelRK23]
test_adaptive_ascent_and_reverse[warp:cpu-ParcelROS3]
test_adaptive_ascent_and_reverse[cuda:0-ParcelRK23]
test_adaptive_ascent_and_reverse[cuda:0-ParcelROS3]
test_passive_dry_parcel_on_decimal_observation_grid[warp:cpu-ParcelRK23]
test_passive_dry_parcel_on_decimal_observation_grid[warp:cpu-ParcelROS3]
test_passive_dry_parcel_on_decimal_observation_grid[cuda:0-ParcelRK23]
test_passive_dry_parcel_on_decimal_observation_grid[cuda:0-ParcelROS3]
test_stationary_moist_parcel_sensitivity[warp:cpu-ParcelRK23]
test_stationary_moist_parcel_sensitivity[warp:cpu-ParcelROS3]
test_stationary_moist_parcel_sensitivity[cuda:0-ParcelRK23]
test_stationary_moist_parcel_sensitivity[cuda:0-ParcelROS3]
```

Keep invalid controls and bounded failures. Trial limits and unsupported solver combinations must reject instead of looping or changing methods.

```text
test_trial_failures_are_bounded[warp:cpu-ParcelRK23]
test_trial_failures_are_bounded[warp:cpu-ParcelROS3]
test_trial_failures_are_bounded[cuda:0-ParcelRK23]
test_trial_failures_are_bounded[cuda:0-ParcelROS3]
test_reject_invalid_controls[invalid0]
test_reject_invalid_controls[invalid1]
test_reject_invalid_controls[invalid2]
test_reject_invalid_controls[invalid3]
test_reject_invalid_controls[invalid4]
test_reject_invalid_controls[invalid5]
test_reject_invalid_controls[invalid6]
test_reference_and_fixed_controls
```

Keep cached versus direct launches, speculative versus serial stepping and the stage equations. Compare histories, controller statistics and derivatives to detect stale slopes or accepted rejected trials.

```text
test_cpu_trial_commands_match_direct_launches
test_batched_trials_keep_the_serial_mesh[warp:cpu]
test_batched_trials_keep_the_serial_mesh[cuda:0]
test_ros3_stage_solve_and_forcing_derivative[warp:cpu]
test_ros3_stage_solve_and_forcing_derivative[cuda:0]
```

### `particula/dynamics/tests/parcel_test.py`

Keep dry potential temperature, extensive dilution, equilibrium and cloud-base checks. Ascent and descent separate activation and evaporation from simple volume change.

```text
test_dry_adiabat_and_dilution[warp:cpu]
test_dry_adiabat_and_dilution[cuda:0]
test_stationary_and_evaporating_parcel[warp:cpu]
test_stationary_and_evaporating_parcel[cuda:0]
test_moist_cloud_base_and_gradient[warp:cpu]
test_moist_cloud_base_and_gradient[cuda:0]
```

Keep initial-state and integration option validation. Malformed arrays and invalid run settings enter through different boundaries.

```text
test_reject_invalid_state[changes0]
test_reject_invalid_state[changes1]
test_reject_invalid_state[changes2]
test_reject_invalid_state[changes3]
test_reject_invalid_state[changes4]
test_reject_invalid_state[changes5]
test_reject_invalid_state[changes6]
test_reject_invalid_state[changes7]
test_reject_invalid_state[changes8]
test_reject_invalid_run[changes0]
test_reject_invalid_run[changes1]
test_reject_invalid_run[changes2]
test_reject_invalid_run[changes3]
test_reject_invalid_run[changes4]
test_reject_invalid_run[changes5]
test_reject_invalid_run[changes6]
```

### `particula/dynamics/tests/parcel_transport_science_test.py`

Keep physical geometry and destination checks. Hand-computed volumes, bounds, contact area and transverse coordinates expose axis swaps and stale checkpoint geometry.

```text
test_geometric_volumes_use_all_three_side_lengths
test_regular_grid_places_anisotropic_cells_in_physical_axes
test_geometry_requires_positive_area_for_a_shared_face
test_rebind_geometry_uses_bounds_at_checkpoint_time
test_negative_periodic_destination_matches_transverse_patch
```

Keep relative settling, tied hits, exchange and frame invariance. Analytic face times and simultaneous inventories detect a missed contact, order dependence or use of absolute velocity.

```text
test_retained_lower_wall_uses_settling_relative_to_rising_mesh
test_advance_to_face_groups_only_earliest_simultaneous_hits
test_cross_faces_swaps_full_cells_without_changing_inventory
test_advance_motion_is_galilean_invariant_from_nonzero_epoch[cpu]
test_advance_motion_is_galilean_invariant_from_nonzero_epoch[cuda:0]
```

### `particula/dynamics/tests/parcel_wind_test.py`

Keep constant and reversing histories against scalar forcing and integrated sinusoidal motion. Water closure, dry pressure and temperature expose spurious work on reversal.

```text
test_constant_history_and_water[cpu]
test_constant_history_and_water[warp:cpu]
test_constant_history_and_water[cuda:0]
test_reversing_wave_uses_vertical_work[cpu]
test_reversing_wave_uses_vertical_work[warp:cpu]
test_reversing_wave_uses_vertical_work[cuda:0]
```

Strengthen the triangular wind pulse between output times. Its area gives displacement. A second run checks liquid and vapor loading with phase exchange disabled. Prescribe a wet radius through equilibrium vapor pressure, then use fixed moist loading and ideal gas expansion for temperature, pressure and volume.

```text
test_short_pulse_between_output_times[cpu]
test_short_pulse_between_output_times[warp:cpu]
test_short_pulse_between_output_times[cuda:0]
```

Keep interpolation, detached knots and support endpoints. Piecewise integrals distinguish rounding at the final knot from genuine extrapolation.

```text
test_tabulated_ownership_and_support
test_decimal_output_endpoint[cpu]
test_decimal_output_endpoint[warp:cpu]
test_decimal_output_endpoint[cuda:0]
```

### `particula/dynamics/tests/statistical_parcel_test.py`

Keep StatisticalParcelHandoff against resolved activation, compressed return and per-vapor budgets. Expansion tests a disabled lane whose concentration changes while kg stay fixed.

```text
test_handoff_activates_and_evaporates_with_resolved_reference
test_compressed_parcel_keeps_evolved_distribution_on_return
test_handoff_multiple_vapors_keep_gas_order_and_separate_budgets
test_disabled_vapor_conserves_its_extensive_gas_mass_during_expansion
```

Keep admission checks on reservoirs, pressure, dtypes and water identity. A valid shape alone cannot establish matching chemistry.

```text
test_handoff_rejects_mismatched_reservoirs_and_nonphysical_dry_pressure
test_reject_raw_gas_schema[partitioning-int]
test_reject_raw_gas_schema[concentration-float32]
test_reject_raw_gas_schema[molar_mass-float32]
test_reject_activity_with_different_water_index
```

Keep both resident CUDA solvers with AIOMFAC against CPU. Wet radius, temperature, returned inventory and clock expose errors in the device handoff.

```text
test_resident_cuda_parcel_handoff_matches_cpu[controls0]
test_resident_cuda_parcel_handoff_matches_cpu[controls1]
```

## Dynamics

### `particula/dynamics/tests/condensation_exports_test.py`

Keep the separate condensation import paths and membership lists. A symbol can be directly importable yet missing from the supported namespace.

```text
test_imports_from_dynamics_namespace
test_imports_from_condensation_subpackage
test_condensation_exports_available_via_par_dynamics
test_condensation_export_memberships
```

### `particula/dynamics/tests/dilution_exports_test.py`

Keep dilution exports and construction. Namespace identity alone cannot show that the public strategy binds to the runnable.

```text
test_dilution_exports_are_supported_public_symbols
test_dilution_exports_construct_supported_runnable
```

### `particula/dynamics/tests/dilution_runnable_test.py`

Keep concrete DilutionStrategy checks. Exponential decay, exact identity at zero, finite extremes and preflight snapshots distinguish rate, step and substep mistakes.

```text
test_dilution_strategy_rejects_invalid_coefficients[None-TypeError-coefficient.*numeric]
test_dilution_strategy_rejects_invalid_coefficients[invalid-TypeError-coefficient.*numeric]
test_dilution_strategy_rejects_invalid_coefficients[coefficient2-TypeError-coefficient.*numeric]
test_dilution_strategy_rejects_invalid_coefficients[-1.0-ValueError-coefficient.*nonnegative]
test_dilution_strategy_rejects_invalid_coefficients[nan-ValueError-coefficient.*finite]
test_dilution_strategy_rejects_invalid_coefficients[inf-ValueError-coefficient.*finite]
test_dilution_strategy_rejects_invalid_coefficients[coefficient6-ValueError-coefficient.*scalar]
test_dilution_strategy_rejects_invalid_coefficients[True-TypeError-coefficient.*boolean]
test_dilution_strategy_rejects_invalid_coefficients[False-TypeError-coefficient.*boolean]
test_dilution_strategy_rejects_invalid_coefficients[coefficient9-TypeError-coefficient.*boolean]
test_dilution_strategy_rejects_invalid_coefficients[coefficient10-TypeError-coefficient.*boolean]
test_dilution_strategy_retains_valid_coefficients[0.0]
test_dilution_strategy_retains_valid_coefficients[0.25]
test_dilution_strategy_retains_valid_coefficients[0.5]
test_dilution_strategy_retains_valid_coefficients[coefficient3]
test_dilution_strategy_rate_and_step_follow_primitive_contract
test_dilution_strategy_step_propagates_validation_without_mutation[None-TypeError-time_step.*numeric]
test_dilution_strategy_step_propagates_validation_without_mutation[invalid-TypeError-time_step.*numeric]
test_dilution_strategy_step_propagates_validation_without_mutation[-1.0-ValueError-time_step.*nonnegative]
test_dilution_strategy_step_propagates_validation_without_mutation[nan-ValueError-time_step.*finite]
test_dilution_strategy_step_propagates_validation_without_mutation[inf-ValueError-time_step.*finite]
test_dilution_strategy_step_propagates_validation_without_mutation[time_step5-ValueError-time_step.*scalar]
test_dilution_strategy_step_propagates_validation_without_mutation[True-TypeError-time_step.*boolean]
test_dilution_strategy_step_propagates_validation_without_mutation[False-TypeError-time_step.*boolean]
test_dilution_strategy_step_propagates_validation_without_mutation[time_step8-TypeError-time_step.*boolean]
test_dilution_strategy_step_propagates_validation_without_mutation[time_step9-TypeError-time_step.*boolean]
test_dilution_execute_substeps_matches_exact_decay[1]
test_dilution_execute_substeps_matches_exact_decay[2]
test_dilution_execute_substeps_matches_exact_decay[sub_steps2]
test_concrete_dilution_executes_equal_native_substeps
test_dilution_execute_no_ops_are_exact[0.0-2.0]
test_dilution_execute_no_ops_are_exact[0.5-0.0]
test_concrete_dilution_preflights_before_first_substep[0.0]
test_concrete_dilution_preflights_before_first_substep[2.0]
test_dilution_execute_large_finite_decay_remains_physical[1e+100-1e+100]
test_dilution_execute_large_finite_decay_remains_physical[1e+300-2.0]
```

Keep protocol delegation and sequence order. Call logs, invalid durations and replacement returns detect early dispatch and accidental adoption of a foreign state.

```text
test_dilution_delegates_rate_and_equal_substeps
test_dilution_rejects_invalid_substeps_before_delegation[0]
test_dilution_rejects_invalid_substeps_before_delegation[-1]
test_dilution_rejects_invalid_substeps_before_delegation[True]
test_dilution_rejects_invalid_substeps_before_delegation[False]
test_dilution_rejects_invalid_substeps_before_delegation[1.0]
test_dilution_rejects_invalid_substeps_before_delegation[two]
test_dilution_rejects_invalid_substeps_before_delegation[None]
test_dilution_rejects_invalid_duration_before_delegation[None-TypeError-time_step.*numeric]
test_dilution_rejects_invalid_duration_before_delegation[invalid-TypeError-time_step.*numeric]
test_dilution_rejects_invalid_duration_before_delegation[-1.0-ValueError-time_step.*nonnegative]
test_dilution_rejects_invalid_duration_before_delegation[nan-ValueError-time_step.*finite]
test_dilution_rejects_invalid_duration_before_delegation[inf-ValueError-time_step.*finite]
test_dilution_rejects_invalid_duration_before_delegation[time_step5-ValueError-time_step.*scalar]
test_concrete_dilution_execute_rejects_boolean_duration_without_mutation[True]
test_concrete_dilution_execute_rejects_boolean_duration_without_mutation[False]
test_concrete_dilution_execute_rejects_boolean_duration_without_mutation[time_step2]
test_concrete_dilution_execute_rejects_boolean_duration_without_mutation[time_step3]
test_dilution_ignores_nonconforming_strategy_return_value
test_dilution_composes_in_runnable_sequence_order
```

### `particula/dynamics/tests/dilution_test.py`

Keep dilution equations against flow over volume, signed rate and exponential survival. Broadcasting, unsigned inputs, extreme finite values and zero-dimensional returns exercise distinct numerical paths.

```text
test_volume_dilution_coefficient_equation_and_broadcasting[10.0-2.0]
test_volume_dilution_coefficient_equation_and_broadcasting[volume1-flow_rate1]
test_volume_dilution_coefficient_equation_and_broadcasting[volume2-flow_rate2]
test_dilution_rate_equation_and_broadcasting[0.5-10.0]
test_dilution_rate_equation_and_broadcasting[coefficient1-concentration1]
test_dilution_rate_equation_and_broadcasting[coefficient2-concentration2]
test_dilution_step_equation_and_broadcasting[0.5-10.0-2.0]
test_dilution_step_equation_and_broadcasting[coefficient1-concentration1-2.0]
test_dilution_step_equation_and_broadcasting[coefficient2-concentration2-time_step2]
test_dilution_step_extreme_finite_decay_is_warning_clean
test_dilution_helpers_preserve_zero_dimensional_array_results[get_volume_dilution_coefficient-arguments0-expected0]
test_dilution_helpers_preserve_zero_dimensional_array_results[get_dilution_rate-arguments1-expected1]
test_dilution_helpers_preserve_zero_dimensional_array_results[get_dilution_step-arguments2-expected2]
test_dilution_rate_uint64_inputs_do_not_wrap_positive
test_dilution_helpers_reject_overflowed_results_warning_cleanly[get_volume_dilution_coefficient-arguments0-dilution coefficient]
test_dilution_helpers_reject_overflowed_results_warning_cleanly[get_dilution_rate-arguments1-dilution rate]
test_dilution_step_uint64_inputs_decay_without_overflow
test_dilution_no_ops_are_exact[get_volume_dilution_coefficient-arguments0-expected0]
test_dilution_no_ops_are_exact[get_dilution_rate-arguments1-expected1]
test_dilution_no_ops_are_exact[get_dilution_step-arguments2-expected2]
test_dilution_no_ops_are_exact[get_dilution_step-arguments3-expected3]
```

Keep helper input and API boundaries. Full-array validation, incompatible shapes and snapshots expose silent coercion or mutation on success and failure.

```text
test_dilution_helpers_reject_invalid_numeric_domains[get_volume_dilution_coefficient-arguments0-must be positive]
test_dilution_helpers_reject_invalid_numeric_domains[get_volume_dilution_coefficient-arguments1-must be positive]
test_dilution_helpers_reject_invalid_numeric_domains[get_volume_dilution_coefficient-arguments2-must be finite]
test_dilution_helpers_reject_invalid_numeric_domains[get_volume_dilution_coefficient-arguments3-must be finite]
test_dilution_helpers_reject_invalid_numeric_domains[get_volume_dilution_coefficient-arguments4-must be nonnegative]
test_dilution_helpers_reject_invalid_numeric_domains[get_volume_dilution_coefficient-arguments5-must be finite]
test_dilution_helpers_reject_invalid_numeric_domains[get_volume_dilution_coefficient-arguments6-must be finite]
test_dilution_helpers_reject_invalid_numeric_domains[get_dilution_rate-arguments7-must be nonnegative]
test_dilution_helpers_reject_invalid_numeric_domains[get_dilution_rate-arguments8-must be finite]
test_dilution_helpers_reject_invalid_numeric_domains[get_dilution_rate-arguments9-must be finite]
test_dilution_helpers_reject_invalid_numeric_domains[get_dilution_rate-arguments10-must be nonnegative]
test_dilution_helpers_reject_invalid_numeric_domains[get_dilution_rate-arguments11-must be finite]
test_dilution_helpers_reject_invalid_numeric_domains[get_dilution_rate-arguments12-must be finite]
test_dilution_helpers_reject_invalid_numeric_domains[get_dilution_step-arguments13-must be nonnegative]
test_dilution_helpers_reject_invalid_numeric_domains[get_dilution_step-arguments14-must be finite]
test_dilution_helpers_reject_invalid_numeric_domains[get_dilution_step-arguments15-must be finite]
test_dilution_helpers_reject_invalid_numeric_domains[get_dilution_step-arguments16-must be nonnegative]
test_dilution_helpers_reject_invalid_numeric_domains[get_dilution_step-arguments17-must be finite]
test_dilution_helpers_reject_invalid_numeric_domains[get_dilution_step-arguments18-must be finite]
test_dilution_helpers_reject_invalid_numeric_domains[get_dilution_step-arguments19-must be nonnegative]
test_dilution_helpers_reject_invalid_numeric_domains[get_dilution_step-arguments20-must be finite]
test_dilution_helpers_reject_invalid_numeric_domains[get_dilution_step-arguments21-must be finite]
test_dilution_helpers_validate_every_array_element[get_volume_dilution_coefficient-arguments0]
test_dilution_helpers_validate_every_array_element[get_volume_dilution_coefficient-arguments1]
test_dilution_helpers_validate_every_array_element[get_dilution_rate-arguments2]
test_dilution_helpers_validate_every_array_element[get_dilution_rate-arguments3]
test_dilution_helpers_validate_every_array_element[get_dilution_step-arguments4]
test_dilution_helpers_validate_every_array_element[get_dilution_step-arguments5]
test_dilution_helpers_validate_every_array_element[get_dilution_step-arguments6]
test_dilution_helpers_reject_none[get_volume_dilution_coefficient-arguments0-volume]
test_dilution_helpers_reject_none[get_volume_dilution_coefficient-arguments1-input_flow_rate]
test_dilution_helpers_reject_none[get_dilution_rate-arguments2-coefficient]
test_dilution_helpers_reject_none[get_dilution_rate-arguments3-concentration]
test_dilution_helpers_reject_none[get_dilution_step-arguments4-coefficient]
test_dilution_helpers_reject_none[get_dilution_step-arguments5-concentration]
test_dilution_helpers_reject_none[get_dilution_step-arguments6-time_step]
test_dilution_helpers_reject_unsupported_values[get_volume_dilution_coefficient-arguments0]
test_dilution_helpers_reject_unsupported_values[get_dilution_rate-arguments1]
test_dilution_helpers_reject_unsupported_values[get_dilution_step-arguments2]
test_dilution_helpers_preflight_incompatible_shapes[get_volume_dilution_coefficient-arguments0]
test_dilution_helpers_preflight_incompatible_shapes[get_dilution_rate-arguments1]
test_dilution_helpers_preflight_incompatible_shapes[get_dilution_step-arguments2]
test_dilution_helpers_do_not_mutate_successful_inputs[get_volume_dilution_coefficient-arguments0]
test_dilution_helpers_do_not_mutate_successful_inputs[get_dilution_rate-arguments1]
test_dilution_helpers_do_not_mutate_successful_inputs[get_dilution_step-arguments2]
test_dilution_helpers_do_not_mutate_failed_inputs
test_dilution_package_surface_remains_limited_to_existing_helpers
```

Keep dilute_aerosol storage and no-op checks. Physical concentration, raw population, metadata and setter spies distinguish scaling the wrong field from writing unchanged values.

```text
test_dilute_aerosol_updates_physical_particle_and_gas_concentrations
test_dilute_aerosol_supports_speciated_particle_representation
test_dilute_aerosol_preserves_container_metadata_and_particle_state
test_dilute_aerosol_zero_coefficient_or_duration_is_exact_no_op[0.0-1.0]
test_dilute_aerosol_zero_coefficient_or_duration_is_exact_no_op[1.0-0.0]
test_dilute_aerosol_no_op_does_not_call_concentration_setters[0.0-1.0]
test_dilute_aerosol_no_op_does_not_call_concentration_setters[1.0-0.0]
test_dilute_aerosol_zero_source_is_an_exact_no_op
test_dilute_aerosol_accepts_zero_dimensional_scalars_and_underflows
test_dilute_aerosol_preserves_subnormal_particle_storage
test_dilute_aerosol_zero_dimensional_scalars_apply_normal_decay
```

Keep preflight and rollback. Invalid scalars, volumes, backing arrays, candidate shapes, non-native inputs and injected write failures must preserve the corresponding entry state.

```text
test_dilute_aerosol_rejects_invalid_scalars_without_mutation[None-1.0-TypeError-coefficient.*numeric]
test_dilute_aerosol_rejects_invalid_scalars_without_mutation[1.0-None-TypeError-time_step.*numeric]
test_dilute_aerosol_rejects_invalid_scalars_without_mutation[invalid-1.0-TypeError-coefficient.*numeric]
test_dilute_aerosol_rejects_invalid_scalars_without_mutation[1.0-time_step3-TypeError-time_step.*numeric]
test_dilute_aerosol_rejects_invalid_scalars_without_mutation[-1.0-1.0-ValueError-coefficient.*nonnegative]
test_dilute_aerosol_rejects_invalid_scalars_without_mutation[1.0--1.0-ValueError-time_step.*nonnegative]
test_dilute_aerosol_rejects_invalid_scalars_without_mutation[nan-1.0-ValueError-coefficient.*finite]
test_dilute_aerosol_rejects_invalid_scalars_without_mutation[1.0-nan-ValueError-time_step.*finite]
test_dilute_aerosol_rejects_invalid_scalars_without_mutation[inf-1.0-ValueError-coefficient.*finite]
test_dilute_aerosol_rejects_invalid_scalars_without_mutation[1.0-inf-ValueError-time_step.*finite]
test_dilute_aerosol_rejects_invalid_scalars_without_mutation[coefficient10-1.0-ValueError-coefficient.*scalar]
test_dilute_aerosol_rejects_invalid_scalars_without_mutation[1.0-time_step11-ValueError-time_step.*scalar]
test_dilute_aerosol_rejects_invalid_scalars_without_mutation[True-1.0-TypeError-coefficient.*boolean]
test_dilute_aerosol_rejects_invalid_scalars_without_mutation[False-1.0-TypeError-coefficient.*boolean]
test_dilute_aerosol_rejects_invalid_scalars_without_mutation[coefficient14-1.0-TypeError-coefficient.*boolean]
test_dilute_aerosol_rejects_invalid_scalars_without_mutation[coefficient15-1.0-TypeError-coefficient.*boolean]
test_dilute_aerosol_rejects_invalid_scalars_without_mutation[1.0-True-TypeError-time_step.*boolean]
test_dilute_aerosol_rejects_invalid_scalars_without_mutation[1.0-False-TypeError-time_step.*boolean]
test_dilute_aerosol_rejects_invalid_scalars_without_mutation[1.0-time_step18-TypeError-time_step.*boolean]
test_dilute_aerosol_rejects_invalid_scalars_without_mutation[1.0-time_step19-TypeError-time_step.*boolean]
test_dilute_aerosol_rejects_complex_coefficient_warning_cleanly[(0.5+0.25j)0]
test_dilute_aerosol_rejects_complex_coefficient_warning_cleanly[(0.5+0.25j)1]
test_dilute_aerosol_rejects_multi_box_particles_before_mutation
test_dilute_aerosol_invalid_source_preflight_is_atomic[particle]
test_dilute_aerosol_invalid_source_preflight_is_atomic[partitioning]
test_dilute_aerosol_invalid_source_preflight_is_atomic[gas_only]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.5-0.0--1.0-particle]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.5-0.0--1.0-partitioning]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.5-0.0--1.0-gas_only]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.5-0.0-nan-particle]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.5-0.0-nan-partitioning]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.5-0.0-nan-gas_only]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.5-0.0-inf-particle]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.5-0.0-inf-partitioning]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.5-0.0-inf-gas_only]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.5-0.0-invalid-particle]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.5-0.0-invalid-partitioning]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.5-0.0-invalid-gas_only]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.0-1.0--1.0-particle]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.0-1.0--1.0-partitioning]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.0-1.0--1.0-gas_only]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.0-1.0-nan-particle]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.0-1.0-nan-partitioning]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.0-1.0-nan-gas_only]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.0-1.0-inf-particle]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.0-1.0-inf-partitioning]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.0-1.0-inf-gas_only]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.0-1.0-invalid-particle]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.0-1.0-invalid-partitioning]
test_dilute_aerosol_rejects_invalid_sources_before_writes[0.0-1.0-invalid-gas_only]
test_dilute_aerosol_rejects_candidate_shape_before_writes[0-candidate0]
test_dilute_aerosol_rejects_candidate_shape_before_writes[1-1.0]
test_dilute_aerosol_invalid_volume_preflight_is_atomic[volume0]
test_dilute_aerosol_invalid_volume_preflight_is_atomic[volume1]
test_dilute_aerosol_invalid_volume_preflight_is_atomic[volume2]
test_dilute_aerosol_invalid_volume_preflight_is_atomic[volume3]
test_dilute_aerosol_invalid_volume_preflight_is_atomic[volume4]
test_dilute_aerosol_rejects_invalid_particle_storage_before_writes[storage0]
test_dilute_aerosol_rejects_invalid_particle_storage_before_writes[storage1]
test_dilute_aerosol_invalid_backing_storage_has_no_setter_writes[storage0]
test_dilute_aerosol_invalid_backing_storage_has_no_setter_writes[storage1]
test_dilute_aerosol_restores_failed_native_writes[False-0]
test_dilute_aerosol_restores_failed_native_writes[False-1]
test_dilute_aerosol_restores_failed_native_writes[True-0]
test_dilute_aerosol_restores_failed_native_writes[True-1]
test_dilution_rejects_non_native_aggregate_before_access[primitive]
test_dilution_rejects_non_native_aggregate_before_access[rate]
test_dilution_rejects_non_native_aggregate_before_access[step]
test_dilution_rejects_non_native_aggregate_before_access[execute]
```

### `particula/dynamics/tests/multibox_runnable_test.py`

Keep independent box executions and explicit component budgets. Distribution, process, collision mechanism and wall geometry choose different physical kernels and writer sets.

```text
test_binned_boxes_match_direct_single_box_physics[condensation-discrete]
test_binned_boxes_match_direct_single_box_physics[condensation-continuous_pdf]
test_binned_boxes_match_direct_single_box_physics[coagulation-discrete]
test_binned_boxes_match_direct_single_box_physics[coagulation-continuous_pdf]
test_binned_boxes_match_direct_single_box_physics[wall-discrete]
test_binned_boxes_match_direct_single_box_physics[wall-continuous_pdf]
test_binned_boxes_match_direct_single_box_physics[dilution-discrete]
test_binned_boxes_match_direct_single_box_physics[dilution-continuous_pdf]
test_condensation_variants_conserve_each_box[CondensationIsothermalStaggered]
test_condensation_variants_conserve_each_box[CondensationLatentHeat]
test_batch_matches_single_boxes_and_preserves_identity[condensation]
test_batch_matches_single_boxes_and_preserves_identity[coagulation]
test_batch_matches_single_boxes_and_preserves_identity[wall]
test_batch_matches_single_boxes_and_preserves_identity[dilution]
test_batch_matches_single_boxes_and_preserves_identity[nucleation]
test_all_coagulation_mechanisms_match_independent_boxes[brownian-discrete]
test_all_coagulation_mechanisms_match_independent_boxes[brownian-continuous_pdf]
test_all_coagulation_mechanisms_match_independent_boxes[brownian-particle_resolved]
test_all_coagulation_mechanisms_match_independent_boxes[sedimentation-discrete]
test_all_coagulation_mechanisms_match_independent_boxes[sedimentation-continuous_pdf]
test_all_coagulation_mechanisms_match_independent_boxes[sedimentation-particle_resolved]
test_all_coagulation_mechanisms_match_independent_boxes[shear-discrete]
test_all_coagulation_mechanisms_match_independent_boxes[shear-continuous_pdf]
test_all_coagulation_mechanisms_match_independent_boxes[shear-particle_resolved]
test_all_coagulation_mechanisms_match_independent_boxes[dns-discrete]
test_all_coagulation_mechanisms_match_independent_boxes[dns-continuous_pdf]
test_all_coagulation_mechanisms_match_independent_boxes[dns-particle_resolved]
test_all_coagulation_mechanisms_match_independent_boxes[hard-discrete]
test_all_coagulation_mechanisms_match_independent_boxes[hard-continuous_pdf]
test_all_coagulation_mechanisms_match_independent_boxes[hard-particle_resolved]
test_all_coagulation_mechanisms_match_independent_boxes[dyachkov-discrete]
test_all_coagulation_mechanisms_match_independent_boxes[dyachkov-continuous_pdf]
test_all_coagulation_mechanisms_match_independent_boxes[dyachkov-particle_resolved]
test_all_coagulation_mechanisms_match_independent_boxes[gatti-discrete]
test_all_coagulation_mechanisms_match_independent_boxes[gatti-continuous_pdf]
test_all_coagulation_mechanisms_match_independent_boxes[gatti-particle_resolved]
test_all_coagulation_mechanisms_match_independent_boxes[gopal-discrete]
test_all_coagulation_mechanisms_match_independent_boxes[gopal-continuous_pdf]
test_all_coagulation_mechanisms_match_independent_boxes[gopal-particle_resolved]
test_all_coagulation_mechanisms_match_independent_boxes[chahl-discrete]
test_all_coagulation_mechanisms_match_independent_boxes[chahl-continuous_pdf]
test_all_coagulation_mechanisms_match_independent_boxes[chahl-particle_resolved]
test_all_coagulation_mechanisms_match_independent_boxes[combined-discrete]
test_all_coagulation_mechanisms_match_independent_boxes[combined-continuous_pdf]
test_all_coagulation_mechanisms_match_independent_boxes[combined-particle_resolved]
test_wall_geometries_match_independent_boxes[rectangular-discrete]
test_wall_geometries_match_independent_boxes[rectangular-continuous_pdf]
test_wall_geometries_match_independent_boxes[rectangular-particle_resolved]
test_wall_geometries_match_independent_boxes[cylindrical-discrete]
test_wall_geometries_match_independent_boxes[cylindrical-continuous_pdf]
test_wall_geometries_match_independent_boxes[cylindrical-particle_resolved]
test_wall_geometries_match_independent_boxes[charged_spherical-discrete]
test_wall_geometries_match_independent_boxes[charged_spherical-continuous_pdf]
test_wall_geometries_match_independent_boxes[charged_spherical-particle_resolved]
test_wall_geometries_match_independent_boxes[charged_rectangular-discrete]
test_wall_geometries_match_independent_boxes[charged_rectangular-continuous_pdf]
test_wall_geometries_match_independent_boxes[charged_rectangular-particle_resolved]
```

Keep stream and capacity transactions. Reordering, a rejected late box and zero work must preserve each box's random continuation and inventory.

```text
test_failed_later_wall_box_does_not_advance_data_or_streams
test_wall_streams_follow_box_identity_across_reordering
test_zero_work_preserves_random_continuation[True-coagulation]
test_zero_work_preserves_random_continuation[True-wall]
test_zero_work_preserves_random_continuation[False-coagulation]
test_zero_work_preserves_random_continuation[False-wall]
test_late_nucleation_capacity_failure_preserves_every_box
```

Keep schema, read-only and precision boundaries. Raw replacements must fail before staging while valid protected inputs remain usable.

```text
test_invalid_raw_gas_schema_rejects_before_staging[concentration-float32-rate-condensation]
test_invalid_raw_gas_schema_rejects_before_staging[concentration-float32-rate-nucleation]
test_invalid_raw_gas_schema_rejects_before_staging[concentration-float32-execute-condensation]
test_invalid_raw_gas_schema_rejects_before_staging[concentration-float32-execute-nucleation]
test_invalid_raw_gas_schema_rejects_before_staging[concentration-int64-rate-condensation]
test_invalid_raw_gas_schema_rejects_before_staging[concentration-int64-rate-nucleation]
test_invalid_raw_gas_schema_rejects_before_staging[concentration-int64-execute-condensation]
test_invalid_raw_gas_schema_rejects_before_staging[concentration-int64-execute-nucleation]
test_invalid_raw_gas_schema_rejects_before_staging[partitioning-int64-rate-condensation]
test_invalid_raw_gas_schema_rejects_before_staging[partitioning-int64-rate-nucleation]
test_invalid_raw_gas_schema_rejects_before_staging[partitioning-int64-execute-condensation]
test_invalid_raw_gas_schema_rejects_before_staging[partitioning-int64-execute-nucleation]
test_invalid_raw_gas_schema_rejects_before_staging[molar_mass-object-rate-condensation]
test_invalid_raw_gas_schema_rejects_before_staging[molar_mass-object-rate-nucleation]
test_invalid_raw_gas_schema_rejects_before_staging[molar_mass-object-execute-condensation]
test_invalid_raw_gas_schema_rejects_before_staging[molar_mass-object-execute-nucleation]
test_binned_condensation_accepts_readonly_protected_inputs[False-discrete]
test_binned_condensation_accepts_readonly_protected_inputs[False-continuous_pdf]
test_binned_condensation_accepts_readonly_protected_inputs[True-discrete]
test_binned_condensation_accepts_readonly_protected_inputs[True-continuous_pdf]
test_gas_precision_requirements_remain_process_specific
```

Strengthen dilution dispatch with asymmetric counts and volumes, an invalid second box and analytic four-substep decay. Repeated first-box rates pass shape checks alone.

```text
test_dilution_uses_local_density_and_rejects_bad_second_box
```

### `particula/dynamics/tests/native_dilution_test.py`

Keep native dilution across masks, representations and zero work. Compare rates with local number density and decay all gases independently of partitioning.

```text
test_native_all_gas_decay_and_measure_correct_rate[mask0-discrete-1.0]
test_native_all_gas_decay_and_measure_correct_rate[mask0-continuous_pdf-1.0]
test_native_all_gas_decay_and_measure_correct_rate[mask0-particle_resolved-0.25]
test_native_all_gas_decay_and_measure_correct_rate[mask0-particle_resolved-1.0]
test_native_all_gas_decay_and_measure_correct_rate[mask0-particle_resolved-4.0]
test_native_all_gas_decay_and_measure_correct_rate[mask1-discrete-1.0]
test_native_all_gas_decay_and_measure_correct_rate[mask1-continuous_pdf-1.0]
test_native_all_gas_decay_and_measure_correct_rate[mask1-particle_resolved-0.25]
test_native_all_gas_decay_and_measure_correct_rate[mask1-particle_resolved-1.0]
test_native_all_gas_decay_and_measure_correct_rate[mask1-particle_resolved-4.0]
test_native_all_gas_decay_and_measure_correct_rate[mask2-discrete-1.0]
test_native_all_gas_decay_and_measure_correct_rate[mask2-continuous_pdf-1.0]
test_native_all_gas_decay_and_measure_correct_rate[mask2-particle_resolved-0.25]
test_native_all_gas_decay_and_measure_correct_rate[mask2-particle_resolved-1.0]
test_native_all_gas_decay_and_measure_correct_rate[mask2-particle_resolved-4.0]
test_native_rejections_leave_every_array_unchanged[0.0-nan_gas]
test_native_rejections_leave_every_array_unchanged[0.0-nan_counts]
test_native_rejections_leave_every_array_unchanged[0.0-volume]
test_native_rejections_leave_every_array_unchanged[0.0-readonly]
test_native_rejections_leave_every_array_unchanged[0.0-alias]
test_native_rejections_leave_every_array_unchanged[2.0-nan_gas]
test_native_rejections_leave_every_array_unchanged[2.0-nan_counts]
test_native_rejections_leave_every_array_unchanged[2.0-volume]
test_native_rejections_leave_every_array_unchanged[2.0-readonly]
test_native_rejections_leave_every_array_unchanged[2.0-alias]
```

Keep injected writer, rollback and candidate failures. Call order and exception chaining distinguish a prior committed substep from partial publication of the failing one.

```text
test_failed_later_substep_restores_its_entry_and_keeps_prior_commit
test_rollback_failure_chains_original_error
test_invalid_candidate_rejects_before_any_writer
```

### `particula/dynamics/tests/native_runnable_test.py`

Keep native process sequencing against mapped species balances, current environment, density rates and slot reuse. Order and object identity matter across different process owners.

```text
test_real_condensation_substeps_close_each_species_and_retain_objects[0.25]
test_real_condensation_substeps_close_each_species_and_retain_objects[1.0]
test_real_condensation_substeps_close_each_species_and_retain_objects[4.0]
test_full_cycle_order_and_current_environment_replacement
test_density_coagulation_rate_keeps_measure_and_does_not_mutate[discrete]
test_density_coagulation_rate_keeps_measure_and_does_not_mutate[continuous_pdf]
test_wall_loss_retirement_makes_slots_reusable
```

Keep pre-dispatch failures and replacement checks. Invalid substeps, foreign state, invalid environment and returned containers test different ownership boundaries.

```text
test_invalid_substeps_reject_before_dispatch[0-MassCondensation]
test_invalid_substeps_reject_before_dispatch[0-Coagulation]
test_invalid_substeps_reject_before_dispatch[0-WallLoss]
test_invalid_substeps_reject_before_dispatch[-1-MassCondensation]
test_invalid_substeps_reject_before_dispatch[-1-Coagulation]
test_invalid_substeps_reject_before_dispatch[-1-WallLoss]
test_invalid_substeps_reject_before_dispatch[True-MassCondensation]
test_invalid_substeps_reject_before_dispatch[True-Coagulation]
test_invalid_substeps_reject_before_dispatch[True-WallLoss]
test_invalid_substeps_reject_before_dispatch[1.5-MassCondensation]
test_invalid_substeps_reject_before_dispatch[1.5-Coagulation]
test_invalid_substeps_reject_before_dispatch[1.5-WallLoss]
test_current_invalid_environment_rejects_before_dispatch[MassCondensation]
test_current_invalid_environment_rejects_before_dispatch[Coagulation]
test_current_invalid_environment_rejects_before_dispatch[WallLoss]
test_process_rejects_non_native_aggregate[None-rate-Coagulation]
test_process_rejects_non_native_aggregate[None-rate-MassCondensation]
test_process_rejects_non_native_aggregate[None-execute-Coagulation]
test_process_rejects_non_native_aggregate[None-execute-MassCondensation]
test_process_rejects_non_native_aggregate[candidate1-rate-Coagulation]
test_process_rejects_non_native_aggregate[candidate1-rate-MassCondensation]
test_process_rejects_non_native_aggregate[candidate1-execute-Coagulation]
test_process_rejects_non_native_aggregate[candidate1-execute-MassCondensation]
test_process_rejects_non_native_aggregate[candidate2-rate-Coagulation]
test_process_rejects_non_native_aggregate[candidate2-rate-MassCondensation]
test_process_rejects_non_native_aggregate[candidate2-execute-Coagulation]
test_process_rejects_non_native_aggregate[candidate2-execute-MassCondensation]
test_coagulation_rejects_replacement_particle_result
test_condensation_rejects_replacement_container_result[particle]
test_condensation_rejects_replacement_container_result[gas]
```

### `particula/dynamics/tests/optical_heating_kernels_test.py`

Keep local Warp thermal, saturation, power, root and optical configuration checks. Fourth powers, capped water and prescribed band inputs distinguish unit errors from the solver itself.

```text
test_thermal_emission_scales_as_absolute_temperature_to_fourth[cpu]
test_thermal_emission_scales_as_absolute_temperature_to_fourth[cuda:0]
test_evaporation_stops_at_saturation_and_cannot_exceed_inventory[cpu]
test_evaporation_stops_at_saturation_and_cannot_exceed_inventory[cuda:0]
test_absorbed_power_uses_band_absorption_and_local_particle[cpu]
test_absorbed_power_uses_band_absorption_and_local_particle[cuda:0]
test_temperature_root_has_sensible_only_increment_and_domain[cpu]
test_temperature_root_has_sensible_only_increment_and_domain[cuda:0]
test_optical_config_retains_spectral_absorption_index
```

Keep particle, box and publication stages. Spherical conductance, signed volume-weighted sums and mapped water conservation isolate reductions from local temperature calculations.

```text
test_particle_stage_uses_spherical_conductance[cpu]
test_particle_stage_uses_spherical_conductance[cuda:0]
test_box_stage_adds_volume_weighted_signed_energy[cpu]
test_box_stage_adds_volume_weighted_signed_energy[cuda:0]
test_publish_preserves_total_water_in_mapped_lanes[cpu]
test_publish_preserves_total_water_in_mapped_lanes[cuda:0]
```

### `particula/dynamics/tests/optical_heating_test.py`

Keep heating admission, dark control and failed solves. Unsupported storage, emissivity domain and pre/post snapshots probe registration and publication separately.

```text
test_discrete_heating_rejects_before_registering_fields
test_dark_control_and_failed_temperature_step
test_resident_failed_batch_does_not_publish[cpu-1-90000.0-102]
test_resident_failed_batch_does_not_publish[cpu-512-1000000000000.0-103]
test_resident_failed_batch_does_not_publish[cuda:0-1-90000.0-102]
test_resident_failed_batch_does_not_publish[cuda:0-512-1000000000000.0-103]
test_passive_grey_emissivity_bounds
```

Strengthen the independent temperature root with all named energy components in J/m³. A conduction and radiation swap preserves the total. Optical absorption still uses the package Mie function.

```text
test_energy_water_and_temperature_match_independent_roots
```

Keep resident feedback, a warmer radiative bath and represented-volume invariance. Check CPU history, restart and limiting signs to distinguish stale optical state from a density error.

```text
test_resident_optics_follow_mass_and_temperature[cpu]
test_resident_optics_follow_mass_and_temperature[cuda:0]
test_radiation_warms_dry_spheres_below_the_radiative_bath
test_optical_heating_is_invariant_to_represented_volume
```

Strengthen CPU heating across boxes. Invalid temperature in the second box must preserve all arrays. Compare both boxes with separate runs for mass, vapor and all heat channels. Identical illumination gives inverse-volume absorbed energy density while only the first box releases vapor.

```text
test_heating_keeps_box_ledgers_separate_and_rejects_bad_temperature
```

### `particula/dynamics/tests/statistical_loss_test.py`

Keep statistical sinks against resolved member coefficients and separate mass, gas, number and charge budgets. Geometry, chemical fits and coupled deposition exercise different losses.

```text
test_dilution_exact_gas_particle_and_restart_shape
test_statistical_walls_against_resolved_member_coefficients[strategy0]
test_statistical_walls_against_resolved_member_coefficients[strategy1]
test_statistical_walls_against_resolved_member_coefficients[strategy2]
test_statistical_walls_against_resolved_member_coefficients[strategy3]
test_statistical_walls_against_resolved_member_coefficients[strategy4]
test_statistical_walls_against_resolved_member_coefficients[strategy5]
test_statistical_walls_against_resolved_member_coefficients[strategy6]
test_statistical_walls_against_resolved_member_coefficients[strategy7]
test_statistical_walls_against_resolved_member_coefficients[strategy8]
test_fitted_chemistry_spectrum_survives_source_and_uniform_loss[native-emission]
test_fitted_chemistry_spectrum_survives_source_and_uniform_loss[native-dilution]
test_fitted_chemistry_spectrum_survives_source_and_uniform_loss[cpu-emission]
test_fitted_chemistry_spectrum_survives_source_and_uniform_loss[cpu-dilution]
test_fitted_chemistry_spectrum_survives_source_and_uniform_loss[cuda:0-emission]
test_fitted_chemistry_spectrum_survives_source_and_uniform_loss[cuda:0-dilution]
test_coupled_fixed_size_survival_and_deposited_inventories
```

Keep binomial moments and counter, repeated refits, tiny survivors and rejected workloads. Sampling statistics, integral counts and rollback are different guarantees.

```text
test_binomial_mean_and_variance_and_counter
test_fractional_binomial_rejection_rolls_back_all_boxes_and_gas
test_integral_survival_stays_integral_after_repeated_refits
test_tiny_representable_survivors_retain_their_flank[1e+100-750]
test_tiny_representable_survivors_retain_their_flank[1e+100-740]
test_tiny_representable_survivors_retain_their_flank[1-706]
test_binomial_cost_limit_is_atomic
test_expected_loss_rejects_subnormal_particles_before_mutation[708.0]
test_expected_loss_rejects_subnormal_particles_before_mutation[744.0]
test_expected_loss_rejects_subnormal_particles_before_mutation[745.0]
```

## Direct condensation kernels

### `particula/gpu/kernels/tests/condensation_test.py`

Keep the wrapper and call signature checks. Membership, positional scalars and keyword-only arguments protect discovery and compatibility independently of numerical results.

```text
test_condensation_step_gpu_scalar_positional_call_remains_valid
test_condensation_step_gpu_signature_keeps_keyword_only_inputs
test_condensation_wrapper_exports_support_contract_tests
```

Keep the standalone apply and inventory kernels. NumPy demand, release, clamp and scale budgets plus repeated runs distinguish negative mass, overspending and omitted scratch allocation.

```text
test_apply_mass_transfer_kernel_clamps_negative
test_finalize_inventory_limited_transfer_allocates_omitted_sidecars
test_finalize_inventory_limited_transfer_is_exactly_repeatable
test_finalize_inventory_limited_transfer_matches_numpy_oracle[masses0-concentration0-gas_concentration0-proposal0]
test_finalize_inventory_limited_transfer_matches_numpy_oracle[masses1-concentration1-gas_concentration1-proposal1]
test_finalize_inventory_limited_transfer_matches_numpy_oracle[masses2-concentration2-gas_concentration2-proposal2]
test_finalize_inventory_limited_transfer_matches_numpy_oracle[masses3-concentration3-gas_concentration3-proposal3]
```

Keep finalizer rejection with caller snapshots. Physical inputs, alias pairs and cross-device sidecars have distinct preflight paths.

```text
test_finalize_inventory_limited_transfer_preflight_is_atomic[shape-mass_transfer shape]
test_finalize_inventory_limited_transfer_preflight_is_atomic[dtype-mass_transfer must use dtype]
test_finalize_inventory_limited_transfer_preflight_is_atomic[scratch_shape-positive_mass_transfer_demand]
test_finalize_inventory_limited_transfer_preflight_is_atomic[scratch_dtype-negative_mass_transfer_release]
test_finalize_inventory_limited_transfer_preflight_is_atomic[scratch_object-positive_mass_transfer_scale]
test_finalize_inventory_limited_transfer_rejects_cuda_p2_sidecar
test_finalize_inventory_rejects_invalid_physical_inputs_atomically[masses--1.0-particles.masses.*finite]
test_finalize_inventory_rejects_invalid_physical_inputs_atomically[concentration-nan-particles.population.*finite]
test_finalize_inventory_rejects_invalid_physical_inputs_atomically[gas--1.0-gas.concentration.*finite]
test_finalize_inventory_rejects_invalid_physical_inputs_atomically[proposal-inf-gated_mass_transfer must be finite]
test_finalize_inventory_rejects_p2_sidecar_aliases_atomically[peer]
test_finalize_inventory_rejects_p2_sidecar_aliases_atomically[gas]
test_finalize_inventory_rejects_p2_sidecar_aliases_atomically[energy]
```

Keep activity and surface composition checks. Compare water and solute responses, current composition, dry limits and malformed sidecars across both backends with NumPy modes and snapshots.

```text
test_condensation_activity_surface_cuda_matches_numpy_reference[0-0-one_box]
test_condensation_activity_surface_cuda_matches_numpy_reference[0-0-multi_box]
test_condensation_activity_surface_cuda_matches_numpy_reference[0-1-one_box]
test_condensation_activity_surface_cuda_matches_numpy_reference[0-1-multi_box]
test_condensation_activity_surface_cuda_matches_numpy_reference[1-0-one_box]
test_condensation_activity_surface_cuda_matches_numpy_reference[1-0-multi_box]
test_condensation_activity_surface_cuda_matches_numpy_reference[1-1-one_box]
test_condensation_activity_surface_cuda_matches_numpy_reference[1-1-multi_box]
test_condensation_activity_surface_handles_inactive_composition_edges[zero_total_mass-0]
test_condensation_activity_surface_handles_inactive_composition_edges[zero_total_mass-1]
test_condensation_activity_surface_handles_inactive_composition_edges[no_water-0]
test_condensation_activity_surface_handles_inactive_composition_edges[no_water-1]
test_condensation_activity_surface_invalid_sidecar_is_atomic
test_condensation_activity_surface_matches_independent_reference[0-0]
test_condensation_activity_surface_matches_independent_reference[0-1]
test_condensation_activity_surface_matches_independent_reference[1-0]
test_condensation_activity_surface_matches_independent_reference[1-1]
test_condensation_activity_surface_modes_are_finite_and_water_only[0-0]
test_condensation_activity_surface_modes_are_finite_and_water_only[0-1]
test_condensation_activity_surface_modes_are_finite_and_water_only[1-0]
test_condensation_activity_surface_modes_are_finite_and_water_only[1-1]
test_condensation_activity_surface_multibox_uses_current_composition
test_condensation_activity_surface_validation_is_frozen_and_atomic
test_condensation_activity_surface_warp_cpu_matches_numpy_reference[0-0-one_box]
test_condensation_activity_surface_warp_cpu_matches_numpy_reference[0-0-multi_box]
test_condensation_activity_surface_warp_cpu_matches_numpy_reference[0-1-one_box]
test_condensation_activity_surface_warp_cpu_matches_numpy_reference[0-1-multi_box]
test_condensation_activity_surface_warp_cpu_matches_numpy_reference[1-0-one_box]
test_condensation_activity_surface_warp_cpu_matches_numpy_reference[1-0-multi_box]
test_condensation_activity_surface_warp_cpu_matches_numpy_reference[1-1-one_box]
test_condensation_activity_surface_warp_cpu_matches_numpy_reference[1-1-multi_box]
```

Strengthen heat accounting with count-weighted kg times latent J/kg. Compare independent step estimates where available. Output reuse, multibox reduction, forced evaporation and inventory saturation also need consistency with the returned transfer.

```text
test_condensation_composed_cuda_matches_four_substep_oracle
test_condensation_composed_environment_route_matches_four_substep_oracle
test_condensation_composed_scalar_route_matches_four_substep_oracle
test_condensation_energy_transfer_cuda_matches_box_species_oracle
test_condensation_forced_evaporation_accumulates_applied_transfer[legacy_total]
test_condensation_forced_evaporation_accumulates_applied_transfer[scratch_work_and_total]
test_condensation_p2_contract_conserves_per_box_species_and_energy
test_condensation_p2_contract_inventory_limited_uptake_is_consistent
test_condensation_step_gpu_energy_transfer_aggregates_by_box_and_species
test_condensation_step_gpu_energy_transfer_reuses_and_overwrites_output
```

Strengthen four-step energy checks with fractional and multiple counts. Compare residual gas separately and use mass tolerances below the evaporated signal. Keep condensation, evaporation and zero duration.

```text
test_condensation_energy_transfer_matches_four_substep_oracle[condensation]
test_condensation_energy_transfer_matches_four_substep_oracle[evaporation]
test_condensation_energy_transfer_matches_four_substep_oracle[zero-transfer]
```

Keep latent correction, multi-species parity, activity coupling and zero-heat controls. Isothermal limits and CPU references detect energy feedback leaking into an unheated lane.

```text
test_condensation_isolated_zero_latent_species_matches_baseline
test_condensation_latent_heat_matches_four_substep_oracle
test_condensation_mixed_latent_heat_with_activity_matches_oracle
test_condensation_multi_species_parity
test_zero_latent_or_thermal_work_sidecars_preserve_isothermal_condensation[latent_heat-1]
test_zero_latent_or_thermal_work_sidecars_preserve_isothermal_condensation[latent_heat-2]
test_zero_latent_or_thermal_work_sidecars_preserve_isothermal_condensation[thermal_work-1]
test_zero_latent_or_thermal_work_sidecars_preserve_isothermal_condensation[thermal_work-2]
test_zero_latent_or_thermal_work_sidecars_preserve_isothermal_condensation[both-1]
test_zero_latent_or_thermal_work_sidecars_preserve_isothermal_condensation[both-2]
```

Keep preflight on heat buffers and species inputs. Invalid values, partial overlaps, pressure aliases and wrong devices can corrupt different caller arrays.

```text
test_condensation_cuda_invalid_species_sidecar_is_atomic[latent_heat-nan]
test_condensation_cuda_invalid_species_sidecar_is_atomic[latent_heat-inf]
test_condensation_cuda_invalid_species_sidecar_is_atomic[latent_heat--1.0]
test_condensation_cuda_invalid_species_sidecar_is_atomic[thermal_work-nan]
test_condensation_cuda_invalid_species_sidecar_is_atomic[thermal_work-inf]
test_condensation_cuda_invalid_species_sidecar_is_atomic[thermal_work--1.0]
test_condensation_cuda_invalid_species_sidecar_is_atomic[surface_tension-nan]
test_condensation_cuda_invalid_species_sidecar_is_atomic[surface_tension-inf]
test_condensation_cuda_invalid_species_sidecar_is_atomic[surface_tension--1.0]
test_condensation_cuda_invalid_species_sidecar_is_atomic[mass_accommodation-nan]
test_condensation_cuda_invalid_species_sidecar_is_atomic[mass_accommodation-inf]
test_condensation_cuda_invalid_species_sidecar_is_atomic[mass_accommodation--1.0]
test_condensation_cuda_invalid_species_sidecar_is_atomic[diffusion_coefficient_vapor-nan]
test_condensation_cuda_invalid_species_sidecar_is_atomic[diffusion_coefficient_vapor-inf]
test_condensation_cuda_invalid_species_sidecar_is_atomic[diffusion_coefficient_vapor--1.0]
test_condensation_energy_transfer_alias_preflight_is_atomic[concentration]
test_condensation_energy_transfer_alias_preflight_is_atomic[vapor_pressure]
test_condensation_energy_transfer_device_mismatch_is_atomic
test_condensation_energy_transfer_preflight_is_atomic[missing-latent]
test_condensation_energy_transfer_preflight_is_atomic[non-warp]
test_condensation_energy_transfer_preflight_is_atomic[float32]
test_condensation_energy_transfer_preflight_is_atomic[rank]
test_condensation_energy_transfer_preflight_is_atomic[shape]
test_condensation_energy_transfer_rejects_partial_storage_overlap
test_condensation_energy_transfer_rejects_thermodynamic_parameters_alias
test_invalid_latent_sidecar_fails_before_allocation_or_mutation[nan-latent_heat]
test_invalid_latent_sidecar_fails_before_allocation_or_mutation[nan-thermal_work]
test_invalid_latent_sidecar_fails_before_allocation_or_mutation[positive-infinity-latent_heat]
test_invalid_latent_sidecar_fails_before_allocation_or_mutation[positive-infinity-thermal_work]
test_invalid_latent_sidecar_fails_before_allocation_or_mutation[negative-infinity-latent_heat]
test_invalid_latent_sidecar_fails_before_allocation_or_mutation[negative-infinity-thermal_work]
test_invalid_latent_sidecar_fails_before_allocation_or_mutation[negative-latent_heat]
test_invalid_latent_sidecar_fails_before_allocation_or_mutation[negative-thermal_work]
test_invalid_latent_sidecar_fails_before_allocation_or_mutation[rank-latent_heat]
test_invalid_latent_sidecar_fails_before_allocation_or_mutation[rank-thermal_work]
test_invalid_latent_sidecar_fails_before_allocation_or_mutation[length-latent_heat]
test_invalid_latent_sidecar_fails_before_allocation_or_mutation[length-thermal_work]
test_invalid_latent_sidecar_fails_before_allocation_or_mutation[float32-latent_heat]
test_invalid_latent_sidecar_fails_before_allocation_or_mutation[float32-thermal_work]
test_invalid_latent_sidecar_fails_before_allocation_or_mutation[non-warp-latent_heat]
test_invalid_latent_sidecar_fails_before_allocation_or_mutation[non-warp-thermal_work]
test_latent_sidecar_device_mismatch_raises_value_error[latent_heat]
test_latent_sidecar_device_mismatch_raises_value_error[thermal_work]
```

Keep as explicitly skipped historical checks. Their host exception expectations no longer apply to prepared enqueue. They provide no evidence about post-launch rollback.

```text
test_condensation_energy_retains_committed_substeps_after_proposal_failure
test_condensation_rejects_nonfinite_extreme_gas_delta_before_coupling
test_condensation_step_gpu_nonfinite_fresh_proposal_is_p2_atomic
```

Keep scratch, output ownership and alias checks. Identity, sentinel bytes and default-run comparisons expose replacement, stale work, premature refresh and corrupt writes across legacy and partial buffers.

```text
test_condensation_p2_contract_invalid_buffers_are_atomic[scratch_shape]
test_condensation_p2_contract_invalid_buffers_are_atomic[scratch_dtype]
test_condensation_p2_contract_invalid_buffers_are_atomic[energy_shape]
test_condensation_p2_contract_invalid_buffers_are_atomic[missing_latent_heat]
test_condensation_p2_contract_invalid_buffers_are_atomic[partitioning]
test_condensation_p2_contract_invalid_buffers_are_atomic[device_mismatch]
test_condensation_p2_scratch_non_warp_value_is_atomic[positive_mass_transfer_demand]
test_condensation_p2_scratch_non_warp_value_is_atomic[negative_mass_transfer_release]
test_condensation_p2_scratch_non_warp_value_is_atomic[positive_mass_transfer_scale]
test_condensation_p2_scratch_wrong_device_is_atomic[positive_mass_transfer_demand]
test_condensation_p2_scratch_wrong_device_is_atomic[negative_mass_transfer_release]
test_condensation_p2_scratch_wrong_device_is_atomic[positive_mass_transfer_scale]
test_condensation_scratch_buffer_wrong_dtype_is_atomic[work_mass_transfer]
test_condensation_scratch_buffer_wrong_dtype_is_atomic[total_mass_transfer]
test_condensation_scratch_buffer_wrong_dtype_is_atomic[dynamic_viscosity]
test_condensation_scratch_buffer_wrong_dtype_is_atomic[mean_free_path]
test_condensation_scratch_buffer_wrong_dtype_is_atomic[positive_mass_transfer_demand]
test_condensation_scratch_buffer_wrong_dtype_is_atomic[negative_mass_transfer_release]
test_condensation_scratch_buffer_wrong_dtype_is_atomic[positive_mass_transfer_scale]
test_condensation_scratch_buffer_wrong_shape_is_atomic[work_mass_transfer]
test_condensation_scratch_buffer_wrong_shape_is_atomic[total_mass_transfer]
test_condensation_scratch_buffer_wrong_shape_is_atomic[dynamic_viscosity]
test_condensation_scratch_buffer_wrong_shape_is_atomic[mean_free_path]
test_condensation_scratch_buffer_wrong_shape_is_atomic[positive_mass_transfer_demand]
test_condensation_scratch_buffer_wrong_shape_is_atomic[negative_mass_transfer_release]
test_condensation_scratch_buffer_wrong_shape_is_atomic[positive_mass_transfer_scale]
test_condensation_scratch_buffers_complete_sidecar_preserves_identity
test_condensation_scratch_buffers_partial_sidecars_match_legacy[fields0]
test_condensation_scratch_buffers_partial_sidecars_match_legacy[fields1]
test_condensation_scratch_buffers_partial_sidecars_match_legacy[fields2]
test_condensation_scratch_buffers_partial_sidecars_match_legacy[fields3]
test_condensation_scratch_buffers_partial_sidecars_match_legacy[fields4]
test_condensation_scratch_buffers_partial_sidecars_match_legacy[fields5]
test_condensation_scratch_buffers_partial_sidecars_match_legacy[fields6]
test_condensation_scratch_buffers_partial_sidecars_match_legacy[fields7]
test_condensation_scratch_ownership_aliases_are_atomic[work_total]
test_condensation_scratch_ownership_aliases_are_atomic[work_particles]
test_condensation_scratch_ownership_aliases_are_atomic[total_particles]
test_condensation_scratch_ownership_aliases_are_atomic[dynamic_temperature]
test_condensation_scratch_ownership_aliases_are_atomic[mean_pressure]
test_condensation_scratch_ownership_aliases_are_atomic[demand_parameters]
test_condensation_scratch_ownership_aliases_are_atomic[release_parameters]
test_condensation_scratch_ownership_aliases_are_atomic[scale_parameters]
test_condensation_scratch_property_sidecar_allows_legacy_transfer_buffer
test_condensation_scratch_transfer_overlap_is_atomic[work_mass_transfer]
test_condensation_scratch_transfer_overlap_is_atomic[total_mass_transfer]
test_condensation_step_gpu_invalid_optional_buffer_does_not_refresh
test_condensation_step_gpu_rejects_legacy_output_alias_atomically
test_condensation_step_gpu_rejects_mismatched_mass_transfer_shape
test_condensation_step_gpu_rejects_p2_vapor_pressure_alias_atomically
test_condensation_step_gpu_reuses_mass_transfer_buffer
test_condensation_step_gpu_stale_nonfinite_work_buffer_is_overwritten
test_rejected_inputs_leave_mass_transfer_buffer_unchanged
test_validate_condensation_scratch_buffers_rejects_non_exact_sidecar_type
test_validate_mass_transfer_buffer_rejects_device
test_validate_mass_transfer_buffer_rejects_shape
```

Keep four-step refresh, repeatability and inventory checks. CPU calculations, measured transfers and independent limits distinguish stale vapor, box mixing and missing uptake scaling. The parity matrix alone does not demonstrate exhaustion.

```text
test_condensation_p2_contract_repeat_is_deterministic
test_condensation_parity_matrix_cuda_matches_numpy_oracle
test_condensation_parity_matrix_warp_cpu_matches_numpy_oracle
test_condensation_public_insufficient_inventory_scales_uptake_and_conserves
test_condensation_public_inventory_cuda_matches_oracle
test_condensation_public_inventory_warp_cpu_matches_oracle
test_condensation_step_gpu_couples_four_substeps_to_numpy_oracle
test_condensation_step_gpu_matches_cpu_single_box
test_condensation_step_gpu_multi_box_matches_cpu
test_condensation_step_gpu_non_uniform_environment_matches_cpu
```

Keep mask, inactivity and empty-axis paths. Disabled lanes and empty slots must leave gas and mass intact. The all-enabled comparison checks reproducibility only because its fixtures coincide.

```text
test_condensation_partitioning_enabled_entry_matches_all_enabled_control
test_condensation_partitioning_gates_disabled_species_and_inactive_slots
test_condensation_partitioning_metadata_failure_is_atomic[mask0-gas.partitioning]
test_condensation_partitioning_metadata_failure_is_atomic[mask1-gas.partitioning]
test_condensation_partitioning_metadata_failure_is_atomic[mask2-gas.partitioning]
test_condensation_partitioning_nonbinary_mask_is_atomic[-1]
test_condensation_partitioning_nonbinary_mask_is_atomic[2]
test_condensation_skips_inactive_particles
test_condensation_step_gpu_empty_particle_axis_preserves_gas_and_outputs
test_condensation_step_gpu_zero_volume_particle_short_circuits_with_arrays
```

Keep scalar, array, hybrid and environment routes. Equivalent forcing and protected dtype snapshots detect coercion, overwrite and routing differences.

```text
test_condensation_step_gpu_accepts_direct_environment_arrays
test_condensation_step_gpu_accepts_explicit_environment
test_condensation_step_gpu_accepts_hybrid_scalar_and_array_inputs[298.15-pressure_input0]
test_condensation_step_gpu_accepts_hybrid_scalar_and_array_inputs[temperature_input1-101325.0]
test_condensation_step_gpu_preserves_direct_environment_array_dtypes
test_condensation_step_gpu_preserves_environment_array_dtypes
test_condensation_step_gpu_uniform_direct_arrays_match_scalar_results
test_explicit_environment_matches_direct_arrays
test_success_does_not_mutate_environment_inputs
```

Keep missing, conflicting and malformed forcing paths. Exceptions, launch spies and preserved outputs catch work started before domain, shape or device validation.

```text
test_condensation_step_gpu_contract_errors_short_circuit_before_helpers[298.15-101325.0-direct temperature/pressure inputs with environment]
test_condensation_step_gpu_contract_errors_short_circuit_before_helpers[None-None-\\(n_boxes,\\)]
test_condensation_step_gpu_direct_pressure_device_mismatch_raises
test_condensation_step_gpu_direct_temperature_shape_mismatch_raises
test_condensation_step_gpu_environment_device_mismatch_raises_value_error
test_condensation_step_gpu_environment_shape_mismatch_raises_value_error
test_condensation_step_gpu_pre_refresh_failures_are_atomic[thermodynamics-thermodynamics]
test_condensation_step_gpu_pre_refresh_failures_are_atomic[temperature-temperature]
test_condensation_step_gpu_pre_refresh_failures_are_atomic[mass_transfer-mass_transfer shape]
test_condensation_step_gpu_rejects_direct_non_warp_arrays_before_launch[temperature0-101325.0-temperature must be a scalar or Warp array with shape]
test_condensation_step_gpu_rejects_direct_non_warp_arrays_before_launch[298.15-pressure1-pressure must be a scalar or Warp array with shape]
test_condensation_step_gpu_rejects_mixed_environment_inputs[298.15-101325.0]
test_condensation_step_gpu_rejects_mixed_environment_inputs[298.15-None]
test_condensation_step_gpu_rejects_mixed_environment_inputs[None-101325.0]
test_invalid_direct_array_domains_short_circuit_before_launch[temperature_values0-pressure_values0-temperature must be finite and > 0]
test_invalid_direct_array_domains_short_circuit_before_launch[temperature_values1-pressure_values1-pressure must be finite and > 0]
test_invalid_environment_array_domains_short_circuit_before_launch[temperature-field_values0-environment.temperature must be finite and > 0]
test_invalid_environment_array_domains_short_circuit_before_launch[pressure-field_values1-environment.pressure must be finite and > 0]
test_invalid_environment_domains_short_circuit_before_launch
test_invalid_scalar_domains_short_circuit_before_launch[0.0-101325.0-temperature must be finite and > 0]
test_invalid_scalar_domains_short_circuit_before_launch[298.15-0.0-pressure must be finite and > 0]
test_invalid_scalar_domains_short_circuit_before_launch[nan-101325.0-temperature must be finite and > 0]
test_invalid_time_step_fails_before_mutating_caller_outputs[True]
test_invalid_time_step_fails_before_mutating_caller_outputs[-0.1]
test_invalid_time_step_fails_before_mutating_caller_outputs[nan]
test_invalid_time_step_fails_before_mutating_caller_outputs[inf]
test_missing_environment_field_short_circuits_before_launch[temperature]
test_missing_environment_field_short_circuits_before_launch[pressure]
test_missing_scalar_inputs_short_circuit_before_helpers[298.15-None]
test_missing_scalar_inputs_short_circuit_before_helpers[None-101325.0]
test_missing_scalar_inputs_short_circuit_before_helpers[None-None]
test_missing_scalar_inputs_without_environment_are_rejected[298.15-None]
test_missing_scalar_inputs_without_environment_are_rejected[None-101325.0]
test_missing_scalar_inputs_without_environment_are_rejected[None-None]
```

Keep launch and refresh ordering. Call traces distinguish stale pressure, incorrect substep count, unnecessary heat kernels and access to mutable state after preparation.

```text
test_condensation_step_gpu_nonzero_execution_launches_four_p2_sequences
test_condensation_step_gpu_prepares_box_properties_once_per_call
test_condensation_step_gpu_refreshes_before_mass_transfer
test_condensation_step_gpu_refreshes_reused_gas_at_new_temperature
test_condensation_step_gpu_refreshes_stale_pressure_for_each_input_kind[scalar]
test_condensation_step_gpu_refreshes_stale_pressure_for_each_input_kind[array]
test_condensation_step_gpu_refreshes_stale_pressure_for_each_input_kind[environment]
test_condensation_step_gpu_requires_thermodynamics_sidecar
test_condensation_step_gpu_without_energy_transfer_skips_energy_kernels
test_condensation_step_gpu_zero_timestep_runs_four_ordered_cycles
test_prepared_condensation_enqueue_uses_frozen_device_references_only
```

Keep carrier, species and helper admission checks. Shape, rank, type, device and species width break different assumptions. Rejection during binding establishes input rejection only.

```text
test_condensation_step_gpu_invalid_primary_p2_state_is_atomic[masses-nan]
test_condensation_step_gpu_invalid_primary_p2_state_is_atomic[masses-inf]
test_condensation_step_gpu_invalid_primary_p2_state_is_atomic[masses--1.0]
test_condensation_step_gpu_invalid_primary_p2_state_is_atomic[concentration-nan]
test_condensation_step_gpu_invalid_primary_p2_state_is_atomic[concentration-inf]
test_condensation_step_gpu_invalid_primary_p2_state_is_atomic[concentration--1.0]
test_condensation_step_gpu_invalid_primary_p2_state_is_atomic[gas-nan]
test_condensation_step_gpu_invalid_primary_p2_state_is_atomic[gas-inf]
test_condensation_step_gpu_invalid_primary_p2_state_is_atomic[gas--1.0]
test_condensation_step_gpu_rejects_gas_concentration_device_mismatch
test_condensation_step_gpu_rejects_gas_concentration_shape
test_condensation_step_gpu_rejects_gas_device_mismatch
test_condensation_step_gpu_rejects_gas_molar_mass_length
test_condensation_step_gpu_rejects_particle_concentration_device_mismatch
test_condensation_step_gpu_rejects_particle_concentration_shape
test_condensation_step_gpu_rejects_particle_density_device_mismatch
test_condensation_step_gpu_rejects_particle_length_mismatch
test_condensation_step_gpu_rejects_vapor_pressure_device_mismatch
test_condensation_step_gpu_rejects_vapor_pressure_shape
test_condensation_validation_helpers_accept_valid_inputs
test_validate_species_array_rejects_device_mismatch
test_validate_species_array_rejects_length_mismatch
test_validate_species_array_rejects_rank_mismatch
```

Keep the comparison and stability helper controls. Synthetic tiny terms, non-finites, new mass and large fractional changes detect insensitive thresholds independently of a simulated trajectory.

```text
test_contract_atol_enforces_tiny_value_boundary
test_elementwise_tolerances_protect_tiny_species
test_large_fractional_change_is_unstable
test_nonfinite_values_are_unstable
test_zero_mass_growth_is_unstable
```

Keep the spherical radius and executed-gas round trip. Geometry and returned state catch a wrong power and comparing against a stale fixture respectively.

```text
test_particle_radius_from_volume_wp_matches_numpy
test_run_gpu_step_can_round_trip_executed_gas_state
```

## Companion reduction tests

### `particula/gpu/kernels/tests/condensation_parallel_test.py`

Keep chunked comparisons, unrepresentable changes, enqueue isolation and workload boundaries. The native scalar oracle, legacy reduction, host access guards and dispatch cutoffs check different contracts.

```text
test_chunk_reduction_matches_independent_physics_and_legacy[cpu-mixed-discrete-257]
test_chunk_reduction_matches_independent_physics_and_legacy[cpu-mixed-discrete-513]
test_chunk_reduction_matches_independent_physics_and_legacy[cpu-mixed-discrete-4097]
test_chunk_reduction_matches_independent_physics_and_legacy[cpu-mixed-particle_resolved-257]
test_chunk_reduction_matches_independent_physics_and_legacy[cpu-mixed-particle_resolved-513]
test_chunk_reduction_matches_independent_physics_and_legacy[cpu-mixed-particle_resolved-4097]
test_chunk_reduction_matches_independent_physics_and_legacy[cpu-uptake-discrete-257]
test_chunk_reduction_matches_independent_physics_and_legacy[cpu-uptake-discrete-513]
test_chunk_reduction_matches_independent_physics_and_legacy[cpu-uptake-discrete-4097]
test_chunk_reduction_matches_independent_physics_and_legacy[cpu-uptake-particle_resolved-257]
test_chunk_reduction_matches_independent_physics_and_legacy[cpu-uptake-particle_resolved-513]
test_chunk_reduction_matches_independent_physics_and_legacy[cpu-uptake-particle_resolved-4097]
test_chunk_reduction_matches_independent_physics_and_legacy[cpu-evaporation-discrete-257]
test_chunk_reduction_matches_independent_physics_and_legacy[cpu-evaporation-discrete-513]
test_chunk_reduction_matches_independent_physics_and_legacy[cpu-evaporation-discrete-4097]
test_chunk_reduction_matches_independent_physics_and_legacy[cpu-evaporation-particle_resolved-257]
test_chunk_reduction_matches_independent_physics_and_legacy[cpu-evaporation-particle_resolved-513]
test_chunk_reduction_matches_independent_physics_and_legacy[cpu-evaporation-particle_resolved-4097]
test_chunk_reduction_matches_independent_physics_and_legacy[cuda:0-mixed-discrete-257]
test_chunk_reduction_matches_independent_physics_and_legacy[cuda:0-mixed-discrete-513]
test_chunk_reduction_matches_independent_physics_and_legacy[cuda:0-mixed-discrete-4097]
test_chunk_reduction_matches_independent_physics_and_legacy[cuda:0-mixed-particle_resolved-257]
test_chunk_reduction_matches_independent_physics_and_legacy[cuda:0-mixed-particle_resolved-513]
test_chunk_reduction_matches_independent_physics_and_legacy[cuda:0-mixed-particle_resolved-4097]
test_chunk_reduction_matches_independent_physics_and_legacy[cuda:0-uptake-discrete-257]
test_chunk_reduction_matches_independent_physics_and_legacy[cuda:0-uptake-discrete-513]
test_chunk_reduction_matches_independent_physics_and_legacy[cuda:0-uptake-discrete-4097]
test_chunk_reduction_matches_independent_physics_and_legacy[cuda:0-uptake-particle_resolved-257]
test_chunk_reduction_matches_independent_physics_and_legacy[cuda:0-uptake-particle_resolved-513]
test_chunk_reduction_matches_independent_physics_and_legacy[cuda:0-uptake-particle_resolved-4097]
test_chunk_reduction_matches_independent_physics_and_legacy[cuda:0-evaporation-discrete-257]
test_chunk_reduction_matches_independent_physics_and_legacy[cuda:0-evaporation-discrete-513]
test_chunk_reduction_matches_independent_physics_and_legacy[cuda:0-evaporation-discrete-4097]
test_chunk_reduction_matches_independent_physics_and_legacy[cuda:0-evaporation-particle_resolved-257]
test_chunk_reduction_matches_independent_physics_and_legacy[cuda:0-evaporation-particle_resolved-513]
test_chunk_reduction_matches_independent_physics_and_legacy[cuda:0-evaporation-particle_resolved-4097]
test_reconciliation_never_spends_unrepresentable_inventory[cpu-sub_ulp-1-1.0]
test_reconciliation_never_spends_unrepresentable_inventory[cpu-sub_ulp-3-0.25]
test_reconciliation_never_spends_unrepresentable_inventory[cpu-overdraw-1-1.0]
test_reconciliation_never_spends_unrepresentable_inventory[cpu-overdraw-3-0.25]
test_reconciliation_never_spends_unrepresentable_inventory[cpu-nonfinite-1-1.0]
test_reconciliation_never_spends_unrepresentable_inventory[cpu-nonfinite-3-0.25]
test_reconciliation_never_spends_unrepresentable_inventory[cuda:0-sub_ulp-1-1.0]
test_reconciliation_never_spends_unrepresentable_inventory[cuda:0-sub_ulp-3-0.25]
test_reconciliation_never_spends_unrepresentable_inventory[cuda:0-overdraw-1-1.0]
test_reconciliation_never_spends_unrepresentable_inventory[cuda:0-overdraw-3-0.25]
test_reconciliation_never_spends_unrepresentable_inventory[cuda:0-nonfinite-1-1.0]
test_reconciliation_never_spends_unrepresentable_inventory[cuda:0-nonfinite-3-0.25]
test_parallel_enqueue_has_no_host_boundary[cpu]
test_parallel_enqueue_has_no_host_boundary[cuda:0]
test_default_dispatch_boundary[cpu-1-1-512]
test_default_dispatch_boundary[cpu-8-1-640]
test_default_dispatch_boundary[cpu-9-1-4096]
test_default_dispatch_boundary[cpu-2-4-4096]
test_default_dispatch_boundary[cuda:0-1-1-512]
test_default_dispatch_boundary[cuda:0-8-1-640]
test_default_dispatch_boundary[cuda:0-9-1-4096]
test_default_dispatch_boundary[cuda:0-2-4-4096]
```

Strengthen both explicit reductions across Warp CPU and CUDA. Use 257 slots, opposing signs, unequal box volumes and all three transport modes. Compare scalar four-step masses, transfer, heat and vapor, then check FP64 conservation from the actual mass change.

```text
test_unequal_box_volumes_preserve_heat_and_vapor[cpu-serial-reference]
test_unequal_box_volumes_preserve_heat_and_vapor[cpu-serial-optimized]
test_unequal_box_volumes_preserve_heat_and_vapor[cpu-serial-mixed_precision]
test_unequal_box_volumes_preserve_heat_and_vapor[cpu-chunked-reference]
test_unequal_box_volumes_preserve_heat_and_vapor[cpu-chunked-optimized]
test_unequal_box_volumes_preserve_heat_and_vapor[cpu-chunked-mixed_precision]
test_unequal_box_volumes_preserve_heat_and_vapor[cuda:0-serial-reference]
test_unequal_box_volumes_preserve_heat_and_vapor[cuda:0-serial-optimized]
test_unequal_box_volumes_preserve_heat_and_vapor[cuda:0-serial-mixed_precision]
test_unequal_box_volumes_preserve_heat_and_vapor[cuda:0-chunked-reference]
test_unequal_box_volumes_preserve_heat_and_vapor[cuda:0-chunked-optimized]
test_unequal_box_volumes_preserve_heat_and_vapor[cuda:0-chunked-mixed_precision]
```

## Historical definitions outside collection

Keep these definitions out of the current production selection. Commit
`c3ebaf0c726` narrowed the stiffness wrapper to production results. The
candidate and particle-only comparisons describe older algorithms. The
fixture, threshold and cache checks below support that historical analysis.
They are uncollected definitions in `_condensation_test_support.py`, with
no pytest node IDs or current pass claim.

```text
test_asymptotic_candidate_is_deterministic_for_named_stiffness_case
test_candidate_matches_cpu_reference_with_documented_tolerance
test_candidate_outputs_are_finite_and_non_negative
test_candidate_preserves_recorded_explicit_baseline_ordering_or_error_bound
test_candidate_reuses_mass_transfer_and_fixed_shape_scratch_buffers
test_condensation_stiffness_case_builds_named_regimes
test_condensation_stiffness_case_direct_arrays_match_scalar_inputs
test_condensation_stiffness_case_zero_mass_preserves_fixed_shape
test_condensation_stiffness_classification_explicitly_marks_particle_only
test_condensation_stiffness_classification_threshold_boundary
test_condensation_stiffness_invalid_environment_inputs_do_not_mutate_case
test_condensation_stiffness_metric_helpers_detect_invalid_values
test_condensation_stiffness_recorded_grid_cache_matches_uncached_execution
test_condensation_stiffness_recorded_grid_cuda_contract_parity
test_condensation_stiffness_recorded_grid_matches_configured_timesteps
test_condensation_stiffness_recorded_grid_reports_measured_change
test_condensation_stiffness_recorded_grid_uses_one_evidence_rule
test_fixed_count_candidate_is_deterministic_for_named_stiffness_case
test_fractional_mass_change_rejects_shape_mismatch
test_fractional_mass_change_zero_mass_returns_documented_result
test_stiffness_metrics_reject_dtype_metadata_mismatch
test_stiffness_metrics_reject_shape_metadata_mismatch
test_zero_mass_entries_remain_stable_rejects_shape_mismatch
```
