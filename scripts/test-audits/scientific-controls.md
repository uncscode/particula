# Scientific test controls

This is the collection snapshot for [issue #1949](https://github.com/uncscode/particula/issues/1949).
The four package trees were unchanged from `4279f669` to `9dc70adf`.
All 30 listed files and all 309 node IDs survived. No test definition was
uncollected, including the two unittest methods. Each family counts once
before pytest parameter expansion.

| Scope | Original families / nodes | Added families / nodes | Implementation lines hit | Branches hit |
| --- | --- | --- | --- | --- |
| Activity | 52 / 68 | 2 / 2 | 373 of 383 | 57 of 64 |
| Equilibria | 63 / 67 | 3 / 6 | 358 of 418 | 88 of 128 |
| Coupling | 69 / 146 | 1 / 2 | 1418 of 1659 | 371 of 532 |
| Experimental design | 24 / 28 | 1 / 1 | 474 → 475 of 543 | 116 → 117 of 172 |

## Reproduce the comparison

Run these commands at each revision from the repository root in Bash.
The node list below records the final collection. Remove the seven new families
identified under **Strengthen** to recover the original list.

```bash
scopes=(particula/{activity,equilibria,coupling,experimental_design}/tests)
python -m pytest -Werror --collect-only -q "${scopes[@]}"
python -m coverage run --branch --source=particula -m pytest -Werror -ra "${scopes[@]}"
python -m coverage report --omit='*/tests/*' --include='particula/activity/*,particula/equilibria/*,particula/coupling/*,particula/experimental_design/*'
```

The comparison used Python 3.12 on Linux, with no marker exclusions.
It includes host code, Warp CPU and native CUDA on an RTX 5060.
The measurement import skipped on both runs without Polars. A separate
run with Polars, Pint and jsonschema passed all 320 cases. The 46
`cuda:0` parameter IDs include the new exchange case. Two further tests
compare devices internally. The `cpu` selector in GridRun uses the host
transport path, while direct kernel tests use Warp CPU. NumPy observers
also run separately. Keep all execution variants and the full Python
3.12–3.14 CI matrix. No timing or CI savings are inferred.

In disposable copies, reversing the organic mass fractions, zeroing liquid
below 1e-10 µg/m³, forcing one second of uptake, applying uptake inside
the transport loop, crediting imports before host validation,
returning identity covariance for a deficient fit and
zeroing the held-out score each failed the corresponding strengthened check.
Both uptake faults failed on both devices.

**Boundary limitation.** A seeded equilibrium update checks the sign of
evaporation or condensation. Optimizer termination alone can be misleading.
With dry saturation and total concentration both 2.5 µg/m³, molar mass
150 g/mol, unit coefficients, alpha only and the default starting fraction,
the existing solver reported success with about 0.0148 µg/m³ liquid locally.
The ideal limit is zero. Resolving the optimizer tolerance at onset remains
separate from the positive-liquid and trace convergence checks here.

**Activity limits.** The archived BAT values here come from the existing
figure tests. The source workbook was not re-extracted. The new quantitative controls use
unmodified molecular descriptors. At equimolar composition with O:C 0.3,
density 2500 kg/m³ and a water-to-organic molar mass ratio of 0.072, the alcohol option changes the reported
water mass fraction from 0.0672 to 0.9414 through its legacy descriptor shift.
That shift needs independent scientific review. Likewise, reversing the
synthetic dip in the phase separation test changed the reported lower and
upper activities from (0.30, 0.40) to (0.35, 0.50). The indexed crossing
fixtures record current behavior. They do not establish reversal invariance.
Mixed scalar and vector inputs to the blend helper also need a broadcasting
contract. These tests leave the numerical implementations unchanged.

## Decisions and exact selectors

Append `::` and any line in a block to its file path for the exact pytest
node ID. Quote the result when selecting one case. Each decision applies
to the following block. Symbols refer to the package under test unless
otherwise indicated. Keep all original nodes, including those strengthened
in place. Repeated variants isolate the listed inputs or execution paths.

### `particula/activity/tests/activity_coefficients_test.py`

Keep the sign checks in `get_bat_activity_coefficients` for ordinary, alcohol and
near-pure inputs. They catch negative outputs but leave normalization
unconstrained.

```text
test_activity_coefficients
test_activity_coefficients_with_functional_group
test_activity_coefficients_edge_cases
```

**Strengthen** with two new families. Combine unequal Fig. 2b and Fig. 9
compositions, check mass per ten moles and recover activities from coefficients.
Pure water and organic endpoints expose swapped components or nonunit limiting
activities.

```text
test_bat_preserves_species_order_and_binary_mass_fractions
test_bat_pure_component_limits
```

Keep array and mixed broadcasting through the same BAT function. The new
two-species control targets magnitudes, while these calls exercise different input
ranks.

```text
test_activity_coefficients_with_arrays
test_activity_coefficients_with_mixed_inputs
```

Keep separate BAT MATLAB workbook curves and the dilute limit. The citric acid and
mid-O:C fits use different reference precision. The absent organic can have a
nonunit coefficient even at zero activity.

```text
test_citric_acid_figure_2b_reference
test_miscible_figure_9_reference
test_figure_9_organic_infinite_dilution_limit
```

### `particula/activity/tests/activity_exports_test.py`

Keep the reload and explicit import lists in `activity.__init__`. They catch
dangling exports and missing convenience names independently.

```text
test_activity_module_exports_present_and_non_none
test_activity_convenience_imports
```

**Strengthen** the public alpha helper in place. Retain the broad spread and check
half allocation and 99% at the true minimum width. A small separation value alone
misses the clamp.

```text
test_q_alpha_min_spread_shape_and_finiteness
```

### `particula/activity/tests/activity_name_compatibility_test.py`

Keep each deprecated wrapper and the original phase keyword. Compare forwarding
and warnings with the named replacement. Each spelling can break independently.

```text
test_deprecated_activity_name_warns_and_forwards[activity_coefficients-bat_activity_coefficients-get_bat_activity_coefficients-args0-kwargs0]
test_deprecated_activity_name_warns_and_forwards[bat_blending-bat_blending_weights-get_bat_blending_weights-args1-kwargs1]
test_deprecated_activity_name_warns_and_forwards[bat_coefficients-coefficients_c-get_bat_fit_coefficient-args2-kwargs2]
test_deprecated_activity_name_warns_and_forwards[convert_functional_group-convert_to_oh_equivalent-get_bat_hydroxyl_equivalent_descriptors-args3-kwargs3]
test_deprecated_activity_name_warns_and_forwards[gibbs-gibbs_free_energy-get_gibbs_free_energy_of_mixing-args4-kwargs4]
test_deprecated_activity_name_warns_and_forwards[gibbs-gibbs_free_engery-get_gibbs_free_energy_of_mixing-args5-kwargs5]
test_deprecated_activity_name_warns_and_forwards[gibbs_mixing-gibbs_of_mixing-get_bat_excess_gibbs_energy_and_derivative-args6-kwargs6]
test_deprecated_activity_name_warns_and_forwards[gibbs_mixing-gibbs_mix_weight-get_blended_bat_excess_gibbs_energy_and_derivative-args7-kwargs7]
test_deprecated_activity_name_warns_and_forwards[phase_separation-organic_water_single_phase-get_organic_water_miscibility_threshold-args8-kwargs8]
test_deprecated_activity_name_warns_and_forwards[phase_separation-find_phase_sep_index-get_activity_phase_separation_indices-args9-kwargs9]
test_deprecated_activity_name_warns_and_forwards[phase_separation-find_phase_separation-get_binary_phase_separation-args10-kwargs10]
test_deprecated_activity_name_warns_and_forwards[phase_separation-q_alpha-get_bat_alpha_phase_fraction-args11-kwargs11]
test_deprecated_activity_name_warns_and_forwards[ratio-to_molar_mass_ratio-get_molar_mass_ratio-args12-kwargs12]
test_deprecated_activity_name_warns_and_forwards[ratio-from_molar_mass_ratio-get_molar_mass_from_ratio-args13-kwargs13]
test_deprecated_activity_name_warns_and_forwards[water_activity-biphasic_water_activity_point-get_bat_biphasic_water_activity-args14-kwargs14]
test_deprecated_activity_name_warns_and_forwards[water_activity-fixed_water_activity-get_bat_phases_at_water_activity-args15-kwargs15]
test_old_phase_fraction_accepts_the_original_keyword
```

### `particula/activity/tests/bat_blending_test.py`

Keep `get_bat_blending_weights` scalar, vector, edge and invalid calls for rank,
range and rejection. A bounded but unnormalized blend is caught separately.

```text
test_bat_blending_weights
test_bat_blending_weights_float
test_bat_blending_weights_array
test_bat_blending_weights_edge_cases
test_bat_blending_weights_invalid_inputs
```

### `particula/activity/tests/bat_scientific_regressions_test.py`

Keep the ideal −ln(2) minimum, synthetic powers in `get_bat_fit_coefficient` and
central difference of excess Gibbs energy. They distinguish sign, exchanged
descriptor exponents and a missing composition Jacobian.

```text
test_ideal_gibbs_has_pure_endpoints_and_equimolar_minimum
test_bat_coefficients_keep_the_two_descriptor_exponents_separate
test_bat_gibbs_derivative_is_with_respect_to_organic_mole_fraction
```

Keep unit-sum local weights, high-O:C reduction to the single fit and Gibbs–Duhem
balance. They isolate blend leakage, cross-species indexing and inconsistent
chemical potentials.

```text
test_bat_regime_weights_form_a_normalized_local_blend
test_batched_gibbs_uses_the_unblended_high_fit_for_each_high_oc_species
test_bat_activity_coefficients_satisfy_gibbs_duhem
```

Keep the miscibility calibration anchor, phase odds at ordinary and minimum widths
and recovered humidity. They distinguish a reversed threshold, misplaced sigmoid
and inaccurate inversion.

```text
test_miscibility_threshold_has_the_calibrated_anchor_and_direction
test_phase_allocation_treats_each_miscibility_regime_independently
test_fixed_humidity_recovers_the_requested_miscible_water_activity
```

### `particula/activity/tests/convert_functional_group_test.py`

Keep the descriptor helper’s identity, legacy oxygen and mass increments for three
groups and unknown-group rejection. The ether array checks elementwise handling.
These are compatibility values.

```text
test_convert_to_oh_equivalent_no_group
test_convert_to_oh_equivalent_alcohol_matches_legacy
test_convert_to_oh_equivalent_carboxylic_acid
test_convert_to_oh_equivalent_ether_handles_arrays
test_convert_to_oh_equivalent_invalid_group
```

### `particula/activity/tests/gibbs_mixing_test.py`

Keep blended and individual excess Gibbs fits across scalar, vector and
functional-group dispatch. Scalar replay of the mixed vector detects endpoint
contamination. Absolute derivative evidence comes from central differencing above.

```text
TestGibbsMixing::test_gibbs_mix_weight
TestGibbsMixing::test_gibbs_of_mixing
test_gibbs_derivative_with_pure_water_in_a_vector_of_mixtures
```

### `particula/activity/tests/gibbs_test.py`

Keep scalar and vector ideal/real output contracts and the misspelled alias
warning in `gibbs`. They catch rank and compatibility regressions independently of
the energy minimum.

```text
test_gibbs_free_energy_shapes_positive
test_gibbs_free_energy_single_value
test_gibbs_free_engery_deprecation_warning
```

### `particula/activity/tests/phase_separation_test.py`

Keep threshold bounds, hand-indexed turning points and paired crossings, and alpha
allocation range. The two activity curves distinguish a local reversal from an
excursion above one.

```text
test_organic_water_single_phase
test_find_phase_sep_index
test_find_phase_separation
test_q_alpha
```

### `particula/activity/tests/ratio_test.py`

Keep both molar mass conversion directions for scalar, list, array and invalid
input. Explicit water mass and inverse unit examples catch reciprocal and scaling
errors that round trips can cancel.

```text
test_to_molar_mass_ratio_scalar
test_to_molar_mass_ratio_array_and_list
test_to_molar_mass_ratio_validation
test_from_molar_mass_ratio_scalar
test_from_molar_mass_ratio_array_and_list
test_from_molar_mass_ratio_validation
test_ratio_inverse_returns_original_mass_in_matching_units
```

### `particula/activity/tests/water_activity_test.py`

**Strengthen** fixed humidity in place. Within the overlapping branches require
distinct water contents, unit mass sums and agreement with the humidity grid. A
missing or exchanged phase fails.

```text
test_fixed_water_activity
```

Keep scalar and array biphasic bounds and reversed sweeps through
`get_bat_phases_at_water_activity`. One- and two-phase cases expose reversed
sample axes or missing beta.

```text
test_biphasic_water_activity_point
test_sweep_order_preserves_each_phase_property[0.25]
test_sweep_order_preserves_each_phase_property[0.5]
```

### `particula/equilibria/tests/equilibria_builders_test.py`

Keep `LiquidVaporPartitioningBuilder` defaults, endpoint and type checks,
dictionary validation, chaining, reuse and missing state. Direct and dictionary
entry points can bypass different checks or leak settings.

```text
test_default_build_uses_default_water_activity
test_set_water_activity_happy_path_accepts_float_and_int
test_set_water_activity_boundaries_and_chaining
test_set_water_activity_invalid_values_raise
test_set_parameters_applies_dict_and_rejects_unknown
test_set_parameters_invalid_type_raises
test_builder_reuse_multiple_builds
test_pre_build_check_raises_when_water_activity_none
```

### `particula/equilibria/tests/equilibria_factories_test.py`

Keep `EquilibriaFactory` registry and identity checks plus case folding,
forwarding, empty/default and invalid requests. They catch stale builder state and
incorrect dispatch before solving.

```text
test_get_builders_contains_liquid_vapor
test_get_builders_returns_fresh_instances
test_factory_instances_have_isolated_builders
test_get_strategy_liquid_vapor_returns_strategy
test_get_strategy_with_parameters_passes_water_activity
test_get_strategy_case_insensitive
test_get_strategy_unknown_type_raises
test_get_strategy_invalid_parameters_raises
test_empty_parameters_defaults_applied
test_none_parameters_defaults_applied
test_non_dict_parameters_raises
```

### `particula/equilibria/tests/equilibria_imports_test.py`

Keep package, top-level, legacy and explicit export lists plus forwarding and
warnings for each wrapper. A working concrete import can mask a broken public
name.

```text
test_imports_from_module_surface
test_imports_via_top_level_package
test_legacy_imports_continue_to_work
test___all___contains_expected_surface
test_deprecation_wrappers_delegate_and_warn[liquid_vapor_partitioning-liquid_vapor_partitioning-args0-kwargs0]
test_deprecation_wrappers_delegate_and_warn[get_properties_for_liquid_vapor_partitioning-get_properties_for_liquid_vapor_partitioning-args1-kwargs1]
test_deprecation_wrappers_delegate_and_warn[liquid_vapor_obj_function-liquid_vapor_obj_function-args2-kwargs2]
```

Keep real builder and factory-to-runnable construction. Their type and result
checks catch disconnected registration across modules.

```text
test_integration_strategy_factory_runnable_flow
test_builder_creates_strategy
```

### `particula/equilibria/tests/equilibria_strategies_test.py`

Keep direct strategy name, water activity defaults, overrides and rejection
independently of factory validation.

```text
test_get_name_returns_class_name
test_default_and_custom_water_activity
test_invalid_water_activity_raises
```

Keep `LiquidVaporPartitioningStrategy.solve` mapping to phase and result records.
Direct solver comparison checks plumbing. Synthetic absent beta, malformed tuples,
empty inputs and a known error field expose lost or misordered data.

```text
test_phase_concentrations_dataclass_fields
test_equilibrium_result_mapping_shapes
test_solve_matches_partitioning_outputs
test_solve_handles_beta_none
test_convert_to_result_rejects_malformed_tuple
test_empty_inputs_raise
test_error_field_propagated
```

### `particula/equilibria/tests/equilibria_test.py`

Keep `Equilibria` identity, rate and return paths. Stubs check mapping
application, invalid None results and aerosol ownership.

```text
test_init_stores_strategy
test_rate_returns_strategy_name
test_execute_returns_aerosol_instance
test_execute_applies_mapping_result
test_execute_raises_on_none_result
```

Keep call counting at zero and positive time, invalid time and substep rejection,
and sequence composition. These detect premature solves and wrong per-step time.

```text
test_sub_steps_calls_strategy_each_time_and_passes_dt[0.0]
test_sub_steps_calls_strategy_each_time_and_passes_dt[12.5]
test_invalid_time_rejects_before_equilibrium_solve[nan]
test_invalid_time_rejects_before_equilibrium_solve[inf]
test_invalid_sub_steps_raises
test_pipe_operator_returns_runnable_sequence
```

Keep missing inputs, a real liquid-vapor execution and supported result
attachments. Dictionary and attribute sources exercise distinct paths for lost
phase metadata.

```text
test_missing_partitioning_input_raises_attribute_error
test_liquid_vapor_partitioning_strategy_runs
test_phase_concentrations_result_is_attached
test_equilibrium_result_is_attached_and_attribute_inputs_used
test_object_with_phase_concentrations_attribute_is_attached
```

### `particula/equilibria/tests/partitioning_scientific_regressions_test.py`

Keep the ideal humidity provider. Raoult’s law with two unequal species detects
broadcast humidity.

```text
test_partitioning_properties_use_each_species_own_ideal_humidity
```

**Strengthen** with a new real BAT mixture. Inspect a missing beta beside a
populated beta, checking zero fill, water ordering and normalized allocations to
catch species leakage.

```text
test_bat_preserves_absent_and_occupied_beta_phases_together
```

Keep the nonvolatile objective budget with separate water-to-dry ratios in each
phase.

```text
test_partitioning_objective_counts_water_in_both_liquid_phases
```

**Strengthen** with two new families in `partitioning`. Check pure beta updates
below, at and above saturation. Approach the ideal trace liquid fraction of 1/4
from both sides and measure the tiny liquid pool separately so a carrier-dominated
sum cannot hide its loss.

```text
test_dry_partition_update_crosses_saturation_at_unit_activity[2.49]
test_dry_partition_update_crosses_saturation_at_unit_activity[2.5]
test_dry_partition_update_crosses_saturation_at_unit_activity[2.51]
test_trace_vapor_partitions_into_nonvolatile_carrier[guess0]
test_trace_vapor_partitions_into_nonvolatile_carrier[guess1]
```

Keep the dry single-species solve. The known excess over saturation checks actual
optimizer convergence in a populated alpha phase.

```text
test_dry_single_species_partitioning_leaves_saturated_vapor
```

### `particula/equilibria/tests/partitioning_test.py`

Keep hand-computed alpha and beta helper budgets, zero-denominator C* and missing
beta fill. Which phase is empty matters for column indexing.

```text
test_calculate_alpha_phase_basic_and_zero_water
test_calculate_beta_phase_basic_and_zero_water
test_calculate_cstar_zero_mass_weighted_returns_zero
test_get_properties_beta_none_zero_fill
```

Keep solver shape and finite-output checks, zero input, intercepted initial
guesses, length errors, domain checks and two-column rejection. They protect
optimizer setup separately from the numerical limits above.

```text
test_liquid_vapor_partitioning_regression_shapes_and_finiteness
test_liquid_vapor_partitioning_single_species_and_zero_concentration
test_partition_coefficient_guess_matches_length
test_partition_coefficient_guess_length_mismatch_raises
test_liquid_vapor_partitioning_rejects_negative_or_nonfinite_inputs
test_liquid_vapor_partitioning_rejects_wrong_column_count
```

### `particula/coupling/tests/cavity_replay_test.py`

Keep native cavity mapping, eight malformed exports and replay through restart.
Original face rates under permutation and reversal catch orientation, units and
topology errors. Host comparison catches replay and uptake drift.

```text
test_native_identity_and_orientation
test_malformed_native_export[units]
test_malformed_native_export[missing]
test_malformed_native_export[area]
test_malformed_native_export[orientation]
test_malformed_native_export[rate]
test_malformed_native_export[patch]
test_malformed_native_export[duplicate]
test_malformed_native_export[dt]
test_replay_refinement_restart_uptake[cpu]
test_replay_refinement_restart_uptake[cuda:0]
```

### `particula/coupling/tests/cloud_forcing_test.py`

Keep both wind signs in dry-mass GridRun, the uniform scalar invariant and the
particle walk. Unequal carriers and face conductance distinguish inlet unit errors
from incorrect density weighting in stratified air.

```text
test_open_dry_mass_budget_and_inlet_units[cpu--1]
test_open_dry_mass_budget_and_inlet_units[cpu-1]
test_open_dry_mass_budget_and_inlet_units[cuda:0--1]
test_open_dry_mass_budget_and_inlet_units[cuda:0-1]
test_well_mixed_scalar_and_face_conductance[cpu]
test_well_mixed_scalar_and_face_conductance[cuda:0]
test_physical_space_particle_walk_well_mixed[cpu]
test_physical_space_particle_walk_well_mixed[cuda:0]
```

### `particula/coupling/tests/coupling_scientific_regressions_test.py`

Keep FlowGrid coordinate anchors, closed vector areas and streamfunction
differences. These distinguish a shifted lid, flipped faces and nonconservative
signed transfers.

```text
test_grid_world_preserves_the_height_datum_and_fixed_lid
test_terrain_grid_faces_form_a_closed_oriented_surface
test_streamfunction_transfers_conserve_oriented_face_volume
```

Keep dune slope and physical diffusion length, the Briggs variance derivative in
StabilityMixing and spherical DustClass mass. They expose reference-coordinate
leakage, missing distance factors and diameter/radius confusion.

```text
test_dune_reference_air_uses_the_grid_slope
test_terrain_flow_interval_uses_physical_diffusion_distance
test_stability_mixing_matches_local_briggs_variance_derivative
test_dust_grain_mass_uses_diameter_and_cubic_scaling
```

### `particula/coupling/tests/grid_carrier_science_test.py`

Keep local dry-mass balance, face reciprocity, explicit inlet tables, settling CFL
and the tiny first-order sink. These isolate invalid geometry or units, wrong time
splitting and cancellation at small rate × time.

```text
test_fixed_dry_air_mass_requires_cellwise_flux_balance
test_validated_interval_rejects_nonreciprocal_turbulent_exchange
test_prepare_inlet_preserves_cell_specific_mixing_ratios
test_step_schedule_accounts_for_settling_in_compressed_layers
test_grid_uptake_resolves_weak_first_order_transfer
```

**Strengthen** host rejection in place. Compensating tracer errors leave a correct
global sum. GridRun must preserve both ledgers and live history and accept a
corrected retry exactly once.

```text
test_host_boundary_budget_closes_for_each_species_before_publication
```

**Strengthen** with a new three-cell GridRun control. Two reciprocal
quarter-volume exchanges bring seeds to the far cell only on the second step. The
three-second half-life exposes early uptake or a missing time factor on host and
CUDA.

```text
test_volume_exchange_precedes_uptake_over_the_full_interval[cpu]
test_volume_exchange_precedes_uptake_over_the_full_interval[cuda:0]
```

Keep unequal dry-mass donor and open-boundary ledgers plus periodic mixing over
two faces. Hand-propagated inventories distinguish directional losses from
outgoing CFL errors.

```text
test_host_grid_transport_balances_advection_mixing_and_open_boundaries
test_frame_limits_total_outgoing_fraction_across_two_faces
```

Keep direct grid_warp kernel controls for reciprocal volume exchange, occupied-bin
uptake and signed fate totals. Unequal volumes, an empty slot and cancelling
charges catch indexing errors independently of GridRun.

```text
test_warp_transport_diffuses_with_donor_concentrations[cpu]
test_warp_transport_diffuses_with_donor_concentrations[cuda:0]
test_warp_uptake_moves_mass_only_to_occupied_bins[cpu]
test_warp_uptake_moves_mass_only_to_occupied_bins[cuda:0]
test_warp_particle_totals_keep_signed_charge_and_mass_by_fate[cpu]
test_warp_particle_totals_keep_signed_charge_and_mass_by_fate[cuda:0]
```

### `particula/coupling/tests/grid_flow_test.py`

Keep FlowFactory, trajectory round trip and pressure-unit conversion. Known
uniform samples and the Pint availability branch protect construction and
capability errors.

```text
test_factory_and_trajectory
test_uniform_pressure_conversion
```

Keep GridRun translation, puff spread, host/native uptake and shortened replay.
Exact displacement, numerical variance, 2Kt and recorded interval volumes catch
clock and scale errors.

```text
test_periodic_translation_and_numerical_spread[cpu]
test_periodic_translation_and_numerical_spread[cuda:0]
test_diffusion_puff[cpu]
test_diffusion_puff[cuda:0]
test_native_and_host_contract[cpu]
test_native_and_host_contract[cuda:0]
test_short_intervals_and_replay[cpu]
test_short_intervals_and_replay[cuda:0]
```

Keep deposition restart, slice extrusion, Briggs widths and dune refinement. Check
fate inventories, dimensional invariance, both axes across six stability classes
and the continuous streamline separately.

```text
test_deposition_restart_and_escape[cpu]
test_deposition_restart_and_escape[cuda:0]
test_extruded_grid[cpu-xz]
test_extruded_grid[cpu-xy]
test_extruded_grid[cuda:0-xz]
test_extruded_grid[cuda:0-xy]
test_briggs_steady_grid[cpu-1-A]
test_briggs_steady_grid[cpu-1-B]
test_briggs_steady_grid[cpu-1-C]
test_briggs_steady_grid[cpu-1-D]
test_briggs_steady_grid[cpu-1-E]
test_briggs_steady_grid[cpu-1-F]
test_briggs_steady_grid[cpu-2-A]
test_briggs_steady_grid[cpu-2-B]
test_briggs_steady_grid[cpu-2-C]
test_briggs_steady_grid[cpu-2-D]
test_briggs_steady_grid[cpu-2-E]
test_briggs_steady_grid[cpu-2-F]
test_briggs_steady_grid[cuda:0-1-A]
test_briggs_steady_grid[cuda:0-1-B]
test_briggs_steady_grid[cuda:0-1-C]
test_briggs_steady_grid[cuda:0-1-D]
test_briggs_steady_grid[cuda:0-1-E]
test_briggs_steady_grid[cuda:0-1-F]
test_briggs_steady_grid[cuda:0-2-A]
test_briggs_steady_grid[cuda:0-2-B]
test_briggs_steady_grid[cuda:0-2-C]
test_briggs_steady_grid[cuda:0-2-D]
test_briggs_steady_grid[cuda:0-2-E]
test_briggs_steady_grid[cuda:0-2-F]
test_dune_refinement[cpu]
test_dune_refinement[cuda:0]
```

Keep full-array device parity, reused provider buffers and live resume.
Common-time snapshots and replay identity catch stale buffers or checkpoint
divergence, even with matching totals.

```text
test_full_array_cpu_cuda_parity
test_provider_reuses_buffer_and_host_error
test_live_step_replay_and_resume[cpu]
test_live_step_replay_and_resume[cuda:0]
```

Keep InventoryLayout round trips with unequal sample volumes and no particles.
Physical cell amounts reveal density/count confusion and empty-axis loss.

```text
test_native_inventory_round_trip_in_unequal_cells[sample_volume0]
test_native_inventory_round_trip_in_unequal_cells[sample_volume1]
test_native_inventory_round_trip_in_unequal_cells[sample_volume2]
test_gas_only_native_inventory_preserves_empty_particle_axes
```

### `particula/coupling/tests/kid_grid_test.py`

Keep KidFlow.interval against independently located face roots and knot times. A
step spanning the earliest reversal would use the wrong donor.

```text
test_exact_reversal_between_source_knots
```

### `particula/coupling/tests/particle_dispersion_test.py`

Keep Gaussian moments on two seeds, first-passage refinement, restart/reordering
and dune equilibrium. Five-standard-error moment checks, the absorbing law, exact
counter replay and cosine decay test different properties of ParticleDispersion.

```text
test_gaussian_puff_moments[cpu-1431]
test_gaussian_puff_moments[cpu-7781]
test_gaussian_puff_moments[cuda:0-1431]
test_gaussian_puff_moments[cuda:0-7781]
test_absorbing_first_passage_convergence[cpu]
test_absorbing_first_passage_convergence[cuda:0]
test_seeded_restart_reordering_and_zero_k[cpu]
test_seeded_restart_reordering_and_zero_k[cuda:0]
test_dune_equilibrium_and_refinement[cpu]
test_dune_equilibrium_and_refinement[cuda:0]
```

Keep invalid seeds and steps, reflected versus escaped paths, device replay and
face-only diffusion. Folded coordinates and nonzero face mixing catch boundary
mistakes. Reusing a seed checks reproducibility only.

```text
test_invalid_settings[-1-1]
test_invalid_settings[18446744073709551616-1]
test_invalid_settings[4-0]
test_invalid_settings[3-nan]
test_reflect_or_escape[cpu]
test_reflect_or_escape[cuda:0]
test_same_seed_device_agreement
test_constant_centers_variable_face_mixing[cpu]
test_constant_centers_variable_face_mixing[cuda:0]
```

### `particula/coupling/tests/prescribed_test.py`

Keep gaussian_plume flux integrals for A–F, the tabulated class D width and puff
moments. They separate missing ground images from wrong dispersion and advection.

```text
test_plume_flux[A]
test_plume_flux[B]
test_plume_flux[C]
test_plume_flux[D]
test_plume_flux[E]
test_plume_flux[F]
test_class_d_width
test_puff_moments
```

Keep exact impact and dune travel, finite pickup, invalid profiles, hemisphere
mass and Sounding columns. Time integrals and geometric budgets catch late
deposition or excess release while malformed inputs exercise preflight.

```text
test_flat_tracks_and_impact
test_dune_streamline_and_travel_time
test_pickup_budget_and_no_pickup
test_invalid_profiles_and_boundaries
test_top_hat_boundary_and_mass
test_read_sounding
```

### `particula/coupling/tests/sounding_sequence_test.py`

Keep ChangingSoundingFlow profile bends, opposing triangular transfers and parcel
replay. Independent vertical and time interpolation, signed area and integrated
tracks catch swapped axes or averaged reversals.

```text
test_vertical_then_time_interpolation[cpu]
test_vertical_then_time_interpolation[cuda:0]
test_reversal_transport_and_restart[cpu]
test_reversal_transport_and_restart[cuda:0]
test_parcel_replay_and_steady_dune[cpu]
test_parcel_replay_and_steady_dune[cuda:0]
```

Keep malformed times and CSV units, nonsteady dune divergence and coupled gust
restart. Input ordering, a uniform tracer and synchronized emission and dispersion
distinguish validation failures from clock drift.

```text
test_invalid_sounding_sequences
test_csv_order_and_column_units
test_nonsteady_dune_air_and_uniform_grid[cpu]
test_nonsteady_dune_air_and_uniform_grid[cuda:0]
test_changing_dune_with_emission_and_dispersion[cpu]
test_changing_dune_with_emission_and_dispersion[cuda:0]
```

### `particula/coupling/tests/surface_emission_test.py`

Keep SurfaceEmission binned and resolved dry mass through restart, exact threshold
integrals, capacity, tangency and internal knots. Bed exhaustion and patch area
expose double counting or missed gusts at coarse intervals.

```text
test_two_gust_inventory_and_restart[cpu-binned]
test_two_gust_inventory_and_restart[cpu-resolved]
test_two_gust_inventory_and_restart[cuda:0-binned]
test_two_gust_inventory_and_restart[cuda:0-resolved]
test_crossings_and_constant_control[winds0-0.0]
test_crossings_and_constant_control[winds1-6.0]
test_crossings_and_constant_control[winds2-1.3333333333333333]
test_capacity_and_multiple_patches
test_shear_tangent_at_midpoint
test_internal_wind_knot_and_patch_area
```

### `particula/experimental_design/tests/design_scientific_regressions_test.py`

Keep covariance_factor reconstruction, active contrast, inverse information and
conditional Gaussian score. Singular mixed units, missing rows, off-diagonal terms
and a nonzero training residual isolate distinct covariance errors.

```text
test_covariance_factor_preserves_singular_mixed_unit_covariance
test_cross_channel_contrast_uses_row_major_active_covariance
test_local_covariance_retains_off_diagonal_fit_uncertainty
test_heldout_gaussian_score_shifts_mean_after_training_residual
```

**Strengthen** the weighted line fit in place. Its known slope and intercept
predict 64/9 nm at the omitted time. Half the squared unit-variance residual
detects missing scoring or data leakage.

```text
test_fit_observations_uses_known_variances_on_training_rows
```

**Strengthen** with a new deficient fit. Repeated readings identify only the
offset sum. The mean and unit score reject a no-op and the singular Jacobian
precludes reporting finite parameter covariance.

```text
test_training_cannot_resolve_two_constant_offsets
```

Keep exchangeable ranks, tie multiplicity, Wilson bounds and stream separation in
power.py. Enumeration and unequal campaign counts detect permissive cutoffs,
understated uncertainty or calibration reuse.

```text
test_calibration_rejects_only_eligible_exchangeable_null_ranks
test_monte_carlo_tail_counts_every_tied_score_and_the_observation
test_qualifying_designs_check_the_upper_false_positive_bound
test_design_calibration_and_evaluation_use_distinct_random_streams
```

Keep detector rounding before censoring and nonlinear exposure integration.
Threshold and overlapping-window examples detect reversed operations and point
sampling.

```text
test_detector_applies_digitization_before_its_detection_threshold
test_prediction_averages_a_nonlinear_response_within_overlapping_exposures
```

### `particula/experimental_design/tests/design_test.py`

Keep exponential survival for three observers across backends, split-run replay
and detector covariance scopes. Known decay, run IDs and correlated channels catch
destructive snapshots and shared-noise mistakes.

```text
test_dilution_observers_and_exposures[numpy]
test_dilution_observers_and_exposures[cpu]
test_dilution_observers_and_exposures[cuda:0]
test_realizations_detached_and_partition_independent
test_covariance_scopes_counting_resolution_censoring
```

**Strengthen** analytical power in place. Power is the chance of rejecting under
the alternative. For independent unit-variance Gaussian scores shifted by 1.4 it
equals the upper tail beyond cutoff minus 1.4. With zero shift it should stay near
the 5% false-positive rate. Separate 25,000-campaign draws check calibration and
both truths conditional on the noise model.

```text
test_analytical_power_and_separate_validation
```

Keep joint GLS with missing and reordered observations, invalid grids and units,
block-diagonal equivalence and common-offset cancellation. Conditional variance
and physical differences expose row ordering and covariance mistakes.

```text
test_profiled_fits_masks_named_channels_and_conditional_holdout
test_invalid_grid_and_unit_mismatch
test_local_covariance_equivalent_to_joint_with_heldout_rows
test_physical_contrast_cancels_common_uncertainty
```

Keep calibrated CPC import, exposure counting, chamber binding and missing
prediction handling. Kelvin conversion, censored rows, exposure endpoints and
active masks exercise different measurement boundaries.

```text
test_native_measurement_transfer
test_count_exposure_and_campaign_gain
test_chamber_binding_preserves_exposure_and_covariance_order
test_missing_observation_may_have_undefined_prediction
```

Keep score_template_bank against hand-selected nuisance indices. Training ties,
two batch sizes and held-out replicates expose leakage and device-specific
indexing errors.

```text
test_template_bank_uses_training_and_preserves_batch_parity[numpy]
test_template_bank_uses_training_and_preserves_batch_parity[cpu]
test_template_bank_uses_training_and_preserves_batch_parity[cuda:0]
```
