# Particle, gas and utility test contracts

[Issue #1948](https://github.com/uncscode/particula/issues/1948) identified
40 files. Every one of the 836 cases on `f716763b` still runs. Fifteen new
cases and stronger assertions target faults that can survive unchanged
line and branch coverage.

| Scope | Pinned families / cases | Main families / cases | Revised families / cases |
| --- | --- | --- | --- |
| Particles | 115 / 244 | 115 / 244 | 116 / 246 |
| Particle strategies | 151 / 244 | 152 / 247 | 157 / 252 |
| Gas | 175 / 272 | 175 / 272 | 177 / 274 |
| Utilities | 67 / 67 | 69 / 73 | 72 / 79 |

A family is a test function or method before parameter expansion. Comparing
the Python definitions with collection found no uncollected tests at any
of the three revisions. No listed file moved or disappeared. Between
`4279f669` and main, `surface_strategies_test.py::test_molar_surface_strategy`
was replaced upstream. Its constructor smoke check survives in the molar
variant of `test_phase_mixing_uses_interpolated_species_tensions`. The
three variants also check the mixture. A fourth case checks update order.
In `validate_inputs_test.py`, four singleton and two array variants were
added upstream. These are the only changes to the pinned node list before
this patch.

Three new neighboring particle files on main ran in the broader suite. Keep
`activation_science_test.py` for named activities and CCN thresholds,
`composition_science_test.py` for trace fractions and sphere geometry and
`statistical_transport_science_test.py` for donor budgets, charge classes
and transfer to native particles. Their integration checks complement
the direct contracts below. They are outside the 40-file counts.

## Reproduce the checks

From the repository root on Linux with NumPy, SciPy, PyYAML, typing extensions,
Pint, pytest and coverage installed, save the selector list once before
switching revisions. Use the same list for each comparison.

```bash
mapfile -t files < <(sed -n 's/^### `\(particula\/.*_test.py\)`$/\1/p' scripts/test-audits/particle-gas-utility.md)
python -m pytest -Werror --collect-only -q "${files[@]}"
python -m coverage run --branch --source=particula -m pytest -Werror -ra "${files[@]}"
python -m coverage json --include='particula/particles/*,particula/gas/*,particula/util/*' --omit='*/tests/*'
python -m pytest -Werror -ra particula/{particles,gas,util}/tests
```

The pinned checkout was collected only. The selected cases passed on main
and after the change under Python 3.12. The revised selection also passed
on 3.13 and 3.14, with no skips. The final command passed 970 cases on
3.12. All checks here use the host CPU. The test for unsupported
radius PDFs verifies that transfer fails before Warp probes a device.
There is no CUDA, timing or hosted cost claim. The complete three-version
CI suites are unchanged.

Compare `executed_lines` and `executed_branches` as sets per implementation
file in the two Python 3.12 JSON reports. No entry was lost or gained.
These are combined hits for the 40 files across each package tree.

| Implementation | Lines hit | Branches hit |
| --- | --- | --- |
| particles | 2185 / 5134 | 576 / 1616 |
| gas | 628 / 677 | 97 / 118 |
| util | 278 / 362 | 85 / 128 |

The two builder files, utility conversion tests and particle activity factory,
surface factory, extensive population and slot management files also ran in
a Python 3.12 environment without Pint. Of these, 172 passed and 20 cases
that use Pint skipped. All 92 cases in the particle source and builder box
storage integration files passed with the regular project environment.

## Fault checks

On main, a request-count view into the first box's charge array changed
from `[1, 0]` during activation. The first write changed the second count.
Both free slots in the second box were filled, but the returned count for
that box was zero. The new overlap case failed on main and passes with
the count array included in the existing storage check. The CPU guide
example with separate buffers also passed.

Each row below describes one edit in a disposable copy. All 836 main
cases passed with each fault. Running the revised list with the same
fault failed the indicated check. The short names identify the exact
selectors below.

| Isolated change | Check that failed |
| --- | --- |
| Use box zero masses for every non-PDF mass density | Sparse boxes, both representations |
| Substitute mass fractions for molar activity on 2D input | Molar factory |
| Inflate converted surface tension by 1000 | Surface factory Kelvin radii |
| Use the first box's releasable count throughout | Local exhaustion policy |
| Replace population by an identical copy on preflight error | Later box rejection |
| Clear a rejected request count | Later box rejection |
| Drop gas concentrations below 1e-10 kg/m³ | Trace gas |
| Flatten converted array results | Offset conversion |
| Clip the exponent at 700 | Safe exponential |
| Divide through cancelling nonzero pairs | Reduced pair matrix |
| Omit the finite check after nonzero validation | Nonzero NaN |

Two additional edits already failed on main. Reusing first-box masses
for **inventory** failed six resolved storage cases. Rebinding population
before every preflight failed three successful activation cases. The new
checks additionally detect these faults, including the discrete inventory
and rejected write paths.

## Limits of this audit

The BAT wrapper and refractive-index checks share implementation assumptions with
their references. They do not independently qualify those physical models.
Builder rejection checks concern caller inputs. They do not promise rollback
of previously applied setters on a reusable builder.

Two observed utility edge cases remain separate implementation work.
For value and base both 1, `get_arbitrary_round` gives 0 for floor and 2
for ceil. With three timestamps, a 4 × 2 array and four headers,
`get_shape_check` returns a 2 × 4 array despite the time mismatch.
Neither result is used as a regression target here.

## Decisions and exact selectors

Append `::` and one line in a block to its file heading and quote the
result for pytest. Keep every listed case. The rationale for each group
covers its parameter variants. **Strengthen** identifies the additions
or the assertion changed in place. Parameter names in brackets are literal.

## Particles

### `particula/particles/tests/extensive_population_test.py`

**Strengthen** ParticleData bulk properties with distinct holes and
compositions at unequal volumes. Hand totals distinguish cross-box mixing from
double normalization. Keep the equal-density control for PDF quadrature and
both count representations.

```text
test_equal_densities_across_volumes[discrete]
test_equal_densities_across_volumes[particle_resolved]
test_equal_densities_across_volumes[continuous_pdf]
test_sparse_boxes_keep_separate_species_inventories[discrete]
test_sparse_boxes_keep_separate_species_inventories[particle_resolved]
```

Keep the legacy constructor and builder checks against buffer identity,
measured densities, invalid volumes and conflicting fields. They catch copying
and count versus density confusion at input.

```text
test_legacy_constructor_and_writable_alias
test_measured_density_and_ambiguous_builder_inputs[2000000.0-1/m^3]
test_measured_density_and_ambiguous_builder_inputs[2.0-1/cm^3]
test_direct_tagged_population_rejects_invalid_volume[0.0-discrete]
test_direct_tagged_population_rejects_invalid_volume[0.0-continuous_pdf]
test_direct_tagged_population_rejects_invalid_volume[0.0-particle_resolved]
test_direct_tagged_population_rejects_invalid_volume[-1.0-discrete]
test_direct_tagged_population_rejects_invalid_volume[-1.0-continuous_pdf]
test_direct_tagged_population_rejects_invalid_volume[-1.0-particle_resolved]
test_direct_tagged_population_rejects_invalid_volume[inf-discrete]
test_direct_tagged_population_rejects_invalid_volume[inf-continuous_pdf]
test_direct_tagged_population_rejects_invalid_volume[inf-particle_resolved]
test_direct_tagged_population_rejects_invalid_volume[nan-discrete]
test_direct_tagged_population_rejects_invalid_volume[nan-continuous_pdf]
test_direct_tagged_population_rejects_invalid_volume[nan-particle_resolved]
test_resolved_builder_density_and_count_conflict[True]
test_resolved_builder_density_and_count_conflict[False]
```

Keep set_slot_concentration_density checks against explicit new counts and
original storage. Current or replaced volumes, strided inputs, overflow and
unwritable destinations exercise separate staging failures.

```text
test_replace_slot_density_and_volume[discrete]
test_replace_slot_density_and_volume[particle_resolved]
test_replace_slot_density_and_volume[continuous_pdf]
test_replace_slot_density_at_current_volume
test_set_slot_density_stages_inputs
test_set_slot_density_rejects_without_mutation[slots0-volume0]
test_set_slot_density_rejects_without_mutation[slots1-1]
test_set_slot_density_rejects_without_mutation[slots2-volume2]
test_set_slot_density_rejects_without_mutation[slots3-volume3]
test_set_slot_density_rejects_without_mutation[slots4-volume4]
test_set_slot_density_rejects_without_mutation[slots5-2]
test_set_slot_density_rejects_without_mutation[slots6-2]
test_set_slot_density_rejects_without_mutation[slots7-2]
test_set_slot_density_rejects_without_mutation[slots8-2]
test_set_slot_density_rejects_without_mutation[slots9-True]
test_set_slot_density_rejects_unwritable_storage
```

### `particula/particles/tests/mixture_density_reference_test.py`

ParticleData.effective_density must give 1500 kg/m³ for equal volumes of two
materials and zero for the empty slot. Reconstruct sphere mass to distinguish
additive volumes from a mass-weighted average.

```text
test_equal_material_volumes_have_volume_weighted_density
```

### `particula/particles/tests/native_particle_storage_test.py`

Compare explicit ParticleData and preset constructors with fixed masses,
radii, charge, species order and count budgets. Different representations, box
counts and copies catch silent broadcasting, lost metadata and shared writes.

```text
test_explicit_mass_species_construction[discrete]
test_explicit_mass_species_construction[particle_resolved]
test_native_presets_retain_factory_configurations[False-False]
test_native_presets_retain_factory_configurations[False-True]
test_native_presets_retain_factory_configurations[True-False]
test_native_presets_retain_factory_configurations[True-True]
test_explicit_resolved_storage_and_copy[1-0.25]
test_explicit_resolved_storage_and_copy[1-1.0]
test_explicit_resolved_storage_and_copy[1-4.0]
test_explicit_resolved_storage_and_copy[2-0.25]
test_explicit_resolved_storage_and_copy[2-1.0]
test_explicit_resolved_storage_and_copy[2-4.0]
test_explicit_resolved_storage_and_copy[3-0.25]
test_explicit_resolved_storage_and_copy[3-1.0]
test_explicit_resolved_storage_and_copy[3-4.0]
test_explicit_radius_storage[discrete]
test_explicit_radius_storage[continuous_pdf]
test_native_bulk_property_successors
test_native_effective_density_successors[1]
test_native_effective_density_successors[3]
```

### `particula/particles/tests/particle_data_builder_test.py`

**Strengthen** ParticleDataBuilder by running SI cases without Pint. Keep
independent unit factors, inferred axes, explicit empty sizes, missing inputs
and dtype checks. These distinguish conversion errors from shape or schema
errors.

```text
TestParticleDataBuilderBasics::test_basic_build
TestParticleDataBuilderBasics::test_missing_masses_requires_counts
TestParticleDataBuilderBasics::test_missing_density_raises
TestParticleDataBuilderUnits::test_mass_units[value0-kg-1.0]
TestParticleDataBuilderUnits::test_mass_units[value1-g-0.001]
TestParticleDataBuilderUnits::test_mass_units[value2-ug-1e-09]
TestParticleDataBuilderUnits::test_mass_units[value3-ng-1e-12]
TestParticleDataBuilderUnits::test_density_units[value0-kg/m^3-1000.0]
TestParticleDataBuilderUnits::test_density_units[value1-g/cm^3-1000.0]
TestParticleDataBuilderUnits::test_volume_units[value0-m^3-1.0]
TestParticleDataBuilderUnits::test_volume_units[value1-cm^3-1e-06]
TestParticleDataBuilderUnits::test_volume_units[value2-L-0.001]
TestParticleDataBuilderUnits::test_concentration_units[value0-1/m^3-1.0]
TestParticleDataBuilderUnits::test_concentration_units[value1-1/cm^3-1000000.0]
TestParticleDataBuilderBatch::test_masses_2d_auto_batch
TestParticleDataBuilderBatch::test_concentration_1d_auto_batch
TestParticleDataBuilderBatch::test_charge_1d_auto_batch
TestParticleDataBuilderBatch::test_volume_scalar_broadcast
TestParticleDataBuilderZeroInit::test_zero_init_with_counts
TestParticleDataBuilderZeroInit::test_zero_init_requires_species
TestParticleDataBuilderZeroInit::test_zero_init_requires_density
TestParticleDataBuilderValidation::test_masses_shape_mismatch_with_counts
TestParticleDataBuilderValidation::test_particle_data_shape_validation_propagates
TestParticleDataBuilderValidation::test_invalid_unit_raises
TestParticleDataBuilderDtype::test_numeric_outputs_are_float64
```

### `particula/particles/tests/particle_data_initialization_test.py`

Check create_particle_data_from_radii and lognormal bins against sphere mass,
hand-integrated intervals and preset totals. Empty, minimum grid, SI,
converted and invalid inputs isolate grid loss, unit drift and aliasing.

```text
test_radius_mass_density_and_owned_arrays[discrete]
test_radius_mass_density_and_owned_arrays[continuous_pdf]
test_lognormal_defaults_number_and_mass[discrete]
test_lognormal_defaults_number_and_mass[continuous_pdf]
test_nonunit_binned_density_input[0.25-discrete]
test_nonunit_binned_density_input[0.25-continuous_pdf]
test_nonunit_binned_density_input[4.0-discrete]
test_nonunit_binned_density_input[4.0-continuous_pdf]
test_invalid_radius_inputs_do_not_mutate[kwargs0]
test_invalid_radius_inputs_do_not_mutate[kwargs1]
test_invalid_radius_inputs_do_not_mutate[kwargs2]
test_invalid_radius_inputs_do_not_mutate[kwargs3]
test_invalid_radius_inputs_do_not_mutate[kwargs4]
test_invalid_radius_inputs_do_not_mutate[kwargs5]
test_invalid_radius_inputs_do_not_mutate[kwargs6]
test_invalid_radius_inputs_do_not_mutate[kwargs7]
test_invalid_radius_inputs_do_not_mutate[kwargs8]
test_invalid_radius_inputs_do_not_mutate[kwargs9]
test_scalar_singleton_units_and_empty_discrete
test_empty_discrete
test_invalid_lognormal_inputs[kwargs0]
test_invalid_lognormal_inputs[kwargs1]
test_invalid_lognormal_inputs[kwargs2]
test_invalid_lognormal_inputs[kwargs3]
test_invalid_lognormal_inputs[kwargs4]
test_invalid_lognormal_inputs[kwargs5]
test_lognormal_explicit_unit_equivalence[discrete]
test_lognormal_explicit_unit_equivalence[continuous_pdf]
test_zero_pdf_retains_valid_grid
test_si_volume_keeps_supplied_precision
test_si_initializers_without_pint[discrete]
test_si_initializers_without_pint[continuous_pdf]
test_conversion_without_pint_is_explicit[kwargs0]
test_conversion_without_pint_is_explicit[kwargs1]
test_conversion_without_pint_is_explicit[kwargs2]
test_conversion_without_pint_is_explicit[kwargs3]
test_lognormal_minimum_grid_size[1-discrete]
test_lognormal_minimum_grid_size[1-continuous_pdf]
test_lognormal_minimum_grid_size[2-discrete]
test_lognormal_minimum_grid_size[2-continuous_pdf]
test_lognormal_minimum_grid_size[3-discrete]
test_lognormal_minimum_grid_size[3-continuous_pdf]
test_direct_two_bin_discrete_remains_supported
```

### `particula/particles/tests/particle_data_test.py`

Keep constructor and dimension checks for singleton and batched shapes. Wrong
field ranks and axis lengths must reject rather than broadcast.

```text
TestParticleDataInstantiation::test_valid_single_box
TestParticleDataInstantiation::test_valid_multi_box
TestParticleDataInstantiation::test_valid_single_particle
TestParticleDataInstantiation::test_valid_single_species
TestParticleDataInstantiation::test_attributes_accessible
TestParticleDataInstantiation::test_dimension_properties
TestParticleDataValidation::test_masses_not_3d
TestParticleDataValidation::test_concentration_shape_wrong_n_boxes
TestParticleDataValidation::test_concentration_shape_wrong_n_particles
TestParticleDataValidation::test_charge_shape_wrong_n_boxes
TestParticleDataValidation::test_charge_shape_wrong_n_particles
TestParticleDataValidation::test_volume_shape_mismatch
TestParticleDataValidation::test_density_not_1d
TestParticleDataValidation::test_n_species_mismatch
```

Keep per-member totals, additive-volume geometry and normalized fractions
against component sums. Empty and multi-species slots catch division by zero
and population weighting.

```text
TestParticleDataProperties::test_raw_weight_and_population_mass_are_distinct[0.25]
TestParticleDataProperties::test_raw_weight_and_population_mass_are_distinct[1.0]
TestParticleDataProperties::test_raw_weight_and_population_mass_are_distinct[4.0]
TestParticleDataProperties::test_radii_single_species
TestParticleDataProperties::test_radii_multi_species
TestParticleDataProperties::test_radii_zero_mass_returns_zero
TestParticleDataProperties::test_total_mass
TestParticleDataProperties::test_effective_density_single_species
TestParticleDataProperties::test_effective_density_multi_species
TestParticleDataProperties::test_effective_density_zero_mass
TestParticleDataProperties::test_mass_fractions_sum_to_one
TestParticleDataProperties::test_mass_fractions_zero_mass
```

Keep copy checks against saved values and independent storage. Equal initial
values alone miss a shared buffer.

```text
TestParticleDataCopy::test_copy_creates_independent_arrays
TestParticleDataCopy::test_copy_preserves_values
```

Keep the nonuniform PDF calculations against interval integrals to distinguish
a weighted product from a slot sum.

```text
test_proposed_nonuniform_radius_pdf_integral_is_not_slot_sum[0.25-18.0]
test_proposed_nonuniform_radius_pdf_integral_is_not_slot_sum[1.0-4.5]
test_proposed_nonuniform_radius_pdf_integral_is_not_slot_sum[4.0-1.125]
test_proposed_pdf_varying_species_mass_interval_products[0.25]
test_proposed_pdf_varying_species_mass_interval_products[1.0]
test_proposed_pdf_varying_species_mass_interval_products[4.0]
```

### `particula/particles/tests/particle_population_test.py`

Check ParticleData representation validation and builder tags against explicit
slot and PDF sums, wrong dtypes, broken grids and late invalid boxes. Retain
transfer rejection before any Warp probe so the CPU-only contract remains
tested.

```text
test_resolved_number_and_species_mass_density[0.25]
test_resolved_number_and_species_mass_density[1.0]
test_resolved_number_and_species_mass_density[4.0]
test_pmf_density_is_already_per_volume
test_pdf_nonuniform_radius_integrates_mass_times_pdf
test_pdf_inventory_does_not_form_species_weighted_product
test_post_mutation_wrong_dtype_rejects_read_only[masses]
test_post_mutation_wrong_dtype_rejects_read_only[population]
test_post_mutation_wrong_dtype_rejects_read_only[charge]
test_post_mutation_wrong_dtype_rejects_read_only[density]
test_post_mutation_wrong_dtype_rejects_read_only[volume]
test_pdf_grid_wrong_dtype_rejects_read_only
test_copy_and_post_mutation_validation
test_builder_kind_grid_and_volume
test_pdf_transfer_rejects_before_warp_probe
test_builder_rejects_concentration_units_for_kind[continuous_pdf-1/m^3]
test_builder_rejects_concentration_units_for_kind[particle_resolved-1/m^3]
test_one_bad_box_rejects_every_read_without_mutation
```

### `particula/particles/tests/population_scientific_regressions_test.py`

Keep lognormal PDF, PMF and sample checks against interval integrals,
log-radius weights and mode totals. Each representation assigns number
differently.

```text
test_lognormal_pdf_normalizes_each_mode_on_the_sampled_radius_interval
test_lognormal_pmf_matches_log_radius_weights_on_a_geometric_grid
test_lognormal_sample_allocates_number_weights_independent_of_mode_order
```

Keep sizer conversions against explicit linear and base-ten bin widths.
Irregular bins and diameter unit changes catch missing Jacobians.

```text
test_sizer_log_density_integrates_over_base_ten_bin_intervals
test_sizer_linear_density_preserves_count_in_each_irregular_bin
test_sizer_log_to_linear_density_obeys_diameter_unit_scaling
```

Keep the native initializer against the analytical third moment to detect mass
errors that preserve number.

```text
test_native_lognormal_inventory_matches_analytic_third_moment
```

Keep moving-bin and resolved distribution updates against signed species
budgets. Empty bins, depletion and a trace fraction catch clipping, accidental
slot removal and component loss.

```text
test_radius_moving_bins_balance_signed_mass_with_an_empty_bin
test_speciated_moving_bins_cap_only_the_depleted_species
test_resolved_monocomponent_evaporation_removes_only_depleted_slots
test_particle_mass_fractions_reconstruct_each_species_in_each_slot
```

### `particula/particles/tests/resolved_initialization_test.py`

Keep create_resolved_particle_data against count and density budgets. Unit
factors, input ranks, empty arrays and snapshots distinguish volume errors
from shape or ownership failures.

```text
test_counts_and_density_inventory[count-0.25]
test_counts_and_density_inventory[count-1.0]
test_counts_and_density_inventory[count-4.0]
test_counts_and_density_inventory[1/m^3-0.25]
test_counts_and_density_inventory[1/m^3-1.0]
test_counts_and_density_inventory[1/m^3-4.0]
test_counts_and_density_inventory[1/cm^3-0.25]
test_counts_and_density_inventory[1/cm^3-1.0]
test_counts_and_density_inventory[1/cm^3-4.0]
test_multibox_units_and_owned_broadcasts
test_singleton_mass_forms[2e-18]
test_singleton_mass_forms[masses1]
test_singleton_mass_forms[masses2]
test_singleton_mass_forms[masses3]
test_redundant_density_charge_and_empty_population
test_native_builder_successor_charge_shapes[None-expected0]
test_native_builder_successor_charge_shapes[charge1-expected1]
test_native_builder_successor_charge_shapes[charge2-expected2]
test_native_builder_successor_charge_shapes[charge3-expected3]
test_native_empty_population_with_array_charge
test_empty_population_requires_material_density
test_native_density_forms_and_empty_charge_rejection[2.0-1000.0]
test_native_density_forms_and_empty_charge_rejection[2.0-density1]
test_native_density_forms_and_empty_charge_rejection[2.0-density2]
test_native_density_forms_and_empty_charge_rejection[charge1-1000.0]
test_native_density_forms_and_empty_charge_rejection[charge1-density1]
test_native_density_forms_and_empty_charge_rejection[charge1-density2]
test_invalid_inputs_are_read_only[kwargs0]
test_invalid_inputs_are_read_only[kwargs1]
test_invalid_inputs_are_read_only[kwargs2]
test_invalid_inputs_are_read_only[kwargs3]
test_invalid_inputs_are_read_only[kwargs4]
test_invalid_inputs_are_read_only[kwargs5]
test_invalid_inputs_are_read_only[kwargs6]
test_invalid_inputs_are_read_only[kwargs7]
test_invalid_inputs_are_read_only[kwargs8]
test_invalid_inputs_are_read_only[kwargs9]
test_invalid_inputs_are_read_only[kwargs10]
```

Keep create_lognormal_resolved_particle_data checks against controlled samples
and RNG state. Missing conversions, overflow and invalid arguments must fail
before drawing. The large finite control catches excessive rejection.

```text
test_controlled_samples_have_unit_counts[0.25]
test_controlled_samples_have_unit_counts[1.0]
test_controlled_samples_have_unit_counts[4.0]
test_sample_defaults_and_existing_random_state
test_sample_rejection_precedes_rng[kwargs0]
test_sample_rejection_precedes_rng[kwargs1]
test_sample_rejection_precedes_rng[kwargs2]
test_sample_rejection_precedes_rng[kwargs3]
test_sample_rejection_precedes_rng[kwargs4]
test_sample_rejection_precedes_rng[kwargs5]
test_non_si_resolved_requires_pint[kwargs0]
test_non_si_resolved_requires_pint[kwargs1]
test_non_si_resolved_requires_pint[kwargs2]
test_non_si_resolved_requires_pint[kwargs3]
test_sample_missing_conversion_dependency_precedes_rng
test_overflowing_modal_total_rejects_before_sampling[False]
test_overflowing_modal_total_rejects_before_sampling[True]
test_large_finite_modal_total_remains_supported
```

## Particle strategies

### `particula/particles/tests/activity_builders_test.py`

Activity builders must preserve setter and dictionary inputs through ideal,
kappa and binary construction. Required keys, optional groups, warnings and
fluent identity have distinct failure paths. SI identity checks alone do not
prove unit conversion.

```text
test_build_ideal_activity_mass
test_build_ideal_activity_molar_parameter
test_build_ideal_activity_molar_dict
test_build_ideal_activity_molar_missing_parameters
test_build_kappa_parameter_activity_set_kappa
test_build_kappa_parameter_activity_set_density
test_build_kappa_parameter_activity_set_molar_mass
test_build_kappa_parameter_activity_set_water_index
test_build_kappa_parameter_activity_dict
test_activity_non_ideal_binary_builder_success_and_optional_group
test_activity_non_ideal_binary_builder_functional_group_list
test_activity_non_ideal_binary_builder_warns_on_units
test_activity_non_ideal_binary_builder_negative_oxygen2carbon_raises
test_activity_non_ideal_binary_builder_missing_required_on_build
test_activity_non_ideal_binary_builder_fluent_returns_self
test_activity_non_ideal_binary_builder_unit_conversion_mixins
test_activity_non_ideal_binary_builder_set_parameters_supports_units
test_activity_non_ideal_binary_builder_set_parameters_missing_required
```

### `particula/particles/tests/activity_factories_test.py`

**Strengthen** ActivityFactory by evaluating unequal mole ratios including
absent species. Keep strategy types, alias mapping, forwarded parameters and
unknown or incomplete requests to distinguish dispatch failures from mass
weighting.

```text
test_mass_ideal_strategy_no_parameters
test_molar_ideal_strategy_with_parameters
test_molar_factory_resolves_trace_and_absent_materials
test_kappa_parameter_strategy_with_parameters
test_activity_factory_non_ideal_binary_dispatch_returns_strategy
test_activity_factory_non_ideal_binary_optional_functional_group
test_activity_factory_non_ideal_binary_missing_required_param_raises
test_activity_factory_get_builders_includes_non_ideal_binary
test_activity_factory_binary_non_ideal_alias_dispatches
test_invalid_strategy_type
```

### `particula/particles/tests/activity_provider_test.py`

ActivityStrategy.neutral_activities must invoke custom pressure on the full
material array before selecting lanes. The override divides by ten and the
reversed target order catches premature slicing.

```text
test_custom_pressure_sees_all_material_before_selection
```

### `particula/particles/tests/activity_strategies_test.py`

Keep ActivityNonIdealBinary and BAT checks for array ranks, component limits,
material order and partial pressure. Shared BAT helpers detect wrapper drift
but cannot independently validate the model.

```text
test_activity_non_ideal_binary_array_consistency_with_bat
test_activity_non_ideal_binary_broadcast
test_activity_non_ideal_binary_high_dim_broadcast
test_activity_non_ideal_binary_get_name
test_activity_non_ideal_binary_partial_pressure
test_activity_non_ideal_binary_functional_group
test_activity_non_ideal_binary_invalid_shape_scalar
test_activity_non_ideal_binary_invalid_shape_wrong_last_dim
test_activity_non_ideal_binary_zero_total_moles
test_activity_non_ideal_binary_single_component_limit
test_bat_partial_pressure_preserves_material_axis
```

Keep ideal mass and mole strategies against normalized fractions. Single and
multiple species distinguish pure limits from weighting.

```text
test_molar_ideal_activity_single_species
test_molar_ideal_activity_multiple_species
test_mass_ideal_activity_single_species
test_mass_ideal_activity_multiple_species
```

Keep ActivityKappaParameter checks for water activity and particle axes.
Multi-particle inputs expose reductions across rows.

```text
test_kappa_parameter_activity_multiple_species
test_kappa_parameter_activity_multi_particles
```

### `particula/particles/tests/exhaustion_test.py`

**Strengthen** resolve_exhaustion with three policies in one call. Literal
free prefixes and release deficits distinguish immediate activation,
sufficient resampling and scaling fallback. Frozen controls and empty capacity
guard the planner boundary.

```text
test_strict_controls_defaults_and_frozen_records
test_policy_precedence_and_exact_diagnostics[controls0-2-3-0-0]
test_policy_precedence_and_exact_diagnostics[controls1-2-3-0-0]
test_policy_precedence_and_exact_diagnostics[controls2-3-1-2-1]
test_policy_precedence_and_exact_diagnostics[controls3-4-2-0-2]
test_policy_precedence_and_exact_diagnostics[controls4-3-1-2-1]
test_policy_precedence_and_exact_diagnostics[controls5-4-2-1-2]
test_exhaustion_policies_are_local_to_each_box
```

Keep sidecar validation against the exact dtype, index order, shape and
capacity constraints. Snapshots after disabled policies or a bad later box
catch writes before rejection. Mutating an input after success checks plan
detachment.

```text
test_both_disabled_exhaustion_fails_without_mutating_inputs
test_insufficient_resampling_without_scaling_fails_without_writes
test_later_invalid_box_blocks_earlier_resolution_and_mutation
test_sidecar_schema_validation[requested_count-value0-TypeError-numpy array]
test_sidecar_schema_validation[free_count-value1-TypeError-dtype int32]
test_sidecar_schema_validation[releasable-value2-ValueError-rank 1]
test_sidecar_schema_validation[indices-value3-ValueError-rank 2]
test_sidecar_value_validation[inputs0-matching box]
test_sidecar_value_validation[inputs1-requested_count must be nonnegative]
test_sidecar_value_validation[inputs2-free_count exceeds]
test_sidecar_value_validation[inputs3-requested_count exceeds]
test_sidecar_value_validation[inputs4-releasable_count exceeds]
test_sidecar_value_validation[inputs5-retaining one slot]
test_sidecar_value_validation[inputs6-out-of-range]
test_sidecar_value_validation[inputs7-strictly ascending]
test_sidecar_value_validation[inputs8-unused suffix]
test_resolver_type_and_empty_capacity_cases
test_activation_tuple_is_independent_of_sidecar_after_resolution
```

Keep get_weighted_inventory against float64 sums of counts, species mass and
signed charge, with division by volume only for densities. Empty, malformed
and overflowing inputs distinguish valid zeros from invalid totals.

```text
test_weighted_inventory_matches_float64_oracle_and_is_immutable
test_weighted_inventory_accepts_lists_and_zero_particles
test_weighted_inventory_rejects_invalid_shapes_and_values[masses0-weights0-charge0-volume0-masses]
test_weighted_inventory_rejects_invalid_shapes_and_values[masses1-weights1-charge1-volume1-weights]
test_weighted_inventory_rejects_invalid_shapes_and_values[masses2-weights2-charge2-volume2-charge]
test_weighted_inventory_rejects_invalid_shapes_and_values[masses3-weights3-charge3-volume3-volume]
test_weighted_inventory_rejects_invalid_shapes_and_values[masses4-weights4-charge4-volume4-positive]
test_weighted_inventory_rejects_invalid_shapes_and_values[masses5-weights5-charge5-volume5-finite]
test_weighted_inventory_rejects_invalid_shapes_and_values[masses6-weights6-charge6-volume6-weights must contain only finite values]
test_weighted_inventory_rejects_invalid_shapes_and_values[masses7-weights7-charge7-volume7-charge must contain only finite values]
test_weighted_inventory_rejects_invalid_shapes_and_values[masses8-weights8-charge8-volume8-finite]
test_weighted_inventory_rejects_invalid_shapes_and_values[masses9-weights9-charge9-volume9-masses must be nonnegative]
test_weighted_inventory_rejects_invalid_shapes_and_values[masses10-weights10-charge10-volume10-weights must be nonnegative]
test_weighted_inventory_rejects_overflowing_reduction
```

Keep plan_resampling against deterministic indices and conserved totals.
Multi-box, zero-release and deferred scaling cases catch changes to unselected
slots.

```text
test_resampling_plan_is_deterministic_detached_and_conservative
test_resampling_multibox_and_zero_release_are_fixed_capacity
test_resampling_skips_valid_scaling_deferred_p1_rows
```

Keep planning and apply_resampling rejection checks against snapshots and
original plan fields. Aliases, stale source values and forged replacements can
corrupt an earlier box even when release counts are correct.

```text
test_resampling_rejects_malformed_scaling_deferred_p1_rows[scaling0]
test_resampling_rejects_malformed_scaling_deferred_p1_rows[scaling1]
test_resampling_rejects_aliased_writable_particle_fields[charge]
test_resampling_rejects_aliased_writable_particle_fields[volume]
test_resampling_rejects_invalid_state_and_atomic_later_plan_failure
test_resampling_apply_rejects_stale_active_slots_without_mutation
test_resampling_apply_rejects_stale_source_and_forged_replacement
test_resampling_apply_rejects_stale_source_sidecars_without_mutation[concentration]
test_resampling_apply_rejects_stale_source_sidecars_without_mutation[charge]
```

Keep _riemer_diversity and equal-stratum checks against known mixing states
and independently weighted output. Bulk conservation alone cannot detect a
redistribution among particles.

```text
test_riemer_diversity_uses_particle_mixing_not_bulk_inventory
test_resampling_equal_strata_matches_independent_weighted_oracle
```

Keep malformed bounds, inconsistent release counts and overlapping plans
against explicit rejection and unchanged state. These probe different
validation stages before apply.

```text
test_resampling_rejects_non_exact_or_nonfinite_diagnostic_bounds[0]
test_resampling_rejects_non_exact_or_nonfinite_diagnostic_bounds[0.0]
test_resampling_rejects_non_exact_or_nonfinite_diagnostic_bounds[nan]
test_resampling_rejects_non_exact_or_nonfinite_diagnostic_bounds[inf]
test_resampling_rejects_non_exact_or_nonfinite_diagnostic_bounds[-1.0]
test_resampling_rejects_malformed_p1_record_without_mutation
test_resampling_rejects_p1_release_count_above_requested
test_resampling_apply_rejects_overlapping_plan_without_mutation
```

Keep apply_representative_volume_scaling against literal populations, demand,
volumes and scale outputs. Unselected rows and factors of one require exact
preservation.

```text
test_representative_volume_scaling_scales_only_selected_rows
test_representative_volume_scaling_no_selected_rows_writes_diagnostic_only[demand0-flags0]
test_representative_volume_scaling_no_selected_rows_writes_diagnostic_only[demand1-flags1]
test_representative_volume_scaling_selected_unity_scale_is_exact_noop
```

Keep scaling rejection for a bad later volume or loss of an active weight.
Both cases compare bytes for the five particle arrays, demand and resolved
scale to catch partial writes. The invalid-volume case also checks flags,
requested scale and both lower bounds.

```text
test_representative_volume_scaling_rejects_invalid_volume_atomically
test_representative_volume_scaling_rejects_zeroing_active_slot_atomically
```

Keep intensive number, mass, charge and surface checks against pre-scaling
values. Empty boxes test whether the operation invents counts.

```text
test_representative_volume_scaling_preserves_intensities_and_surface
test_representative_volume_scaling_accepts_empty_boxes
```

Keep factor bounds, sidecar schema, alias and capacity checks against
preflight exceptions. Separate invalid layouts can bypass different guards.

```text
test_representative_volume_scaling_rejects_factor_bounds_atomically
test_representative_volume_scaling_rejects_sidecar_schema_atomically[provisional_source_demand-replacement0-TypeError-numpy array]
test_representative_volume_scaling_rejects_sidecar_schema_atomically[scaling_required-replacement1-TypeError-dtype]
test_representative_volume_scaling_rejects_sidecar_schema_atomically[requested_scale-replacement2-ValueError-rank 1]
test_representative_volume_scaling_rejects_sidecar_schema_atomically[minimum_scale-replacement3-ValueError-shape]
test_representative_volume_scaling_rejects_aliases_atomically[demand]
test_representative_volume_scaling_rejects_aliases_atomically[requested]
test_representative_volume_scaling_rejects_aliases_atomically[volume]
test_representative_volume_scaling_rejects_zero_capacity[masses0-particle capacity]
test_representative_volume_scaling_rejects_zero_capacity[masses1-species capacity]
```

Keep sparse, empty and full resampling fixtures against direct sums and
explicit release indices. Highest-slot release and over-capacity rejection
catch off-by-one writes.

```text
test_resampling_sparse_source_fixture_and_highest_release_conserve
test_resampling_all_inactive_zero_request_is_exact_noop
test_resampling_full_capacity_and_over_capacity_plan_rejection
```

**Strengthen** the scaling commit against 11 particles, 7 elementary charges
and 2 m³ in the selected box. Check each species and the isolated source
density. Multiplying counts by volume would incorrectly apply the scale twice.

```text
test_representative_scaling_source_fixture_uses_volume_ledger
```

Keep the direct moment comparisons after resampling. Exact mass conservation
does not imply exact surface area or mean radius.

```text
test_resampling_moment_diagnostics_remain_separate_from_inventory
```

### `particula/particles/tests/slot_management_test.py`

Keep get_slot_diagnostics against literal active masks, counts and ascending
free indices. Empty dimensions, integer overflow, contradictory slots and
corrupted shapes must be distinguished. Freshness and package export checks
cover separate API guarantees.

```text
test_get_slot_diagnostics_classifies_active_and_free_slots[masses0-concentration0-charge0-1]
test_get_slot_diagnostics_classifies_active_and_free_slots[masses1-concentration1-charge1-1]
test_get_slot_diagnostics_classifies_active_and_free_slots[masses2-concentration2-charge2-0]
test_get_slot_diagnostics_rejects_invalid_slot_states[masses0-concentration0-charge0]
test_get_slot_diagnostics_rejects_invalid_slot_states[masses1-concentration1-charge1]
test_get_slot_diagnostics_rejects_invalid_slot_states[masses2-concentration2-charge2]
test_get_slot_diagnostics_rejects_invalid_slot_states[masses3-concentration3-charge3]
test_get_slot_diagnostics_rejects_invalid_slot_states[masses4-concentration4-charge4]
test_get_slot_diagnostics_rejects_invalid_slot_states[masses5-concentration5-charge5]
test_get_slot_diagnostics_rejects_invalid_slot_states[masses6-concentration6-charge6]
test_get_slot_diagnostics_rejects_invalid_slot_states[masses7-concentration7-charge7]
test_get_slot_diagnostics_rejects_invalid_slot_states[masses8-concentration8-charge8]
test_get_slot_diagnostics_rejects_invalid_slot_states[masses9-concentration9-charge9]
test_get_slot_diagnostics_rejects_invalid_slot_states[masses10-concentration10-charge10]
test_get_slot_diagnostics_rejects_invalid_slot_states[masses11-concentration11-charge11]
test_get_slot_diagnostics_handles_zero_species_slots
test_get_slot_diagnostics_accumulates_integer_masses_as_float64
test_get_slot_diagnostics_rejects_finite_mass_lanes_with_infinite_total
test_get_slot_diagnostics_rejects_mutated_field_shape_mismatches[concentration]
test_get_slot_diagnostics_rejects_mutated_field_shape_mismatches[charge]
test_get_slot_diagnostics_returns_ordered_fixed_shape_sidecars
test_get_slot_diagnostics_handles_full_and_zero_slot_boxes
test_get_slot_diagnostics_is_read_only_and_returns_fresh_arrays
test_get_slot_diagnostics_is_exported_through_particles_package
```

Keep activate_slots against literal sparse destination arrays, zero and full
prefixes, empty capacities and type rejection. Single and multiple boxes
distinguish prefix mapping from a global fill.

```text
test_activate_slots_zero_prefix_is_exact_no_op
test_activate_slots_maps_sparse_multi_box_requests_to_free_slots
test_activate_slots_fills_exact_free_capacity_and_produces_active_slots
test_activate_slots_accepts_empty_request_capacity_without_writes
test_activate_slots_accepts_zero_particle_capacity_without_writes
test_activate_slots_rejects_invalid_data_before_field_access[None]
test_activate_slots_rejects_invalid_data_before_field_access[invalid_data1]
```

**Strengthen** activate_slots by clearing a middle slot and requesting another
insertion. The surviving neighbors and unused tail expose stale free indices
and compaction.

```text
test_activate_slots_reuses_cleared_slot_before_unused_tail
```

**Strengthen** _validate_preflight against aliased counts and an invalid later
record. Check all live particle field identities and all nine input arrays. A
correct exception can still conceal a mutation.

```text
test_activate_slots_rejects_counts_sharing_destination_storage
test_activate_slots_preflight_is_atomic_for_later_box_failure
```

Keep _validate_destinations against overlapping writable and protected fields.
Each pair can create a distinct unintended write.

```text
test_activate_slots_rejects_overlapping_mutable_destinations_atomically[masses-concentration]
test_activate_slots_rejects_overlapping_mutable_destinations_atomically[masses-charge]
test_activate_slots_rejects_overlapping_mutable_destinations_atomically[concentration-charge]
test_activate_slots_rejects_overlapping_protected_storage_atomically[masses-density]
test_activate_slots_rejects_overlapping_protected_storage_atomically[masses-volume]
test_activate_slots_rejects_overlapping_protected_storage_atomically[concentration-density]
test_activate_slots_rejects_overlapping_protected_storage_atomically[concentration-volume]
test_activate_slots_rejects_overlapping_protected_storage_atomically[charge-density]
test_activate_slots_rejects_overlapping_protected_storage_atomically[charge-volume]
```

Keep prefix-only reads against invalid unused tails. A zero prefix and a
partially filled prefix have different iteration bounds.

```text
test_activate_slots_ignores_invalid_request_tail
test_activate_slots_ignores_invalid_tail_for_zero_prefix
```

Keep representative request and destination pairs, including partial views.
Identity checks alone miss shared storage. The cases cover each field but
do not exercise every pairing.

```text
test_activate_slots_rejects_aliases_and_preserves_destinations
test_activate_slots_rejects_each_request_destination_alias[request_masses-masses]
test_activate_slots_rejects_each_request_destination_alias[request_concentration-charge]
test_activate_slots_rejects_each_request_destination_alias[request_charge-concentration]
test_activate_slots_rejects_partially_overlapping_request_views[request_masses-masses]
test_activate_slots_rejects_partially_overlapping_request_views[request_concentration-concentration]
test_activate_slots_rejects_partially_overlapping_request_views[request_charge-charge]
```

Keep _validate_requests against invalid counts, field types, shapes and ranks.
These guard indexing before any record can be selected.

```text
test_activate_slots_rejects_invalid_requested_count_schema_atomically[requested_counts0]
test_activate_slots_rejects_invalid_requested_count_schema_atomically[requested_counts1]
test_activate_slots_rejects_invalid_requested_count_schema_atomically[requested_counts2]
test_activate_slots_rejects_invalid_requested_count_schema_atomically[requested_counts3]
test_activate_slots_rejects_invalid_requested_count_schema_atomically[requested_counts4]
test_activate_slots_rejects_invalid_request_schema_atomically
test_activate_slots_rejects_non_array_or_wrong_rank_requests_atomically[None-request_concentration0-request_charge0]
test_activate_slots_rejects_non_array_or_wrong_rank_requests_atomically[request_masses1-request_concentration1-request_charge1]
test_activate_slots_rejects_non_array_or_wrong_rank_requests_atomically[request_masses2-request_concentration2-request_charge2]
test_activate_slots_rejects_non_array_or_wrong_rank_requests_atomically[request_masses3-request_concentration3-request_charge3]
```

**Strengthen** record validation against invalid masses, weights and charges
with full snapshots. Nonfinite totals can arise even from finite lanes.

```text
test_activate_slots_rejects_invalid_selected_prefix_atomically[request_masses0-request_concentration0-request_charge0]
test_activate_slots_rejects_invalid_selected_prefix_atomically[request_masses1-request_concentration1-request_charge1]
test_activate_slots_rejects_invalid_selected_prefix_atomically[request_masses2-request_concentration2-request_charge2]
test_activate_slots_rejects_invalid_selected_prefix_atomically[request_masses3-request_concentration3-request_charge3]
test_activate_slots_rejects_invalid_selected_prefix_atomically[request_masses4-request_concentration4-request_charge4]
test_activate_slots_rejects_invalid_selected_prefix_atomically[request_masses5-request_concentration5-request_charge5]
test_activate_slots_rejects_invalid_selected_prefix_atomically[request_masses6-request_concentration6-request_charge6]
test_activate_slots_rejects_invalid_selected_prefix_atomically[request_masses7-request_concentration7-request_charge7]
```

Keep destination schema and existing-state rejection against explicit shape,
writability, dtype and diagnostic errors. These can fail before inspecting the
request.

```text
test_activate_slots_rejects_destination_dtype_and_shape_mutations[masses]
test_activate_slots_rejects_destination_dtype_and_shape_mutations[concentration]
test_activate_slots_rejects_destination_dtype_and_shape_mutations[charge]
test_activate_slots_propagates_invalid_existing_slot_state
test_activate_slots_rejects_read_only_destination_schema[masses]
test_activate_slots_rejects_read_only_destination_schema[concentration]
test_activate_slots_rejects_read_only_destination_schema[charge]
test_activate_slots_rejects_each_non_float64_destination_atomically[masses]
test_activate_slots_rejects_each_non_float64_destination_atomically[concentration]
test_activate_slots_rejects_each_non_float64_destination_atomically[charge]
```

**Strengthen** free-capacity rejection with every request and particle field
checked after failure. Both a later full box and a zero-slot box must preserve
prefix lengths. Clearing the rejected count passed all 82 slot cases before
this change and now fails both cases.

```text
test_activate_slots_rejects_later_box_capacity_without_partial_write
test_activate_slots_rejects_positive_request_with_zero_particle_capacity
```

### `particula/particles/tests/surface_builders_test.py`

Check each surface builder's required setters, SI values and optional tables.
Construction and missing-key errors distinguish the molar mass requirement
from mass and volume strategies.

```text
test_build_surface_strategy_molar_dict
test_build_surface_strategy_molar_missing_parameters
test_build_surface_strategy_mass_dict
test_build_surface_strategy_mass_missing_parameters
test_build_surface_strategy_volume_dict
test_build_surface_strategy_volume_missing_parameters
test_build_surface_strategy_phase_index
test_optional_tables_not_required
```

### `particula/particles/tests/surface_factories_test.py`

**Strengthen** SurfaceFactory with mN/m input and two molar volumes. Compare
Kelvin radii times RT with capillary work. Keep each key, forwarded arrays and
unknown-key errors because direct strategy tests bypass dispatch.

```text
test_surface_molar_with_parameters
test_surface_factory_converts_tensions_before_kelvin_calculation
test_surface_mass_with_parameters
test_surface_volume_with_parameters
test_invalid_strategy_type
```

### `particula/particles/tests/surface_strategies_test.py`

Keep effective_surface_tension against hand-interpolated phase mixtures and
temperature-dependent membership. Changing temperature must precede weighting.

```text
test_phase_mixing_uses_interpolated_species_tensions[SurfaceStrategyMass-0.055]
test_phase_mixing_uses_interpolated_species_tensions[SurfaceStrategyMolar-0.06]
test_phase_mixing_uses_interpolated_species_tensions[SurfaceStrategyVolume-0.052]
test_temperature_update_precedes_phase_selection
```

**Strengthen** kelvin_radius and kelvin_term against 298 K midpoint tensions,
the gas constant and the curvature exponential. Keep mass, volume and molar
paths to catch stale tables and strategy-specific errors.

```text
test_molar_strategy_update_surface_tension
test_mass_surface_strategy
test_volume_surface_strategy
test_molar_surface_strategy_scalar_input
```

Keep phase helpers against grouped weighted means and the empty-phase
arithmetic fallback. Multiple rows distinguish independent compositions from
pooled weights.

```text
test_surface_strategy_phase_index
test_surface_strategy_multi_phase_mixing
test_weighted_average_by_phase_helper
test_helper_shape_management
test_weighted_average_by_phase_multi_bin
test_weighted_average_by_phase_zero_weight_fallback
```

Keep table interpolation and update checks for scalar and species tables.
Direct interpolation parity checks forwarding, while the earlier midpoint
cases provide independent values.

```text
test_update_surface_tension_1d_table
test_interp_surface_tension_helper
```

Keep the asymmetric, square and broadcast cases against row-specific mixtures.
A silent transpose can pass shape checks on square data.

```text
test_surface_mixing_preserves_independent_particle_composition[mass]
test_surface_mixing_preserves_independent_particle_composition[volume]
test_surface_mixing_preserves_independent_particle_composition[molar]
test_square_weight_matrix_keeps_particle_and_species_axes
test_row_tension_broadcasts_with_single_composition[1-SurfaceStrategyMass]
test_row_tension_broadcasts_with_single_composition[1-SurfaceStrategyMolar]
test_row_tension_broadcasts_with_single_composition[1-SurfaceStrategyVolume]
test_row_tension_broadcasts_with_single_composition[2-SurfaceStrategyMass]
test_row_tension_broadcasts_with_single_composition[2-SurfaceStrategyMolar]
test_row_tension_broadcasts_with_single_composition[2-SurfaceStrategyVolume]
```

## Gas

### `particula/gas/tests/environment_data_test.py`

Keep EnvironmentData shape, dtype and full-gas order against explicit box and
lane arrays. The inert lane guards against filtering by partitioning flags.

```text
test_environment_data_valid_single_box_coerces_float64
test_full_order_ratio_with_unequal_particle_width_fixture[mask0]
test_full_order_ratio_with_unequal_particle_width_fixture[mask1]
test_environment_data_n_boxes_property
test_environment_data_valid_multi_box_preserves_expected_shapes
test_environment_data_coerces_list_and_tuple_inputs_to_float64
```

Keep constructor rejection against rank, coercion, size, sign and finite-value
constraints. Snapshots check input preservation and supersaturation
distinguishes a ratio from a bounded fraction.

```text
test_environment_data_temperature_invalid_dimensionality_raises_value_error[298.15]
test_environment_data_temperature_invalid_dimensionality_raises_value_error[None]
test_environment_data_temperature_invalid_dimensionality_raises_value_error[temperature2]
test_environment_data_pressure_invalid_dimensionality_raises_value_error[101325.0]
test_environment_data_pressure_invalid_dimensionality_raises_value_error[None]
test_environment_data_pressure_invalid_dimensionality_raises_value_error[pressure2]
test_environment_data_saturation_ratio_invalid_dimensionality_raises_value_error[1.0]
test_environment_data_saturation_ratio_invalid_dimensionality_raises_value_error[None]
test_environment_data_saturation_ratio_invalid_dimensionality_raises_value_error[saturation_ratio2]
test_environment_data_saturation_ratio_invalid_dimensionality_raises_value_error[saturation_ratio3]
test_environment_data_temperature_pressure_length_mismatch_raises_value_error
test_environment_data_saturation_ratio_box_count_mismatch_raises_value_error
test_environment_data_zero_box_inputs_raise_value_error[saturation_ratio0]
test_environment_data_zero_box_inputs_raise_value_error[saturation_ratio1]
test_environment_data_invalid_coercion_raises_value_error[temperature-temperature0-pressure0-saturation_ratio0]
test_environment_data_invalid_coercion_raises_value_error[pressure-temperature1-pressure1-saturation_ratio1]
test_environment_data_invalid_coercion_raises_value_error[saturation_ratio-temperature2-pressure2-saturation_ratio2]
test_environment_data_nonfinite_temperature_raises_value_error[nan]
test_environment_data_nonfinite_temperature_raises_value_error[inf]
test_environment_data_nonfinite_temperature_raises_value_error[-inf]
test_environment_data_nonfinite_pressure_raises_value_error[nan]
test_environment_data_nonfinite_pressure_raises_value_error[inf]
test_environment_data_nonfinite_pressure_raises_value_error[-inf]
test_environment_data_nonfinite_saturation_ratio_raises_value_error[nan]
test_environment_data_nonfinite_saturation_ratio_raises_value_error[inf]
test_environment_data_nonfinite_saturation_ratio_raises_value_error[-inf]
test_environment_data_nonpositive_temperature_raises_value_error[0.0]
test_environment_data_nonpositive_temperature_raises_value_error[-1.0]
test_environment_data_nonpositive_pressure_raises_value_error[0.0]
test_environment_data_nonpositive_pressure_raises_value_error[-1.0]
test_environment_data_rejection_preserves_caller_arrays[nan-temperature]
test_environment_data_rejection_preserves_caller_arrays[nan-pressure]
test_environment_data_rejection_preserves_caller_arrays[inf-temperature]
test_environment_data_rejection_preserves_caller_arrays[inf-pressure]
test_environment_data_rejection_preserves_caller_arrays[0.0-temperature]
test_environment_data_rejection_preserves_caller_arrays[0.0-pressure]
test_environment_data_rejection_preserves_caller_arrays[-1.0-temperature]
test_environment_data_rejection_preserves_caller_arrays[-1.0-pressure]
test_environment_data_negative_saturation_ratio_raises_value_error[-1.0]
test_environment_data_negative_saturation_ratio_raises_value_error[-1e-06]
test_environment_data_supersaturation_values_above_one_are_valid
```

Keep storage, zero-species, copy and export checks against original values and
object identities. A valid shape cannot prove independent storage.

```text
test_environment_data_valid_inputs_preserve_float64_values
test_environment_data_constructor_copies_caller_owned_arrays
test_environment_data_zero_species_saturation_ratio_is_allowed
test_environment_data_copy_creates_independent_arrays
test_environment_data_copy_mutation_does_not_change_source
test_environment_data_comparison_uses_identity_semantics
test_environment_data_is_exported_from_particula_gas
```

### `particula/gas/tests/gas_data_builder_test.py`

**Strengthen** GasDataBuilder with two temperatures, three named species and a
nonpartitioning middle lane. Independent nmol/m³ totals determine saturation
ratios. Keep SI cases without Pint, converted cases with Pint, broadcast,
missing-field, dtype and validation tests.

```text
test_trace_gas_units_and_saturation_follow_species_order
TestGasDataBuilderBasics::test_build_valid_single_box
TestGasDataBuilderBasics::test_fluent_chaining
TestGasDataBuilderBasics::test_multi_box_build
TestGasDataBuilderUnits::test_molar_mass_units[value0-g/mol-0.018]
TestGasDataBuilderUnits::test_molar_mass_units[value1-kg/mol-0.018]
TestGasDataBuilderUnits::test_concentration_units[value0-g/m^3-0.001]
TestGasDataBuilderUnits::test_concentration_units[value1-kg/m^3-1e-06]
TestGasDataBuilderBatch::test_1d_concentration_gets_batch_dim
TestGasDataBuilderBatch::test_2d_concentration_unchanged
TestGasDataBuilderBatch::test_n_boxes_broadcasts_1d
TestGasDataBuilderValidation::test_missing_names_raises
TestGasDataBuilderValidation::test_missing_molar_mass_raises
TestGasDataBuilderValidation::test_missing_concentration_raises
TestGasDataBuilderValidation::test_missing_partitioning_raises
TestGasDataBuilderValidation::test_negative_molar_mass_raises
TestGasDataBuilderValidation::test_zero_molar_mass_raises
TestGasDataBuilderValidation::test_negative_concentration_raises
TestGasDataBuilderValidation::test_molar_mass_not_1d_raises
TestGasDataBuilderValidation::test_concentration_3d_raises
TestGasDataBuilderValidation::test_partitioning_not_1d_raises
TestGasDataBuilderValidation::test_invalid_unit_raises
TestGasDataBuilderDtype::test_numeric_outputs_are_float64
TestGasDataBuilderDtype::test_partitioning_is_bool
TestGasDataBuilderDtype::test_int_input_converted_to_float
```

### `particula/gas/tests/gas_data_test.py`

Keep GasData construction against literal bridge values and native axes.
Invalid widths, boolean conversion, empty names and dimension properties
distinguish storage errors from metadata errors.

```text
test_native_storage_preserves_bridge_fields[partitioning0-1-False]
test_native_storage_preserves_bridge_fields[partitioning0-3-False]
test_native_storage_preserves_bridge_fields[partitioning0-3-True]
test_native_storage_preserves_bridge_fields[partitioning0-5-False]
test_native_storage_preserves_bridge_fields[partitioning0-5-True]
test_native_storage_preserves_bridge_fields[partitioning1-1-False]
test_native_storage_preserves_bridge_fields[partitioning1-3-False]
test_native_storage_preserves_bridge_fields[partitioning1-3-True]
test_native_storage_preserves_bridge_fields[partitioning1-5-False]
test_native_storage_preserves_bridge_fields[partitioning1-5-True]
test_native_storage_preserves_bridge_fields[partitioning2-1-False]
test_native_storage_preserves_bridge_fields[partitioning2-3-False]
test_native_storage_preserves_bridge_fields[partitioning2-3-True]
test_native_storage_preserves_bridge_fields[partitioning2-5-False]
test_native_storage_preserves_bridge_fields[partitioning2-5-True]
test_native_storage_preserves_bridge_fields[partitioning3-1-False]
test_native_storage_preserves_bridge_fields[partitioning3-3-False]
test_native_storage_preserves_bridge_fields[partitioning3-3-True]
test_native_storage_preserves_bridge_fields[partitioning3-5-False]
test_native_storage_preserves_bridge_fields[partitioning3-5-True]
test_native_storage_preserves_bridge_fields[partitioning4-1-False]
test_native_storage_preserves_bridge_fields[partitioning4-3-False]
test_native_storage_preserves_bridge_fields[partitioning4-3-True]
test_native_storage_preserves_bridge_fields[partitioning4-5-False]
test_native_storage_preserves_bridge_fields[partitioning4-5-True]
TestGasDataInstantiation::test_valid_single_box
TestGasDataInstantiation::test_valid_multi_box
TestGasDataInstantiation::test_valid_single_species
TestGasDataValidation::test_molar_mass_shape_mismatch
TestGasDataValidation::test_partitioning_shape_mismatch
TestGasDataValidation::test_partitioning_casts_to_bool
TestGasDataValidation::test_concentration_not_2d
TestGasDataValidation::test_concentration_n_species_mismatch
TestGasDataValidation::test_empty_name_raises
TestGasDataProperties::test_n_boxes_property
TestGasDataProperties::test_n_species_property
```

Keep GasData.copy against unchanged originals and detached names and arrays.
Literal mass at multiple volumes and inert masks catches lane filtering even
if a copy has the right width.

```text
TestGasDataCopy::test_full_order_and_extensive_mass[mask0-0.25]
TestGasDataCopy::test_full_order_and_extensive_mass[mask0-1.0]
TestGasDataCopy::test_full_order_and_extensive_mass[mask0-4.0]
TestGasDataCopy::test_full_order_and_extensive_mass[mask1-0.25]
TestGasDataCopy::test_full_order_and_extensive_mass[mask1-1.0]
TestGasDataCopy::test_full_order_and_extensive_mass[mask1-4.0]
TestGasDataCopy::test_copy_creates_independent_arrays
TestGasDataCopy::test_copy_preserves_values
TestGasDataCopy::test_copy_independent_name_list
```

### `particula/gas/tests/latent_heat_builders_test.py`

Check constant, linear and power-law latent heat builders against reference
values, kJ and Celsius conversions and rejected parameters. Zero Celsius
guards conversion order independently of the direct unit helper.

```text
test_constant_builder_build
test_constant_builder_missing_param
test_constant_builder_negative_latent_heat_raises
test_linear_builder_build
test_linear_builder_missing_param
test_linear_builder_slope_nonfinite_raises
test_linear_builder_temperature_negative_raises
test_builders_set_parameters_dict[ConstantLatentHeatBuilder-parameters0]
test_builders_set_parameters_dict[LinearLatentHeatBuilder-parameters1]
test_builders_set_parameters_dict[PowerLawLatentHeatBuilder-parameters2]
test_linear_builder_set_parameters_missing_key_raises
test_power_law_builder_build
test_power_law_builder_missing_param
test_power_law_builder_negative_beta_raises
test_power_law_builder_round_trip
test_unit_conversion_latent_heat_ref
test_unit_conversion_temperature_ref
test_unit_conversion_temperature_ref_zero_offset_units
test_unit_conversion_invalid_units_raises
test_unit_conversion_linear_builder_values
test_unit_conversion_power_law_builder_values
test_unit_conversion_power_law_builder_zero_offset_temperature
test_power_law_beta_units_warning_emitted
```

### `particula/gas/tests/latent_heat_factories_test.py`

LatentHeatFactory key sets, builder classes, direct configuration and invalid
dictionaries check routing and forwarding. The three strategies have different
required fields and cannot share one success fixture.

```text
test_factory_constant
test_factory_get_builders
test_factory_linear
test_factory_power_law
test_factory_invalid_type
test_factory_incomplete_parameters
test_factory_round_trip
test_import_from_gas_module
test_import_builders_from_gas
test_import_abc_from_gas
test_import_particula_gas_factory
```

### `particula/gas/tests/latent_heat_strategies_test.py`

Keep the abstract contract and constant heat checks against fixed J/kg values.
Scalars, zero-dimensional and empty arrays exercise different return shapes.

```text
test_abc_cannot_instantiate
test_constant_scalar_return
test_constant_array_broadcast
test_constant_type_consistency
test_constant_zero_dimensional_array_returns_scalar
test_constant_different_values[2260000.0]
test_constant_different_values[846000.0]
test_constant_edge_cases_empty_and_zero_temperature
test_constant_latent_heat_ref_validation[0.0]
test_constant_latent_heat_ref_validation[-1.0]
test_constant_latent_heat_ref_validation[nan]
test_constant_latent_heat_ref_validation[inf]
```

Keep linear heat against reference temperatures and known water values. Vary
temperature and rank to catch a reversed slope or lost broadcast.

```text
test_linear_scalar_return
test_linear_known_water_values
test_linear_array_broadcast
test_linear_type_consistency
test_linear_zero_dimensional_array_returns_scalar
test_linear_constructor_validation[0.0-2300.0-273.15]
test_linear_constructor_validation[-1.0-2300.0-273.15]
test_linear_constructor_validation[2501000.0-nan-273.15]
test_linear_constructor_validation[2501000.0-inf-273.15]
test_linear_constructor_validation[2501000.0-2300.0-0.0]
test_linear_constructor_validation[2501000.0-2300.0--10.0]
```

Keep power-law heat against the critical limit, negative-temperature clipping
and beta zero. These distinguish clipping order from a coefficient error.

```text
test_power_law_scalar
test_power_law_at_critical_temp
test_power_law_above_critical_temp
test_power_law_negative_temperature_clips
test_power_law_array_broadcast
test_power_law_type_consistency
test_power_law_zero_dimensional_array_returns_scalar
test_power_law_beta_zero_at_critical_temperature
test_power_law_constructor_validation[0.0-647.1-0.38]
test_power_law_constructor_validation[-1.0-647.1-0.38]
test_power_law_constructor_validation[2257000.0-0.0-0.38]
test_power_law_constructor_validation[2257000.0--10.0-0.38]
test_power_law_constructor_validation[2257000.0-647.1--0.1]
```

### `particula/gas/tests/native_gas_construction_test.py`

Exercise GasDataBuilder and direct GasData with historical species inputs,
exact lane arrays and explicit update arithmetic. Keep omitted fields,
negative lanes, zero, multiple boxes and combination checks to detect implicit
defaults or clamping.

```text
test_native_gas_builder_retains_explicit_values[Oxygen-0.032-1.0-True]
test_native_gas_builder_retains_explicit_values[Oxygen-0.032-1.2-False]
test_native_gas_builder_retains_explicit_values[Oxygen-0.032-0.001-True]
test_native_gas_builder_retains_explicit_values[Preset100-0.1-1.0-False]
test_native_gas_builder_requires_each_field[names]
test_native_gas_builder_requires_each_field[molar_mass]
test_native_gas_builder_requires_each_field[concentration]
test_native_gas_builder_requires_each_field[partitioning]
test_native_gas_builder_rejects_invalid_fields[molar_mass--0.032]
test_native_gas_builder_rejects_invalid_fields[molar_mass-0.0]
test_native_gas_builder_rejects_invalid_fields[concentration--1.0]
test_native_gas_preserves_species_facade_storage_cases[names0-molar_mass0-concentration0-partitioning0]
test_native_gas_preserves_species_facade_storage_cases[names1-molar_mass1-concentration1-partitioning1]
test_native_gas_preserves_species_facade_storage_cases[names2-molar_mass2-concentration2-partitioning2]
test_native_gas_preserves_species_facade_storage_cases[names3-molar_mass3-concentration3-partitioning3]
test_native_gas_preserves_species_facade_storage_cases[names4-molar_mass4-concentration4-partitioning4]
test_native_gas_preserves_species_facade_storage_cases[names5-molar_mass5-concentration5-partitioning5]
test_native_gas_preserves_species_facade_storage_cases[names6-molar_mass6-concentration6-partitioning6]
test_native_gas_preserves_species_facade_storage_cases[names7-molar_mass7-concentration7-partitioning7]
test_native_gas_preserves_species_facade_storage_cases[names8-molar_mass8-concentration8-partitioning8]
test_native_gas_preserves_species_facade_storage_cases[names9-molar_mass9-concentration9-partitioning9]
test_vapor_pressure_science_without_gas_facade[101325.0-298.0]
test_vapor_pressure_science_without_gas_facade[pressure1-temperature1]
test_native_gas_rejects_invalid_species_lane_without_clamping[molar_mass-values0]
test_native_gas_rejects_invalid_species_lane_without_clamping[molar_mass-values1]
test_native_gas_rejects_invalid_species_lane_without_clamping[concentration-values2]
test_native_gas_explicit_concentration_update[initial0-delta0-expected0]
test_native_gas_explicit_concentration_update[initial1-delta1-expected1]
test_native_gas_explicit_concentration_update[initial2-delta2-expected2]
test_native_gas_explicit_species_combination[names0-masses0-concentrations0]
test_native_gas_explicit_species_combination[names1-masses1-concentrations1]
```

### `particula/gas/tests/native_gas_environment_test.py`

Aerosol must reject mismatched gas replacement without changing identities,
then accept matching EnvironmentData. Two inert species and required pressure
guard lane extension and construction separately.

```text
test_native_gas_environment_construction_and_extension[Hydrogen-0.002]
test_native_gas_environment_construction_and_extension[Nitrogen-0.028]
test_native_environment_requires_pressure
```

### `particula/gas/tests/vapor_pressure_builders_test.py`

Keep AntoineVaporPressureBuilder against explicit coefficient values, sign and
missing-field errors. Setter, dictionary and build checks protect different
entry points.

```text
test_antoine_set_positive_a
test_antoine_set_negative_a
test_antoine_set_parameters_with_missing_key
test_antoine_build_without_all_coefficients
```

**Strengthen** the Clausius–Clapeyron builder with the initial pressure at the
reference temperature. Keep sign and incomplete-input checks for all three
required parameters.

```text
test_clausius_set_latent_heat_positive
test_clausius_set_latent_heat_negative
test_clausius_set_temperature_initial_positive
test_clausius_set_temperature_initial_negative
test_clausius_set_pressure_initial_positive
test_clausius_set_pressure_initial_negative
test_clausius_set_parameters_complete
test_clausius_build_success
test_clausius_build_failure
```

**Strengthen** constant and Buck builds against the supplied pressure and the
611.21 Pa freezing-point intercept. Keep incomplete and invalid constant
inputs for validation.

```text
test_constant_set_vapor_pressure_positive
test_constant_set_vapor_pressure_negative
test_constant_set_parameters_complete
test_constant_build_success
test_constant_build_failure
test_build_water_buck
```

**Strengthen** saturation and table builds against RT/18000 and an interior
1200 Pa point. Retain missing-temperature failures because one path requires a
scalar and the other a grid.

```text
test_saturation_set_concentration_positive
test_saturation_build_success
test_saturation_build_failure_missing_param
test_table_builder_set_table_and_build
test_table_builder_missing_temperature_table
```

### `particula/gas/tests/vapor_pressure_factories_test.py`

VaporPressureFactory must dispatch the five configured paths and reject
unknown keys or missing parameters. Type and parameter checks isolate factory
errors from equation errors.

```text
test_factory_with_constant_strategy
test_factory_with_antoine_strategy
test_factory_with_clausius_clapeyron_strategy
test_factory_with_water_buck_strategy
test_factory_with_saturation_concentration_strategy
test_factory_with_unknown_strategy
test_factory_with_incomplete_parameters
```

### `particula/gas/tests/vapor_pressure_strategies_test.py`

**Strengthen** ClausiusClapeyronStrategy with a trace reference and equal
inverse-temperature steps giving half, unchanged and double pressure. Keep the
high-exponent stress input in J/mol, constant, Antoine, Buck, polynomial,
hybrid and table cases for separate formula paths.

```text
test_constant_vapor_pressure_strategy
test_antoine_vapor_pressure_strategy
test_clausius_clapeyron_strategy
test_clausius_clapeyron_trace_pressure_doubling
test_water_buck_strategy
test_arblaster_liquid_vapor_pressure_strategy
test_liquid_clausius_hybrid_strategy
test_table_vapor_pressure_strategy_scalar_and_array
```

### `particula/gas/tests/vapor_thermodynamics_science_test.py`

Use component ideal-gas budgets, nonuniform table endpoints, five polynomial
terms and two-sided logistic weights. These catch inversions, bar-to-Pa errors
and swapped blend weights that scalar strategy smoke tests miss.

```text
test_partial_pressure_resolves_species_and_absolute_temperature
test_concentration_recovers_each_species_mass_per_unit_volume
test_saturation_ratio_resolves_under_and_supersaturated_species
test_saturation_concentration_uses_each_temperature_specific_pressure
test_table_vapor_pressure_preserves_nonuniform_intervals_and_endpoints
test_arblaster_pressure_polynomial_keeps_all_five_terms_and_bar_scale
test_liquid_hybrid_assigns_logistic_pressure_weights_on_both_sides
```

## Utilities

### `particula/util/tests/arbitrary_round_test.py`

Check get_arbitrary_round against literal scalar and vector outputs for each
mode, fractional bases, zero preservation and invalid modes. These distinguish
rounding direction from input coercion.

```text
test_round_arbitrary
```

### `particula/util/tests/colors_test.py`

Check TAILWIND families, hex syntax, named samples and within-family
uniqueness. Membership alone misses a malformed or repeated shade.

```text
test_tailwind_includes_expected_families
test_tailwind_values_are_hex_codes
test_tailwind_canonical_values_are_stable
test_tailwind_family_values_are_unique
```

### `particula/util/tests/constants_test.py`

Check the gas constant identity against Boltzmann's constant times Avogadro's
number. This detects internal inconsistency only. Tests using the same gas
constant do not independently calibrate its value.

```text
test_constants
```

### `particula/util/tests/convert_dtypes_test.py`

Keep get_coerced_type against literal values, ndarray identity and invalid
scalar casts. A correct value alone misses unnecessary copying.

```text
test_get_coerced_type_success
test_get_coerced_type_failure
```

Keep dictionary conversion and lookup against input ordering, missing keys and
invalid lists. Reordered keys distinguish lookup from iteration order.

```text
test_get_dict_from_list_valid
test_get_dict_from_list_invalid
test_get_values_of_dict_success_and_failure
```

Keep get_shape_check against explicit columns, transposed arrays, square
inputs and header errors. NumPy axis handling and orientation are distinct
failure modes.

```text
test_get_shape_check_1d
test_get_shape_check_2d_and_header
test_get_shape_check_numpy2_compatibility
```

### `particula/util/tests/convert_units_test.py`

**Strengthen** get_unit_conversion with a Celsius matrix containing zero and
absolute zero. Keep factors, scalar offsets, arrays and unknown units. Run the
missing-registry error even without Pint. Gas and particle builders
independently pin mass factors but do not test this shape.

```text
test_factor_unit_conversion_returns_conversion_factor
test_offset_unit_conversion_with_value
test_array_magnitude_conversion
test_conversion_factor_when_value_none
test_invalid_unit_raises_undefined_unit_error
test_missing_pint_dependency_raises_importerror
test_offset_conversion_preserves_zero_and_negative_array_values
```

### `particula/util/tests/machine_limit_test.py`

**Strengthen** get_safe_exp with the float64 maximum and a finite neighbor
under strict error handling. Keep logarithm floors and power domain, overflow
and underflow cases. Ordinary Kelvin exponentials check finite values but
cannot establish the overflow ceiling.

```text
test_safe_exp
test_safe_log
test_safe_log10
test_safe_power
test_safe_log_edge_cases
test_safe_log10_edge_cases
test_safe_power_edge_cases
```

### `particula/util/tests/reduced_quantity_test.py`

**Strengthen** get_reduced_value and get_reduced_self_broadcast with
cancelling trace inputs and signed half-values. Keep ordinary pairs,
negatives, singleton, empty, zero and mismatched shapes. Positive mass and
friction in diffusive Knudsen calculations never exercise cancellation.

```text
test_reduced_value_scalar
test_reduced_value_array
test_reduced_value_zero_division
test_reduced_value_shape_mismatch
test_reduced_value_negative_values
test_reduced_value_one_element
test_reduced_self_broadcast_typical
test_reduced_self_broadcast_empty
test_reduced_self_broadcast_zero_elements
test_reduced_self_broadcast_one_element
test_reduced_self_broadcast_negative_elements
test_cancelling_pair_does_not_mask_neighboring_trace_values
```

### `particula/util/tests/refractive_index_test.py`

Check get_effective_refractive_index for real and complex inputs, total-volume
normalization and zero or tiny volume. The copied algebra detects
implementation drift but cannot validate the physical choice of mixing rule.

```text
test_effective_refractive_index_matches_formula_for_real_inputs
test_effective_refractive_index_handles_complex_inputs
test_zero_volumes_raise_zero_division
test_near_zero_volumes_remain_finite
test_volume_fractions_are_automatically_normalized
```

### `particula/util/tests/util_init_test.py`

Check util package attributes, the declared export set and validator
availability. These protect import access separately from individual helper
arithmetic.

```text
test_expected_exports_are_present
test_all_matches_attributes_when_defined
test_validate_inputs_is_reexported_from_util_package
```

### `particula/util/tests/validate_inputs_test.py`

Keep direct helper and decorated sign checks against literal signs, zeros,
finite values and None. Direct calls bypass argument binding and coercion.

```text
test_validate_positive
test_validate_positive_helper_accepts_positive_arrays
test_validate_negative
test_validate_negative_helper_accepts_negative_arrays
test_validate_nonpositive
test_validate_nonpositive_helper_accepts_zero_and_negative_values
test_validate_nonnegative
test_validate_nonnegative_helper_accepts_zero_and_positive_values
test_validate_nonzero
test_validate_nonzero_helper_accepts_nonzero_values
test_valid_inputs
test_valid_finite
test_validate_finite_helper_accepts_finite_values
test_none_skips_validation
```

Keep validate_inputs binding checks against Python signature errors, defaults
and explicit configuration errors. Wrong exception precedence can hide a
missing argument.

```text
test_missing_required_argument_preserves_signature_error
test_unknown_validator_target_raises_clear_error
test_unknown_validator_target_preserves_signature_type_error_first
test_default_argument_is_validated_when_not_explicitly_passed
test_default_argument_can_pass_validation
test_unknown_validation_raises_clear_error
test_validation_preserves_mixed_and_keyword_call_signatures
```

Keep singleton, empty and multidimensional inputs against original object
identity and trailing violations. Fast paths and array reductions have
separate edge cases.

```text
test_singleton_double_validation[float]
test_singleton_double_validation[float64]
test_singleton_double_validation[asarray]
test_singleton_double_validation[<lambda>]
test_validation_reduces_all_axes_without_replacing_the_input[shape0]
test_validation_reduces_all_axes_without_replacing_the_input[shape1]
```

**Strengthen** the finite checks after sign validation with trailing
infinities and NaN. The wrapped function must not execute. Positive-only
callers cannot detect a missing check on nonzero values.

```text
test_sign_checks_also_reject_nonfinite_trailing_values[negative--inf]
test_sign_checks_also_reject_nonfinite_trailing_values[nonpositive--inf]
test_sign_checks_also_reject_nonfinite_trailing_values[nonnegative-inf]
test_sign_checks_also_reject_nonfinite_trailing_values[nonzero-nan]
```
