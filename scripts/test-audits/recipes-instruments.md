# Recipe execution and instrument response

[Issue #1950](https://github.com/uncscode/particula/issues/1950) lists six
recipe and eight instrument files. Each family counts once before parameter
expansion. All definitions collected with the optional readers installed.
No file moved. Every node on the base remains selected.

| Scope | 4279f669 families / nodes | 656293e | Revised | Base → revised lines | Branch outcomes |
| --- | --- | --- | --- | --- | --- |
| Recipes | 60 / 227 | 64 / 234 | 67 / 241 | 687 → 687 | 202 → 202 |
| Instruments | 50 / 133 | 73 / 178 | 80 / 186 | 1231 → 1279 | 374 → 405 |

Between pin and base, water depletion moved to later steps with the revised
vapor path. The old pressure rejection became a fixed-diffusivity control
alongside explicit invalid transport cases. ARM context QC gained separate
impactor state and setting IDs. New neighboring files for citations, POPS,
SP2, coincidence, frozen wells and sampling are outside these 14 selectors.

## Reproduction

Save the selector list before changing revisions. On Linux with Python 3.12,
NumPy, SciPy, Pint, jsonschema, Polars, netCDF4 and pyhdf, run from the root.

```bash
unset PARTICULA_EARTHDATA_SAMPLES
mapfile -t files < <(sed -n 's/^### `\(particula\/.*_test.py\)`$/\1/p' scripts/test-audits/recipes-instruments.md)
python -m pytest -q -Werror --collect-only "${files[@]}"
python -m coverage run --branch --source=particula/recipes,particula/instruments -m pytest -q -Werror -ra "${files[@]}"
python -m coverage json --omit='*/tests/*'
```

The pin was collected only. On the CPU, 353 passed on the base and 368 on
the revision including the slow Brownian refinement. All 59 cases in
`earthdata_archive_test.py` skipped in both runs because the original NASA
files were absent. Their decisions below describe the checks, without
claiming archive validation. No live service or device was used. Comparing
the coverage JSON `executed_lines` and `executed_branches` sets per production
file found no lost hits. These include import-time hits.

In separate temporary source edits the new water case failed when the
factory used the tutorial diffusivity, accommodation or surface tension
instead of the supplied value. Supplying a silent surface tension unit
also failed, as did assuming full accommodation or retaining either base
schedule control in a sweep. Reversing the AMP response, broadcasting the
first gain and using the HDF4 offset rule for NetCDF each failed the
corresponding check. Five more isolated changes each failed their target
assertion. These omitted PCASP normalization, forced uniform UHSAS widths,
read the first model level, restarted layer indices at the window boundary
or rejected zero model counts.
Direct stepping independently checks configuration and recording while
sharing the native physics. Synthetic calibration tests verify decoding
and integration only.

## Decisions and exact selectors

For each block strip the first two characters and join the file heading
and remaining literal ID with `::`. Two spaces mark a retained pinned ID,
`+ ` an intervening upstream addition and `* ` an addition here. Blocks
marked “Only at the pin” give old IDs verbatim without a prefix. Run all
without a marker filter. Only Brownian `test_discretization_envelope` is
marked `slow`.

### `particula/recipes/tests/aerosol_test.py`

Keep aerosol.save_aerosol and _read_input against the original native arrays.
Gas order, box volume and composition vary independently. Rehashed invalid
fields expose trusting the digest alone.

```text
  test_input_roundtrip
  test_untrusted_values[population--1.0]
  test_untrusted_values[charge-nan]
  test_untrusted_values[pressure-0.0]
  test_untrusted_values[temperature--1.0]
  test_untrusted_values[volume-0.0]
  test_untrusted_values[molar_mass-inf]
  test_untrusted_values[saturation_ratio--1.0]
  test_untrusted_values[masses-1.0]
  test_untrusted_values[density--1.0]
  test_untrusted_values[concentration--1.0]
  test_reject_size_varying_composition
```

Keep the input archive checks against hand-edited ZIP records. Vary local and
central headers, compressed bytes and offsets to catch decoding before
structural validation. Stored and streamed controls prevent rejecting valid
layouts. Missing paths must still raise a filesystem error.

```text
  test_manifest_before_array_load[metadata-schema_version-2]
  test_manifest_before_array_load[metadata-gas_names-value1]
  test_manifest_before_array_load[metadata-radius_grid-value2]
  test_manifest_before_array_load[dimensions-box-True]
  test_manifest_before_array_load[dimensions-slot-1152921504606846976]
  test_manifest_before_array_load[dimensions-material-2]
  test_manifest_before_array_load[dimensions-gas-1]
  test_manifest_before_array_load[axes-population-value7]
  test_manifest_before_array_load[units-masses-g]
  test_manifest_before_array_load[units-temperature-K * 1]
  test_manifest_before_array_load[units-partitioning-1]
  test_manifest_before_array_load[units-saturation_ratio-1]
  test_manifest_before_array_load[masses-shape-value12]
  test_manifest_before_array_load[molar_mass-shape-value13]
  test_manifest_before_array_load[partitioning-dtype-<f8]
  test_manifest_before_array_load[population-dtype-|O]
  test_manifest_before_array_load[pressure-dtype-<f4]
  test_manifest_before_array_load[population-shape-value17]
  test_extra_member_or_expansion[1]
  test_extra_member_or_expansion[1048576]
  test_corrupt_deflate_block[manifest.json]
  test_corrupt_deflate_block[arrays/0.npy]
  test_missing_input_keeps_filesystem_error
  test_unsupported_zip_encoding[unsupported-version-local-manifest.json]
  test_unsupported_zip_encoding[unsupported-version-local-arrays/0.npy]
  test_unsupported_zip_encoding[unsupported-version-central-manifest.json]
  test_unsupported_zip_encoding[unsupported-version-central-arrays/0.npy]
  test_unsupported_zip_encoding[unsupported-version-both-manifest.json]
  test_unsupported_zip_encoding[unsupported-version-both-arrays/0.npy]
  test_unsupported_zip_encoding[encrypted-local-manifest.json]
  test_unsupported_zip_encoding[encrypted-local-arrays/0.npy]
  test_unsupported_zip_encoding[encrypted-central-manifest.json]
  test_unsupported_zip_encoding[encrypted-central-arrays/0.npy]
  test_unsupported_zip_encoding[encrypted-both-manifest.json]
  test_unsupported_zip_encoding[encrypted-both-arrays/0.npy]
  test_unsupported_zip_encoding[patched-local-manifest.json]
  test_unsupported_zip_encoding[patched-local-arrays/0.npy]
  test_unsupported_zip_encoding[patched-central-manifest.json]
  test_unsupported_zip_encoding[patched-central-arrays/0.npy]
  test_unsupported_zip_encoding[patched-both-manifest.json]
  test_unsupported_zip_encoding[patched-both-arrays/0.npy]
  test_unsupported_zip_encoding[strong-encryption-local-manifest.json]
  test_unsupported_zip_encoding[strong-encryption-local-arrays/0.npy]
  test_unsupported_zip_encoding[strong-encryption-central-manifest.json]
  test_unsupported_zip_encoding[strong-encryption-central-arrays/0.npy]
  test_unsupported_zip_encoding[strong-encryption-both-manifest.json]
  test_unsupported_zip_encoding[strong-encryption-both-arrays/0.npy]
  test_unsupported_zip_encoding[unknown-method-local-manifest.json]
  test_unsupported_zip_encoding[unknown-method-local-arrays/0.npy]
  test_unsupported_zip_encoding[unknown-method-central-manifest.json]
  test_unsupported_zip_encoding[unknown-method-central-arrays/0.npy]
  test_unsupported_zip_encoding[unknown-method-both-manifest.json]
  test_unsupported_zip_encoding[unknown-method-both-arrays/0.npy]
  test_unsupported_zip_encoding[non-profile-method-local-manifest.json]
  test_unsupported_zip_encoding[non-profile-method-local-arrays/0.npy]
  test_unsupported_zip_encoding[non-profile-method-central-manifest.json]
  test_unsupported_zip_encoding[non-profile-method-central-arrays/0.npy]
  test_unsupported_zip_encoding[non-profile-method-both-manifest.json]
  test_unsupported_zip_encoding[non-profile-method-both-arrays/0.npy]
  test_inconsistent_allowed_encoding[version-local-manifest.json]
  test_inconsistent_allowed_encoding[version-local-arrays/0.npy]
  test_inconsistent_allowed_encoding[version-central-manifest.json]
  test_inconsistent_allowed_encoding[version-central-arrays/0.npy]
  test_inconsistent_allowed_encoding[utf8-local-manifest.json]
  test_inconsistent_allowed_encoding[utf8-local-arrays/0.npy]
  test_inconsistent_allowed_encoding[utf8-central-manifest.json]
  test_inconsistent_allowed_encoding[utf8-central-arrays/0.npy]
  test_inconsistent_allowed_encoding[stored-vs-deflate-local-manifest.json]
  test_inconsistent_allowed_encoding[stored-vs-deflate-local-arrays/0.npy]
  test_inconsistent_allowed_encoding[stored-vs-deflate-central-manifest.json]
  test_inconsistent_allowed_encoding[stored-vs-deflate-central-arrays/0.npy]
  test_local_header_out_of_bounds
  test_data_descriptors[0]
  test_data_descriptors[8]
  test_stored_input
```

### `particula/recipes/tests/analysis_test.py`

Keep the histogram citation added by #2629. The requested run must credit
analysis.size_histogram exactly once. Parent verification and invalid rows
must contribute no observed scopes.

```text
+ test_histogram_evidence_excludes_parent_and_verification
```

Keep analysis.run_analysis and discovery against the v1 schema, original bin
counts and explicit edge assignments. Vary the range, row and parent fields to
expose lost boundary mass, inferred sizes or premature reads.

```text
  test_rebin_one_parent
  test_edges_and_time
  test_totals_only
  test_discovery_and_base_rejections
  test_schema
```

Keep parent validation against independently rewritten and rehashed archives.
Each changed metadata, time or array field can contradict the declared
simulation independently. Boolean provenance exposes loose numeric equality.

```text
  test_reject_incompatible_history[science.material_density_kg_m3-value0]
  test_reject_incompatible_history[science.material_density_kg_m3-value1]
  test_reject_incompatible_history[science.gas_names-value2]
  test_reject_incompatible_history[science.population_storage-density]
  test_reject_incompatible_history[science.distribution_type-particle_resolved]
  test_reject_incompatible_history[science.observables.volume.unit-L]
  test_reject_incompatible_history[science.observables.particle_population.unit-m^-3]
  test_reject_incompatible_history[science.observables.particle_masses.axes-value7]
  test_reject_incompatible_history[numerical_settings.backend-cuda]
  test_reject_incompatible_history[configuration.kind-other]
  test_reject_incompatible_history[source_identity.simulation_sha256-0000000000000000000000000000000000000000000000000000000000000000]
  test_reject_incompatible_history[source_analysis_version-1]
  test_reject_incompatible_history[arrays.particle_masses--1.0]
  test_reject_incompatible_history[arrays.particle_population--1.0]
  test_reject_incompatible_history[arrays.number_density-1.0]
  test_reject_incompatible_history[arrays.particle_mass_density-1.0]
  test_reject_incompatible_history[arrays.volume-0.0]
  test_reject_incompatible_history[arrays.time-5.0]
  test_reject_boolean_provenance[times]
  test_reject_boolean_provenance[molar_mass]
```

Keep analysis water history validation against fixed bin counts and
irreversible depletion. Unselected rows, gaps and rearrangements catch
checking only the selected total. Terminal depletion and persistent holes
distinguish legal zeros.

```text
  test_positive_row_before_complete_evaporation
  test_invalid_mass_outside_selected_row[-1.0]
  test_invalid_mass_outside_selected_row[nan]
  test_invalid_mass_outside_selected_row[inf]
  test_positive_radius_required_outside_selected_row[0.0-True]
  test_positive_radius_required_outside_selected_row[0.0-False]
  test_positive_radius_required_outside_selected_row[5e-324-True]
  test_positive_radius_required_outside_selected_row[5e-324-False]
  test_reject_recorded_water_regrowth[0]
  test_reject_recorded_water_regrowth[2]
  test_reject_nonfinal_depletion_without_visible_regrowth
  test_reject_water_population_gap[0]
  test_reject_water_population_gap[3]
  test_reject_water_population_redistribution
  test_empty_water_bin_stays_empty
```

### `particula/recipes/tests/brownian_test.py`

Keep simulation.run_simulation against separately built Brownian strategy
steps, count and mass sums and a refined grid. Two volumes detect double
normalization. Grid spacing, cutoff and step changes isolate independent
errors.

```text
  test_two_volumes
  test_discretization_envelope
```

Keep simulation._resolve_bound against byte and pair counts. Dense output can
overrun memory while sparse output hides high computation.

```text
  test_output_budget
  test_sparse_observations_preserve_work_estimate
```

### `particula/recipes/tests/isothermal_test.py`

Only at the pin

```text
test_depletion_stops_before_next_native_update[121-1-1]
test_depletion_stops_before_next_native_update[61-2-61]
```

Keep simulation.run_simulation and _condensation.advance_water against direct
native stepping and independent liquid plus vapor budgets. Growth,
evaporation, different volumes, half steps, final zero and restart expose
lane, scaling and continuation errors.

```text
  test_native_transfer[1.02-0.25]
  test_native_transfer[1.02-2.0]
  test_native_transfer[0.98-0.25]
  test_native_transfer[0.98-2.0]
  test_timestep_refinement[1.02]
  test_timestep_refinement[0.98]
  test_equal_substeps
  test_terminal_depletion_preserves_native_result
+ test_disk_restart_matches_water_recipe
```

Strengthen _condensation.build_condensation and validate_parameters. Check
nondefault SI transport through serialized input, planned digest and reopened
history against a separately constructed native process. Compare every gas and
bin after six then four updates. Omit each required value and unit separately
to catch silent defaulting before file access.

```text
* test_transport_round_trip
* test_missing_transport_field[accommodation_coefficient]
* test_missing_transport_field[diffusion_coefficient]
* test_missing_transport_field[diffusion_coefficient_units]
* test_missing_transport_field[surface_tension]
* test_missing_transport_field[surface_tension_units]
```

Keep process validation and check_water against the schema, explicit gas
order, transport path and digest changes. Distinguish invalid configuration
from a mismatched binding or ignored coefficient.

```text
  test_invalid_process[algorithm_mode-optimized]
  test_invalid_process[parameters-value1]
  test_invalid_process[operation-condensation.latent_heat]
  test_invalid_process[version-2]
  test_invalid_process[parameters.distribution_type-continuous_pdf]
  test_invalid_process[parameters.gas_names-value5]
  test_invalid_process[parameters.water_gas_index-True]
  test_invalid_process[parameters.particle_material_index-1]
  test_invalid_process[parameters.surface_tension_units-dyn/cm]
  test_invalid_process[parameters.surface_tension-False]
  test_invalid_process[parameters.diffusion_coefficient_units-cm^2/s]
  test_invalid_process[parameters.diffusion_coefficient-0]
  test_invalid_process[parameters.accommodation_coefficient-1.1]
  test_invalid_process[parameters.accommodation_coefficient_units-1]
  test_invalid_process[parameters.update_gases-1]
  test_invalid_process[parameters.vapor_pressure-import]
  test_invalid_process[parameters.activity-code]
  test_schema
  test_binding_and_identity
+ test_water_preflight_uses_configured_diffusion_path
```

Keep inventory and advance_water against an injected gas leak and observed
exhaustion step. Vary stride and substeps to catch late rejection or
overwriting a prior archive.

```text
  test_inventory_failure
+ test_depletion_stops_before_next_native_update[135-1-1]
  test_depletion_stops_before_next_native_update[200-1-100]
+ test_depletion_stops_before_next_native_update[68-2-68]
+ test_depletion_stops_before_next_native_update[45-3-45]
```

### `particula/recipes/tests/simulation_test.py`

Keep resolve_simulation against resolved.json, a fixed digest and exact
decimal tokens. Vary defaults, order and numeric spelling to detect identity
drift and rounding into accepted integers.

```text
  test_canonical_defaults
  test_identity_changes[integration.time_step_s-0.2]
  test_identity_changes[processes.0.algorithm_mode-reference]
  test_identity_changes[processes.0.sub_steps-2]
  test_identity_changes[observations.every_steps-20]
  test_identity_changes[observations.fields-value4]
  test_fractional_controls_before_rounding[integration.steps-100.0000000000000000001]
  test_fractional_controls_before_rounding[processes.0.sub_steps-1.0000000000000001]
  test_fractional_controls_before_rounding[observations.every_steps-10.0000000000000001]
  test_fractional_controls_before_rounding[integration.steps-9.99999999999999999999e1]
  test_fractional_controls_before_rounding[processes.0.sub_steps-1e-400]
  test_exact_integer_forms_and_float64_timestep
```

Keep simulation._validate, transport preflight and catalog against declared
bounds, absent files, factory spies and the optional JSON Schema. Separate
malformed tokens, unsupported controls, extreme arithmetic and mutable
discovery data.

```text
  test_brownian_transport_preflight[temperature]
  test_brownian_transport_preflight[pressure]
  test_invalid_before_input_or_builder[schema_version-2]
  test_invalid_before_input_or_builder[kind-analysis]
  test_invalid_before_input_or_builder[initial_state-restart]
  test_invalid_before_input_or_builder[execution_mode-warp_prepared]
  test_invalid_before_input_or_builder[device-cuda:0]
  test_invalid_before_input_or_builder[plugin-install]
  test_invalid_before_input_or_builder[processes-value6]
  test_invalid_before_input_or_builder[processes-value7]
  test_invalid_before_input_or_builder[processes.0.operation-particula.dynamics.Coagulation]
  test_invalid_before_input_or_builder[processes.0.version-2]
  test_invalid_before_input_or_builder[processes.0.sub_steps-True]
  test_invalid_before_input_or_builder[processes.0.sub_steps-10001]
  test_invalid_before_input_or_builder[processes.0.algorithm_mode-gpu]
  test_invalid_before_input_or_builder[processes.0.parameters.distribution_type-particle_resolved]
  test_invalid_before_input_or_builder[processes.0.parameters.distribution_type_units-1]
  test_invalid_before_input_or_builder[processes.0.parameters.strategy-value15]
  test_invalid_before_input_or_builder[integration.steps-1.5]
  test_invalid_before_input_or_builder[integration.steps-1000001]
  test_invalid_before_input_or_builder[integration.time_step_s-0]
  test_invalid_before_input_or_builder[integration.time_step_s-False]
  test_invalid_before_input_or_builder[integration.time_step_units-min]
  test_invalid_before_input_or_builder[integration.root_seed-0]
  test_invalid_before_input_or_builder[observations.every_steps--1]
  test_invalid_before_input_or_builder[observations.fields-value23]
  test_invalid_before_input_or_builder[observations.fields-value24]
  test_invalid_before_input_or_builder[observations.fields-value25]
  test_invalid_json_or_schedule[{\n  "schema_version": "1",\n  "kind": "simulation",\n  "initial_state": "aerosol",\n  "execution_mode": "cpu_native",\n  "processes": [\n    {\n      "operation": "coagulation.brownian",\n      "version": "1",\n      "parameters": {"distribution_type": "discrete"},\n      "algorithm_mode": "optimized",\n      "sub_steps": 1\n    }\n  ],\n  "integration": {"time_step_s": 0.1, "steps": 1, "steps": 100, "root_seed": null},\n  "observations": {\n    "every_steps": 10,\n    "fields": [\n      "number_density", "particle_mass_density", "volume",\n      "particle_population", "particle_masses"\n    ]\n  }\n}\n-duplicate.*steps]
  test_invalid_json_or_schedule[{\n  "schema_version": "1",\n  "kind": "simulation",\n  \n  "execution_mode": "cpu_native",\n  "processes": [\n    {\n      "operation": "coagulation.brownian",\n      "version": "1",\n      "parameters": {"distribution_type": "discrete"},\n      "algorithm_mode": "optimized",\n      "sub_steps": 1\n    }\n  ],\n  "integration": {"time_step_s": 0.1, "steps": 100, "root_seed": null},\n  "observations": {\n    "every_steps": 10,\n    "fields": [\n      "number_density", "particle_mass_density", "volume",\n      "particle_population", "particle_masses"\n    ]\n  }\n}\n-initial_state]
  test_invalid_json_or_schedule[{\n  "schema_version": "1",\n  "kind": "simulation",\n  "initial_state": "aerosol",\n  "execution_mode": "cpu_native",\n  "processes": [\n    {\n      "operation": "coagulation.brownian",\n      "version": "1",\n      "parameters": {"distribution_type": "discrete"},\n      "algorithm_mode": "optimized",\n      "sub_steps": 1\n    }\n  ],\n  "integration": {"time_step_s": NaN, "steps": 100, "root_seed": null},\n  "observations": {\n    "every_steps": 10,\n    "fields": [\n      "number_density", "particle_mass_density", "volume",\n      "particle_population", "particle_masses"\n    ]\n  }\n}\n-nonfinite]
  test_invalid_json_or_schedule[{\n  "schema_version": "1",\n  "kind": "simulation",\n  "initial_state": "aerosol",\n  "execution_mode": "cpu_native",\n  "processes": [\n    {\n      "operation": "coagulation.brownian",\n      "version": "1",\n      "parameters": {"distribution_type": "discrete"},\n      "algorithm_mode": "optimized",\n      "sub_steps": 1\n    }\n  ],\n  "integration": {"time_step_s": 1e999, "steps": 100, "root_seed": null},\n  "observations": {\n    "every_steps": 10,\n    "fields": [\n      "number_density", "particle_mass_density", "volume",\n      "particle_population", "particle_masses"\n    ]\n  }\n}\n-time_step_s]
  test_invalid_json_or_schedule[{\n  "schema_version": "1",\n  "kind": "simulation",\n  "initial_state": "aerosol",\n  "execution_mode": "cpu_native",\n  "processes": [\n    {\n      "operation": "coagulation.brownian",\n      "version": "1",\n      "parameters": {"distribution_type": "discrete"},\n      "algorithm_mode": "optimized",\n      "sub_steps": 1\n    }\n  ],\n  "integration": {"time_step_s": 1e308, "steps": 100, "root_seed": null},\n  "observations": {\n    "every_steps": 10,\n    "fields": [\n      "number_density", "particle_mass_density", "volume",\n      "particle_population", "particle_masses"\n    ]\n  }\n}\n-time_step_s]
  test_invalid_json_or_schedule[{"schema_version": "1", "kind": "simulation", "initial_state": "aerosol", "execution_mode": "cpu_native", "processes": [{"operation": "coagulation.brownian", "version": "1", "parameters": {"distribution_type": "discrete"}, "algorithm_mode": "optimized", "sub_steps": 1}], "integration": {"time_step_s": 0.1, "steps": 1000000, "root_seed": null}, "observations": {"every_steps": 10, "fields": ["number_density", "particle_mass_density", "volume", "particle_population", "particle_masses"]}}-record limit]
  test_substep_underflow
  test_catalog
  test_optional_schema_parity
```

Keep run_simulation against observed factory and execute calls and explicit
observation times. A partial interval catches lost final rows even with the
right invocation count.

```text
  test_factory_schedule_and_substeps
```

### `particula/recipes/tests/sweep_test.py`

Only at the pin

```text
test_water_preflight_before_build[pressure]
```

Strengthen sweep._apply_row against native half steps. The requested schedule
and base finish together. Intermediate times, liquid bins and both gas lanes
expose silently reused controls.

```text
* test_row_schedule_override
```

Keep expand_sweep against standalone runs and a fixed seed vector. Changing
transport must affect the right row and changing the assignment seed must
preserve deterministic results.

```text
  test_two_cases
  test_seed_vector
```

Keep sweep validation against the schema, native transport limits and factory
guards. First and last row errors catch partial construction. Pressure
extremes distinguish fixed diffusivity from unintended pressure dependence.

```text
  test_rejections
  test_optional_schema
  test_water_preflight_before_build[inert]
+ test_water_preflight_before_build[0.0]
+ test_water_preflight_before_build[inf]
+ test_water_preflight_before_build[nan]
+ test_water_preflight_at_fixed_diffusivity
  test_last_row_precedes_missing_binding[time_step_units-ms]
  test_last_row_precedes_missing_binding[time_step-0]
  test_last_row_precedes_missing_binding[steps-1.5]
  test_last_row_precedes_missing_binding[diffusion_coefficient-0.0]
  test_last_row_precedes_missing_binding[diffusion_coefficient_units-cm^2/s]
```

Keep sweep replay against encoded lengths, original hashes and histogram
readback. Astral characters and lone surrogates have different byte costs and
escaping rules.

```text
  test_unicode_replay_and_pinned_histogram[63]
  test_unicode_replay_and_pinned_histogram[127]
  test_escape_surrogate_and_preserve_unicode
  test_replay_size_before_binding
```

### `particula/instruments/tests/archive_scientific_regressions_test.py`

Keep earthdata_surface and earthdata_station against synthetic grid cells,
independent area and species sums and named bands. Asymmetry catches
transposes, wrong mass factors and masking valid zero.

```text
  test_sedac_global_pm_mass_concentration_on_native_grid
  test_sedac_component_uses_selected_species_and_mass_units
  test_gfed_monthly_species_mass_closes_across_unequal_cells
  test_safari_retains_band_labels_and_zero_column_optical_depth
```

Keep _arm_netcdf, _icartt and earthdata_intercomparison against hand-scaled
values, UTC instants and per-bin log widths. Raw flags can coincide with valid
calibrated readings. Unequal widths catch constant-bin integration.

```text
  test_arm_numeric_decode_keeps_packed_quality_domain
  test_arm_clock_origin_with_offset_preserves_subsecond_utc
  test_flight_quality_codes_are_raw_not_calibrated_values
  test_atom_comparison_integrates_nonuniform_log_diameter_bins
```

Strengthen read_atom_intercomparison against a second model scan with 40 known
counts. Repeated labels must retain their positions. Negative counts become
missing and valid zero survives without observation log-width weighting.

```text
* test_atom_model_preserves_native_counts
```

Strengthen earthdata_array._decode against the microgram to kilogram ratio. A
fill code between positive and zero concentrations must remain masked.

```text
* test_earthdata_mass_masks_fill_before_conversion
```

Keep earthdata_array unpacking against known bit patterns and SI conversions.
Byte orders and offset conventions distinguish swapped metadata from wrongly
scaled samples.

```text
  test_earthdata_unsigned_packing_preserves_sample_and_attribute_byte_order
  test_earthdata_extinction_unpacks_each_convention_before_unit_conversion
```

### `particula/instruments/tests/arm_aerosol_test.py`

Only at the pin

```text
test_context_quality_survives_snapshot[4]
test_context_quality_survives_snapshot[-9999]
```

Keep read_arm_aerosol against the ARM data definitions, original source hashes
and persisted bins. Vary instrument, format, calibration, QC and basis to
catch wrong streams, double scaling and lost axes.

```text
  test_instrument_source_contract[aossmps.b1]
  test_instrument_source_contract[aosnanosmps.b1]
  test_instrument_source_contract[aosaps.b1]
  test_instrument_source_contract[aosuhsas.b1]
  test_instrument_source_contract[microaospops1m.b1]
  test_instrument_source_contract[aafpcasp.b1]
  test_instrument_source_contract[aosopc.b1]
  test_instrument_source_contract[aoscpcf.b1]
  test_instrument_source_contract[aoscpcuf.b1]
  test_instrument_source_contract[aosccn1col.b1]
  test_instrument_source_contract[aosacsm.b1]
  test_instrument_source_contract[aosacsmtofspec.b1]
  test_instrument_source_contract[aossp2bc60s.b1]
  test_instrument_source_contract[aosaeth2spot.b1]
  test_instrument_source_contract[aosnephdry.b1]
  test_instrument_source_contract[aosnephwet.b1]
  test_instrument_source_contract[aoscaps3w.b1]
  test_instrument_source_contract[aosclap3w.c1]
  test_instrument_source_contract[aospsap3w.b1]
  test_instrument_source_contract[aostaprgb.b1]
  test_instrument_source_contract[aosccn2cola.b1]
  test_instrument_source_contract[aosccn2colb.b1]
  test_instrument_source_contract[aoshtdmakappa.c1]
  test_instrument_source_contract[csphotaodfiltqav3.a1]
  test_instrument_source_contract[aoscaps.b1]
  test_instrument_source_contract[aaffims.b1]
+ test_legacy_pops_and_calibration_scope
  test_catalog_and_spectral_persistence
  test_packing_before_conversion_and_qc
  test_missing_qc_and_overlapping_bins
  test_hdf5_input
```

Strengthen ARM APS decoding and MeasurementProcess against two asymmetric
spectra. Hand-scaled first channels, separate flags and lineage catch a
transpose or rejection of an entire scan.

```text
  test_process_uses_aerodynamic_axis_and_per_bin_qc
```

Keep band and scan decoding against actual wavelengths, dry sizes and
reference density ratios. Independent QC distinguishes rejected channels from
usable neighbors and local temperature from pressure.

```text
  test_cimel_band_identity_and_product_screening
  test_htdma_growth_factor_and_kappa_keep_independent_qc
+ test_optical_reference_conditions[classic]
+ test_optical_reference_conditions[netcdf4]
+ test_caps_ambient_temperature[aoscaps.b1-caps_pressure-Pa-101325]
+ test_caps_ambient_temperature[aoscaps3w.b1-internal_pressure-torr-760]
```

Keep nephelometer decoding against paired scattering channels, independent
flags and supplied density corrections. Optional versus malformed fields and
legacy bytes distinguish missing data from a broken file.

```text
+ test_neph_backscatter[Dry]
+ test_neph_backscatter[Wet]
+ test_neph_optional_backscatter_requires_own_qc
+ test_neph_density_factor[Wet-unitless]
+ test_neph_density_factor[Dry-1]
+ test_neph_legacy_comment_encoding
+ test_reject_malformed_neph_temperature[K-dims0]
+ test_reject_malformed_neph_temperature[degC-dims1]
```

Keep photometer decoding against inlet transitions, flow, spot geometry and
attenuation per sampled volume. Missing flags, incompatible units and
ambiguous length must never invent an area or suppress unrelated
transmittance.

```text
+ test_clap_size_cut_survives_snapshot
+ test_photometer_snapshot[aospsap3w.b1-classic]
+ test_photometer_snapshot[aospsap3w.b1-netcdf4]
+ test_photometer_snapshot[aostaprgb.b1-classic]
+ test_photometer_snapshot[aostaprgb.b1-netcdf4]
+ test_photometer_missing_and_flagged[aospsap3w.b1]
+ test_photometer_missing_and_flagged[aostaprgb.b1]
+ test_tap_ambiguous_area
+ test_invalid_photometer_field[spot_size_area-dims0-mm^2-1-scalar spot_size_area]
+ test_invalid_photometer_field[spot_size_area-dims1-mm-1-units for spot_size_area]
+ test_invalid_photometer_field[spot_size_area-dims2-mm^2-0-positive spot_size_area]
+ test_invalid_photometer_field[filter_id-dims3-count-7-dimensions for filter_id]
+ test_invalid_photometer_field[sample_flow_rate-dims4-L/min-1-dimensions for sample_flow]
+ test_invalid_photometer_field[sample_flow_rate-dims5-L/s-1-units or dimensions]
+ test_invalid_photometer_field[sample_flow_rate-dims6-L/min-1-Missing.*qc_sample_flow]
```

Keep context and SP2 revision handling against the supplied time values, flags
and stored attributes. Text and numeric encodings, default fill and revision
changes expose guessed times or relaxed screening.

```text
+ test_context_quality_survives_snapshot[impactor_state-4]
+ test_context_quality_survives_snapshot[impactor_state--9999]
+ test_context_quality_survives_snapshot[impactor_setting-4]
+ test_context_quality_survives_snapshot[impactor_setting--9999]
+ test_context_text_flag_values_survive_snapshot
  test_reject_unwritten_time_without_fill_attribute[i4]
  test_reject_unwritten_time_without_fill_attribute[f8]
  test_sp2_revision_quality_contract[1.0-SP2_rBC_conc]
  test_sp2_revision_quality_contract[aossp2bc60s-b1-1.0-sp2_rbc_conc]
  test_sp2_revision_quality_contract[1.1-sp2_rbc_conc]
  test_sp2_revision_quality_contract[aossp2bc60s-b1-1.1-sp2_rbc_conc]
  test_sp2_requires_qc_for_current_or_unknown_revision[aossp2bc60s-b1-1.2]
  test_sp2_requires_qc_for_current_or_unknown_revision[1.3]
  test_sp2_requires_qc_for_current_or_unknown_revision[]
```

Keep ACSM timing and efficiency handling against explicit source bounds and
separate species flags. Gaps, variable intervals, absent or misaligned context
catch inferred durations and unintended filtering.

```text
+ test_acsm_efficiencies_and_interval_ends[aosacsm.b1-classic]
+ test_acsm_efficiencies_and_interval_ends[aosacsm.b1-netcdf4]
+ test_acsm_efficiencies_and_interval_ends[aosacsmtofspec.b1-classic]
+ test_acsm_efficiencies_and_interval_ends[aosacsmtofspec.b1-netcdf4]
+ test_acsm_optional_context_and_quality
+ test_acsm_bounds_follow_source_even_when_intervals_vary
+ test_acsm_context_is_scoped_and_requires_scan_alignment
```

Keep ACSM screening against four-scan means and bit-specific assessment
labels. Vary species, missing samples and option types to detect a global or
implicit QC override.

```text
+ test_acsm_indeterminate_mean_and_snapshot[classic]
+ test_acsm_indeterminate_mean_and_snapshot[netcdf4]
+ test_acsm_assessments_are_local_to_each_species[aosacsmtofspec.b1]
+ test_acsm_assessments_are_local_to_each_species[aosacsm.b1]
+ test_acsm_indeterminate_does_not_override_invalid_data
+ test_acsm_option_requires_explicit_boolean_and_matching_stream
```

### `particula/instruments/tests/arm_met_test.py`

Keep arm_met conversion and legacy imports against direct one-box state and
timezone-equivalent instants. Each physical field, QC code and unit can
independently invalidate the selected row or misplace water.

```text
  test_file_and_fields_agree
  test_reject_unusable_row[qc_temp_mean-value0-quality flag]
  test_reject_unusable_row[temp_mean-value1-Missing]
  test_reject_unusable_row[rh_mean-value2-Missing]
  test_reject_unusable_row[atmos_pressure-value3-Missing]
  test_reject_unusable_row[qc_rh_mean-value4-per timestamp]
  test_time_units_and_species
  test_archive_import_compatibility
```

### `particula/instruments/tests/atom_amp_test.py`

Keep read_atom_amp against explicit SI conversions, midnight rollover,
constant log width and snapshot values. Distinct flags and a partial spectrum
prevent integrating missing bins as zero.

```text
  test_integrated_units_flags_and_utc
  test_spectrum_width_partial_scan_and_snapshot
```

Strengthen _icartt scaling, atom_amp._spectrum and optical bin integration.
Three scans isolate gain changes at the first, interior and last diameters.
Compare raw QC, calibrated counts and per-decade integrals by hand. A single
mislabeled channel must fail.

```text
* test_spectrum_channel_response
```

### `particula/instruments/tests/earthdata_archive_test.py`

Keep earthdata_optics and earthdata_array against original NASA cells,
component sums and independently unpacked neighbors. Products, time support,
layers and QA words expose a wrong coordinate, scale or collection.

```text
  test_merra_extinction_and_mass_archive[MERRA2_100.tavgM_2d_aer_Nx.198001.nc4-0-0.0622825734317-8e-07]
  test_merra_extinction_and_mass_archive[MERRA2_100.tavg1_2d_aer_Nx.19800101.nc4-23-0.03881103545-1.4e-05]
  test_merra_budget_archive
  test_merra_model_level_archive
  test_maiac_archive_cell
  test_array_archive_neighborhood[G2747940788-LAADS]
  test_array_archive_neighborhood[G1465827299-LAADS]
  test_array_archive_neighborhood[G2747940771-LAADS]
  test_array_archive_neighborhood[G4224281913-LAADS]
  test_array_archive_neighborhood[G3357039699-LAADS]
  test_array_archive_neighborhood[G3357096363-LAADS]
  test_array_archive_neighborhood[G3357881306-LAADS]
  test_array_archive_neighborhood[G3408658434-LARC_CLOUD]
  test_array_archive_neighborhood[G3465525329-LARC_CLOUD]
  test_array_archive_neighborhood[G3645609645-OB_CLOUD]
  test_array_archive_neighborhood[G4256361715-OB_CLOUD]
  test_array_archive_neighborhood[G4256357551-OB_CLOUD]
  test_array_archive_neighborhood[G3713121521-GES_DISC]
  test_array_archive_neighborhood[G3467910867-GES_DISC]
  test_array_archive_neighborhood[G4411407948-GES_DISC]
  test_array_archive_neighborhood[G3552765042-LARC_CLOUD]
  test_array_archive_neighborhood[G3465842278-LARC_CLOUD]
  test_array_archive_neighborhood[G3986365816-LARC_CLOUD]
  test_array_archive_neighborhood[G3986370550-LARC_CLOUD]
  test_array_archive_neighborhood[G3623528450-GES_DISC]
  test_array_archive_neighborhood[G4172329588-LARC_CLOUD]
  test_array_archive_neighborhood[G4320954636-ORNL_CLOUD]
  test_array_archive_neighborhood[G4320954637-ORNL_CLOUD]
```

Keep earthdata_station and earthdata_surface against station counts, published
cells and annual totals. Missing bands, species and spatial aggregation
exercise distinct masking and unit errors.

```text
  test_safari_station_archive
  test_global_pm25_archive
  test_us_components_archive[ec-non-urban-0.206353946]
  test_us_components_archive[nh4-non-urban-0.341773614]
  test_us_components_archive[no3-non-urban-0.41610588]
  test_us_components_archive[oc-non-urban-1.18317838]
  test_us_components_archive[so4-non-urban-1.35210694]
  test_us_components_archive[no3-urban-1.1285498]
  test_gfed_archive_annual_total
```

Keep earthdata_flight, atom_amp and earthdata_intercomparison against source
columns, separate mode integrals and channel sums. Flights, model grids and
humidity conditions distinguish bad screening from wrong bin integration.

```text
  test_flight_archive_field[ACTIVATE-LARGE-AMS_HU25_20200214_R2.ict-350-182-Org_Ave_IsoK_STP-8.37e-10]
  test_flight_archive_field[ACTIVATE-LARGE-CCN_HU25_20200214_R0.ict-10978-5424-N_CCN_stdPT-438700000.0]
  test_flight_archive_field[ACTIVATE-LARGE-LAS_HU25_20200214_R3.ict-10978-5747-nLAS_AmmSO4-475330000.0]
  test_flight_archive_field[ACTIVATE-LARGE-MICROPHYSICAL_HU25_20200214_R3.ict-10978-5549-CNgt3nm-3587200000.0]
  test_flight_archive_field[ACTIVATE-LARGE-OPTICAL_HU25_20200214_R2.ict-10978-5459-Sc550_total-8.04e-06]
  test_flight_archive_field[ACTIVATE-LARGE-PILS_HU25_20200214_R1.ict-21-10-Sodium-1.88e-09]
  test_flight_archive_field[ACTIVATE-LARGE-SMPS_HU25_20200214_R4.ict-182-104-nSMPS-2174670000.0]
  test_flight_archive_field[CAMP2EX-LARGE-APS_P3B_20190824_R0.ict-26085-15271-nAPS-8620000.0]
  test_flight_archive_field[KORUSAQ-LARGE-APS_DC8_20160418_R2.ict-12292-7084-nAPS_stdPT-1650000.0]
  test_flight_archive_field[ORACLES-UND-PCASP_P3_20160824_R0.ict-21372-10886-SPP200_CH1-1141640000.0]
  test_flight_archive_field[FIREXAQ-AOP-OPTICAL_DC8_20190715_R2.ict-12694-7482-ext_dry_532-1.5799999999999999e-07]
  test_flight_archive_field[FIREXAQ-AOP-UHSAS-TD_DC8_20190722_R0.ict-24746-12501-dNdlogDp_UHSAS_1_TD-1355000000.0]
  test_flight_archive_field[PALMS-Chem-Mass_DC8_20160729_R1.ict-33840-17370-OrgMass_PALMS-3.5242000000000004e-11]
  test_flight_archive_field[PALMS-PartType-Mass_DC8_20160729_R1.ict-33840-17370-SulfOrgNitMass_PALMS-6.0793e-11]
  test_flight_archive_field[PALMS_DC8_20160729_R4.ict-33840-17820-SulfOrgNitFrac_PALMS-0.81081]
  test_flight_archive_field[SP2-BC_DC8_20160729_R3.ict-33820-13348-BC_mass_90_550_nm-1.476e-11]
  test_atom_amp_archive_integration
  test_atom_comparison_archive[ATom1CAM5size20160729.txt-CAM5-APM-2.33e-13-40]
  test_atom_comparison_archive[ATom1GEOSsize20160729.txt-GEOS-APM-5.861e-13-40]
  test_atom_comparison_archive[ATom1_final_dndlogd.txt-ATom observations-318495711.3699141-66]
  test_flight_humidification_and_absorption_archive
  test_pcasp_archive_number_closure
```

### `particula/instruments/tests/earthdata_array_test.py`

Strengthen read_earthdata_array against a 1 × 2 × 3 OCI cube and its one-pixel
window. Compare clean and missing cells, explicit nanometres and dimensionless
depth before and after adding an offset. QA must remain an unscaled archive
code.

```text
  test_pace_scaled_aod_and_original_qa
```

Strengthen read_earthdata_array against a CPL window starting at layer one.
Two profiles with different layer counts, a fill code and native QA
distinguish a shifted mask from lost altitude conversion or masking a valid
flag.

```text
* test_cpl_layer_window
```

Keep HDF4 decoding and profile coverage against packed limits and the local
granule and cell tables. Distinguish offset order from a missing collection or
unmatched source.

```text
  test_modis_offset_convention
  test_array_profile_coverage
```

### `particula/instruments/tests/earthdata_flight_test.py`

Keep flight decoding against SI mass on the original volume basis. A missing
value and a known mass distinguish flag conversion from a spurious volume
correction.

```text
  test_sp2_mass
```

Strengthen earthdata_flight._grid and _spectrum against hand-integrated scans
with missing bins. APS changes width at 1 µm. LAS and SMPS keep declared
centers on different bases. PCASP reports counts per bin in micrometre
intervals. UHSAS midpoint edges span unequal octaves. These distinguish gain,
diameter, normalization and axis errors.

```text
  test_aps_width_switch
* test_declared_flight_bins[LAS-optical]
* test_declared_flight_bins[SMPS-electrical_mobility]
* test_pcasp_per_bin_counts
* test_uhsas_unequal_log_spacing
```

### `particula/instruments/tests/earthdata_optics_test.py`

Keep read_merra2_aod and read_maiac_aod against synthetic coordinates, packed
QA and collection metadata. Time support, windows and editions catch shifted
indices and unsupported retrievals.

```text
  test_merra2_aod[M2TMNXAER-monthly_mean]
  test_merra2_aod[M2T1NXAER-hourly_mean]
  test_maiac_window
+ test_maiac_edition_citations
```

Strengthen read_merra2_diagnostic against a later time and nonzero column
offset. A second native level, signed budget sentinel and masked cell catch
fixed indices, sign loss and fill leakage.

```text
  test_merra_native_level_and_flux[M2I3NVAER-SO4-kg kg-1-0-instantaneous]
  test_merra_native_level_and_flux[M2T1NXADG-BCEM001-kg m-2 s-1-None-hourly_mean]
```
