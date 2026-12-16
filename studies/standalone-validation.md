# Standalone validation in Particula

Use this inventory to decide what a successful command actually establishes.
It covers the [109 candidates in #1951](https://github.com/uncscode/particula/issues/1951)
at `4279f669`, checked against `e5b18b47`. All paths still exist. Of these, only the
feedstock contract, Conda runner and release test runner changed between
those revisions. The tables reflect the newer advisory drift mode, build
selection and installed smoke suite. The Lund row describes the corrected replay comparison.

- A **check** fails on the stated condition by raising or exiting nonzero.
  A **driver** produces results for interpretation. Its input validation or
  subprocess failures alone do not establish scientific agreement.
  A **helper** runs through the indicated caller.
- **Keep** means the comparison, input guard or report answers a distinct
  question. **Strengthen** marks a specific gap below. Retain the original
  cases and tolerances. No deletions or runtime savings are proposed.
- Follow each link to the implementation. Use Python 3.12 without `-O`
  since several historical checks use bare assertions. Supply the arguments
  after the script path. Brackets denote optional arguments. For modules
  that import `scripts`, run from the root with `PYTHONPATH=.` or use
  `python -m` with the dotted module name. Use Node for the browser check.

## Tooling and CI

Workflow names below refer to [the workflow definitions](../.github/workflows).
A job may run conditionally. A manual command has no direct workflow invocation
here. Unit tests of a tool are separate from running its workload.

| Source and arguments or helper | Role | Decision | Reference, failure signal and limits |
| --- | --- | --- | --- |
| [`packages/particula-aiomfac/tools/qualify_packages.py`](../packages/particula-aiomfac/tools/qualify_packages.py) `[--from-dist DIR]` | Check | Keep | AIOMFAC path workflow and PyPI candidates, build and clean pip environments. Match wheel metadata and archive contents, isolate base, backend and combined installs. Audit-only mode omits installs. |
| [`scripts/build_particula_plugins.py`](../scripts/build_particula_plugins.py) `--check` | Check | Keep | PyPI plugin validation with PyYAML. Check manifests and synchronized host payloads before packaging. Use --check alone, since --sync rewrites the payload even when combined with --check. |
| [`scripts/check_cpu_install.py`](../scripts/check_cpu_install.py) `DIR [--without-warp]` | Check | Keep | Install profiles via isolated Python (-I), GPU-extra first. Compare the same wheel's tutorial report and restart boundaries across GPU-extra and core installs, including missing-Warp rejection. CPU only. |
| [`scripts/check_doc_bundle.py`](../scripts/check_doc_bundle.py) `--wheel WHL --sdist TGZ --report JSON` | Check | Keep | PyPI candidates. Verify bundled source hashes, RECORD and version, rebuild offline and test installed lookup outside Git. A working source tree could hide omissions. |
| [`scripts/check_docs_structure.py`](../scripts/check_docs_structure.py) | Check | Keep | Documentation build. Check page ownership, links, redirects and script coverage against source navigation. No numerical execution. |
| [`scripts/check_feedstock_contract.py`](../scripts/check_feedstock_contract.py) `--external-recipe YAML [--allow-drift]` | Check | Keep | Conda workflow, PyYAML. Compare external and mirror dependencies, commands and tests. Valid drift warns in advisory mode, malformed or unavailable contracts still fail. |
| [`scripts/check_install_profiles.py`](../scripts/check_install_profiles.py) `WHEEL [--extended]` | Check | Keep | PyPI wheel matrix in fresh virtual environments. Verify candidate provenance, resolution and CLI behavior. Extended Linux job adds upgrade paths. |
| [`scripts/check_plugin_discovery.py`](../scripts/check_plugin_discovery.py) `HOST` | Check | Keep | Plugin discovery PR, scheduled and manual jobs. Ask each installed CLI for its skills and fail on missing inventory or command errors. Independent of package layout checks. |
| [`scripts/check_study_dependencies.py`](../scripts/check_study_dependencies.py) `BASE` | Check | Keep | Documentation study tables, Python and Git. Detect new pandas usage against base including downloads. This scans files without executing them. |
| [`scripts/ci_test_timings.py`](../scripts/ci_test_timings.py) `DIR` | Driver | Keep | PyPI source jobs load the pytest plugin and aggregate timing JSON. Missing reports fail. Printed rankings use complete phases and the slowest observation per node, with no speed threshold. |
| [`scripts/conda_feedstock.py`](../scripts/conda_feedstock.py) `[--full]` | Driver | Keep | Conda workflow with conda-build for selected changes. Propagate recipe/build/installed test failures. The change selector alone only determines scope. |
| [`scripts/docs_examples.py`](../scripts/docs_examples.py) `check [--changed --base BASE]` | Check | Keep | Documentation build. Validate saved bundles and selected example execution against manifests. CUDA bundle checks cannot demonstrate a fresh device run. |
| [`scripts/docs_report.py`](../scripts/docs_report.py) | Check | Keep | Documentation build. Reject missing provenance, incorrect device labels or undeclared figures when writing the execution inventory. |
| [`scripts/qualify_gpu.py`](../scripts/qualify_gpu.py) `[PATH ...]` | Check | Keep | Manual Warp CUDA and pytest. Require a successful nonempty JUnit selection with no skips or failures. CI tests the report logic separately. |
| [`scripts/qualify_measurement_import.py`](../scripts/qualify_measurement_import.py) `generate DIR then qualify DIR` | Check | Keep | Manual Polars and Linux cgroup v2, 1 GiB and no swap during qualification. Check scan totals, 60 samples and mean 129.5 per minute. Resources and timing are reports. |
| [`scripts/release.py`](../scripts/release.py) `plan` | Driver | Keep | PyPI release planning from project versions and Git. Invalid plans fail. Separate publication stages check registry visibility and artifacts. Only the planning interface is shown. |
| [`scripts/run_release_tests.py`](../scripts/run_release_tests.py) `[--installed] --suite smoke` | Check | Keep | Conda recipe and manual wheel runner. Test installed commands, water budgets and exact restart, reject skips. A source import cannot establish installation. |
| [`scripts/validate_gpu_campaign_parity.py`](../scripts/validate_gpu_campaign_parity.py) `OUTPUT` | Check | Strengthen | Manual Warp CUDA. Compare complete condensation and dilution fields and gas order to native CPU trajectories, including four condensation substeps. Separate from timing. |
| [`website/scripts/check-analytics-browser.mjs`](../website/scripts/check-analytics-browser.mjs) | Check | Keep | Manual built site with Playwright and Chromium. Intercept requests and assert analytics events and navigation in a browser. JS unit checks do not execute this command. |

## Reading the study tables

Use a disposable copy of the study with its [recorded environment](README.md),
adjacent data, compiled solvers and generated intermediates. Some scripts
write beside their source. Follow the study instructions for working directory and module paths. For example, the spectral
radiation fixture uses the repository root and a libRadtran installation
prefix. A check of saved GPU results can run on a CPU without reproducing
the GPU calculation.

None of these 90 study entry points runs as a standalone command in the
PR workflows. The documentation job scans dependencies and checks published
examples. Neither that scan nor a related pytest case constitutes a full
replay. For example, the spectral integration test consumes a fixture and
does not regenerate it with DISORT. The [SIMBA CUDA test](../scripts/tests/simba_validation_test.py)
imports `qualify_trajectory.qualify` but skips without CUDA. The
[scripts suite](../.github/workflows/pypi.yml) now includes a
[Lund comparison](../scripts/tests/lund_replay_test.py) using synthetic
histories on Python 3.12, 3.13 and 3.14.

### Bai through Jeju

| Source and arguments or helper | Role | Decision | Reference, failure signal and limits |
| --- | --- | --- | --- |
| [`bai-limonene/checks/probes.py`](bai-limonene/checks/probes.py) `CACHE OUT` | Check | Keep | PaCE probe files. Validate checksums, timestamps, bin edges and event selection before comparing paired number spectra. |
| [`bai-limonene/checks/residue.py`](bai-limonene/checks/residue.py) `RUN OUT` | Check | Keep | Conditioned 100 nm and labeled-product assays. Reject invalid Mie tables and failures of organic or marker mass closure. Report paper differences. |
| [`bai-limonene/checks/synthetic_probe.py`](bai-limonene/checks/synthetic_probe.py) `RUN CACHE OUT` | Check | Keep | July parcels through measured probe bins. Missing columns, sample heights or mismatched hours invalidate the comparison. |
| [`bai-limonene/model/check_smoke.py`](bai-limonene/model/check_smoke.py) `[--parity]` | Check | Strengthen | Dark and July smoke CSVs against fixed number (cm⁻³) and median diameter (µm). Parity compares separate CPU and CUDA outputs, not the fixed targets. |
| [`bai-limonene/model/check_week.py`](bai-limonene/model/check_week.py) | Check | Strengthen | Resolved week and SEASONAL_TMP radiation. Require 168 hours and fixed paired number, diameter and upward flux (W m⁻²) changes. |
| [`bai-limonene/model/solar_controls.py`](bai-limonene/model/solar_controls.py) | Check | Keep | July runs and SEASONAL_TMP. Check completeness and reference changes while varying source age and UV independently of the weekly mean. |
| [`braun-contrail-water/parcel/flight_checks.py`](braun-contrail-water/parcel/flight_checks.py) | Driver | Keep | Flight observations and tracer fits. Report chase dilution and binomial power for rare ice, without a concentration cutoff. |
| [`braun-contrail-water/parcel/physics/benchmark.py`](braun-contrail-water/parcel/physics/benchmark.py) | Driver | Keep | Parcel solver versus digitized Fig. 9c. Tabulate peak RH and crossing distance to expose timing shifts. |
| [`braun-contrail-water/parcel/physics/qualify.py`](braun-contrail-water/parcel/physics/qualify.py) | Check | Strengthen | Resolution banks. Reconstruct native ice mass (kg) and represented count from bins. Refinement ratios are descriptive. |
| [`braun-contrail-water/parcel/source_checks.py`](braun-contrail-water/parcel/source_checks.py) | Driver | Keep | Source and passage tables. Print seed and nonvolatile particle counts per cm³ and RH extrema. Inspect tracer mismatch separately from the thermal model. |
| [`braun-contrail-water/parcel/thermal_check.py`](braun-contrail-water/parcel/thermal_check.py) | Driver | Keep | Thermal banks and observations. Rank outlet perturbations by fold error in detected ice per kg. No acceptance threshold. |
| [`braun-contrail-water/plume/diagnose.py`](braun-contrail-water/plume/diagnose.py) | Check | Keep | Plume solutions. Check solver success, optical diameter against a dry GPU result and distinct wet mass, exposing non-unique histories. |
| [`cloud-1833/ammonia-sequence/check_rates.py`](cloud-1833/ammonia-sequence/check_rates.py) | Check | Keep | Add the sibling charge-evaporation directory to PYTHONPATH. Compare the energy table with signed source-note transitions. Compare capture (cm³/s) and evaporation (1/s) separately for neutral and both charge signs. |
| [`cloud-1833/charge-evaporation/diagnose.py`](cloud-1833/charge-evaporation/diagnose.py) `OUT` | Check | Keep | Saved event ledgers. Check births, charge, sulfate closure and disabled-process controls. Residuals and dark decay are diagnostics. |
| [`cloud-1833/charge-evaporation/verify_kernel.py`](cloud-1833/charge-evaporation/verify_kernel.py) `LIB TARGET` | Check | Keep | CUDA shared library versus solvable event probabilities. Check count balance and six-sigma sampling bounds plus one event, not exact random histories. |
| [`cloud-1833/eddy-twenty/wall_check.py`](cloud-1833/eddy-twenty/wall_check.py) | Check | Keep | Eddy rates versus diffusion floor across diameters. Reject wall loss below the analytic limit in 1/s. |
| [`cloud-1833/full-transfer/threshold_check.py`](cloud-1833/full-transfer/threshold_check.py) | Driver | Keep | Saved spectra. Plot alternative measured-signal cutoffs, keeping unavailable comparisons separate from censored values. |
| [`cloud-1833/full-transfer/verify.py`](cloud-1833/full-transfer/verify.py) `OUTPUT` | Check | Keep | Frozen replay after rescoring. Match NPZ keys and arrays and exact CSVs including threshold results. Tests reproducibility, not instrument accuracy. |
| [`cloud-1833/inverse-model/source/audit.py`](cloud-1833/inverse-model/source/audit.py) | Check | Keep | INVERSE_SOLVER and AUDIT_SOLVER. Require particle, cluster and acid closure and unchanged spectra across entry choices with accounting enabled. |
| [`cloud-1833/inverse-model/source/check_batch.py`](cloud-1833/inverse-model/source/check_batch.py) | Check | Keep | Chosen fit archive and solver. Redispatch individual 288-bin cases against batched densities and acid traces to detect indexing drift. |
| [`cloud-1833/particle-resolved/benchmark.py`](cloud-1833/particle-resolved/benchmark.py) `OUT` | Driver | Keep | Particle histories versus frozen sectional fit. Report differences between representations without treating one grid as exact. |
| [`cloud-1833/source/controls.py`](cloud-1833/source/controls.py) `controls` | Helper | Keep | Called by source/study.py with data and train/test splits. Write particle-entry and fit-flexibility controls for comparison, no score cutoff. |
| [`cloud-edge-surfactants/inventory_check.py`](cloud-edge-surfactants/inventory_check.py) | Driver | Keep | Published paired RH and molarity axes. Convert molecule inventory and wet area to an upper bound in µmol/m². Inspect digitization sensitivity. |
| [`dunne-cloud/analysis/benchmarks.py`](dunne-cloud/analysis/benchmarks.py) | Check | Keep | Dunne input and supplement. Check reproduced baseline calculations, report empirical and digitization limits separately. |
| [`dust-tray-retention/measurement_check.py`](dust-tray-retention/measurement_check.py) | Check | Keep | Measured early and late spectra. Require percentage normalization and baseline median recovery before varying weak channels and diameters. |
| [`dust-tray-retention/monotone_check.py`](dust-tray-retention/monotone_check.py) | Check | Keep | Same spectra, independent linear program. Check solver, total variation objective, unit mass and nonincreasing weights, not just the median. |
| [`hyytiala-ice-burst/source/autodiff/diagnostics.py`](hyytiala-ice-burst/source/autodiff/diagnostics.py) `[--dest DIR]` | Check | Keep | Autodiff challenges and routing envelope. Check numerical agreement and fitted worst-case residual against the optimizer objective. |
| [`hyytiala-ice-burst/source/spectra/check_spectra.py`](hyytiala-ice-burst/source/spectra/check_spectra.py) `COMPACT RADAR EVENT_DIR OUT` | Check | Strengthen | Radar moments and compact spectra. Check height alignment, report velocity sign and power errors. No scientific cutoff on reported differences. |
| [`hyytiala-ice-burst/source/wind-radar/column/check_camera.py`](hyytiala-ice-burst/source/wind-radar/column/check_camera.py) `CAMERA OUT` | Driver | Keep | Camera and radar passbands. Report surface flux comparisons without rejecting a particular speed mismatch. |
| [`hyytiala-ice-burst/source/wind-radar/column/check_units.py`](hyytiala-ice-burst/source/wind-radar/column/check_units.py) `COMPACT RADAR OUT` | Check | Strengthen | h5dump and released reflectivity. Gate range alignment, report dB residuals after summing linear power. Height agreement cannot validate power. |
| [`jeju-chamber/check_band_recovery.py`](jeju-chamber/check_band_recovery.py) `RESULTS [--plot-data ZIP]` | Check | Keep | Welas public CSVs versus 1 s replay. Verify run, minute and bin identity, then integrate log-width spectra against native counts in three diameter bands. |

### Liu through SIMBA

| Source and arguments or helper | Role | Decision | Reference, failure signal and limits |
| --- | --- | --- | --- |
| [`liu-terpene/checks/retained_pool.py`](liu-terpene/checks/retained_pool.py) `[--output DIR]` | Driver | Keep | Liu cyclic versus acyclic SOA loss. Report retained pool and marker bounds against holdouts without fitting kinetics. |
| [`liu-terpene/model/density_check.py`](liu-terpene/model/density_check.py) `[--out DIR]` | Driver | Keep | Recompute cubed aerodynamic diameter ratios under density shifts to expose conversion sensitivity. |
| [`liu-terpene/sources/check_sample_times.py`](liu-terpene/sources/check_sample_times.py) | Driver | Keep | Match digitized Fig. 4 times against printed Fig. 3 and S4 legends. Flag overlapping or unmatched points in the table only. |
| [`liu-terpene/sources/peak_check.py`](liu-terpene/sources/peak_check.py) | Driver | Keep | Calibrate pixels to nm on each panel. Compare cubed mode shifts to observed volume fractions, without assuming full spectra. |
| [`liu-terpene/transport/grid_check.py`](liu-terpene/transport/grid_check.py) `[--out DIR]` | Driver | Keep | Refine the transport grid near the humid 90 nm proposal and report sensitivity to resolution. |
| [`liu-terpene/viscosity/radial/controls.py`](liu-terpene/viscosity/radial/controls.py) `OUT` | Check | Keep | Radial solver versus absorbing-sphere series at four Fourier numbers. Fail above 0.0005 tracer fraction error at 320 shells. Coarser grids show convergence. |
| [`lund-freezing/cloud-eddy/controls.py`](lund-freezing/cloud-eddy/controls.py) `OUT` | Check | Keep | Lund flow and freezing fixtures on CUDA. Compare CPU and GPU transfer arrays, counts and phase budgets before using fitted sources. |
| [`lund-freezing/cloud-sources/check_inputs.py`](lund-freezing/cloud-sources/check_inputs.py) `FOLDER` | Check | Keep | Source spectra, earlier rates, mineral tables and campaign ledgers. Check fresh and aged weights, inversion and headline totals. |
| [`lund-freezing/cloud-sources/check_selected.py`](lund-freezing/cloud-sources/check_selected.py) `LEDGER EXPECTED` | Check | Keep | Eleven configured experiments against published CSV. Match case identity and six endpoint quantities, including separate liquid and ice paths. |
| [`lund-freezing/cloud-sources/replay_check.py`](lund-freezing/cloud-sources/replay_check.py) `PRODUCTION REPLAY` | Check | Strengthen | Corrected here. Full JSONL ledgers, optionally gzipped. Compare normalized experiments, device, endpoints, diagnostics and named history fields. See the replay procedure below. |
| [`mt-soledad/source/check.py`](mt-soledad/source/check.py) | Check | Keep | Mt. Soledad pilot and optical scores. Check day count, fitted transfer and the independent June 10 AIOMFAC calculation. |
| [`pallas-activation/phase_checks.py`](pallas-activation/phase_checks.py) | Check | Keep | Pallas phase model. Check binary equilibrium residual below 10⁻⁶. Ninni Table 1 sorbitol discrepancies and phase results are reports. |
| [`pallas-cloud-probes/source/check_manuscript.py`](pallas-cloud-probes/source/check_manuscript.py) `DIR` | Check | Keep | Replayed Pallas distributions, uncertainty and method tables. Match rounded cm⁻³ totals, signed contrasts, intervals and sizing errors to manuscript values. |
| [`pallas-cloud-probes/source/optics/verify.py`](pallas-cloud-probes/source/optics/verify.py) `[DIR]` | Check | Keep | Optical tables and CPU image quadrature. Check angular normalization, annulus bounds and GPU agreement separately from measured count differences. |
| [`pallas-cloud-probes/source/verify.py`](pallas-cloud-probes/source/verify.py) | Check | Keep | Raw September probe files versus saved summaries. Rebuild 4,283 paired minutes, integrate unequal log bins and check day signs and matched weights. |
| [`parcel-composition/aging/checks.py`](parcel-composition/aging/checks.py) `CARRIERS GENERIC FINE HALF` | Check | Keep | Aging runs. Compare carrier and generic inventories, species sums and multiplicity before exporting refinements. |
| [`parcel-composition/boreal/checkpoint.py`](parcel-composition/boreal/checkpoint.py) `CHECKPOINT [--source DIR]` | Check | Keep | Restart payload versus live state. Check member arrays and generator state exactly to detect lost lineage. |
| [`parcel-composition/boreal/checkpoint_bytes.py`](parcel-composition/boreal/checkpoint_bytes.py) `CHECKPOINT OUT` | Check | Keep | Reconcile byte accounting by dry size with checkpoint content. Storage totals cannot establish a valid restart. |
| [`parcel-composition/boreal/qualify.py`](parcel-composition/boreal/qualify.py) `BASE TABLE` | Check | Keep | Layered scattering (scattnlay) from independent boundary conditions versus sampled lookup. Detect interpolation or optical normalization errors. |
| [`parcel-composition/boreal/redraw_audit.py`](parcel-composition/boreal/redraw_audit.py) `ROOT SELECTION OUT` | Check | Keep | Checkpoint cohort and redraws. Check class identities, counts and reconstructed moments before reporting variation and bytes. |
| [`parcel-composition/boreal/redraw_checkpoint.py`](parcel-composition/boreal/redraw_checkpoint.py) `fit_box, draw_box, serialize, load` | Helper | Keep | Used by redraw_audit and response_pairs. Reject invalid size boundaries and check constraints during reconstruction. No CLI. |
| [`parcel-composition/boreal/response_optics_check.py`](parcel-composition/boreal/response_optics_check.py) `ROOT OUT` | Check | Keep | Direct layered Mie (scattnlay) versus interpolation on response samples. Reject deviations beyond the 1% sample criterion. |
| [`parcel-composition/boreal/response_step_check.py`](parcel-composition/boreal/response_step_check.py) `ROOT OUTPUT` | Driver | Keep | Compare one 75 s response with three 25 s steps on the same state. Record finite-step sensitivity separately from scattering errors. |
| [`parcel-composition/boreal/stage_two_controls.py`](parcel-composition/boreal/stage_two_controls.py) `ROOT OUTPUT` | Check | Keep | Restore full checkpoints and verify final state and RNG identity. Report population, timestep and stream sensitivities without fixed error cutoffs. |
| [`reach-droplets/model/mechanism_checks.py`](reach-droplets/model/mechanism_checks.py) | Driver | Keep | Fan-off transport and merger interventions in the Reach calculation. Compare mechanism effects without fitting a score threshold. |
| [`reach-droplets/model/resolved_check.py`](reach-droplets/model/resolved_check.py) `RUN FLOW KERNEL` | Check | Keep | Resolved 576-cell simulation. Check optical sampling, wet volume and valid particle indices separately from the sectional controls. |
| [`sabre-small-mode/chemistry/cold_acid_check.py`](sabre-small-mode/chemistry/cold_acid_check.py) | Check | Keep | SABRE pure-acid comparison to Tabazadeh Table 2. Reject out-of-domain inputs. Predicted pressure differences are reported. |
| [`simba/qualify_trajectory.py`](simba/qualify_trajectory.py) `OUTPUT` | Check | Keep | SIMBA Warp CPU and actual CUDA versus an independent trajectory, refinement and finite differences. Check scaled gradients with vapor, mass and size channels isolated. |

### Radiation, Voliotis, weighted particles and sea spray

| Source and arguments or helper | Role | Decision | Reference, failure signal and limits |
| --- | --- | --- | --- |
| [`spectral-radiation/benchmark/bai.py`](spectral-radiation/benchmark/bai.py) `[--source FILE]` | Driver | Keep | Four-layer Bai optical moments. Report absolute and paired reflectance error. A small difference could conceal a common bias. |
| [`spectral-radiation/benchmark/directional.py`](spectral-radiation/benchmark/directional.py) `PREFIX` | Driver | Keep | External DISORT comparison at glint and off-glint angles for land and sea. Radiance residuals are reports, not flux criteria. |
| [`spectral-radiation/benchmark/disort.py`](spectral-radiation/benchmark/disort.py) `[PREFIX]` | Driver | Keep | C DISORT paired flux and directional radiance. Solver failure or unexpected shape raises. Inspect W/m² and W/m²/sr errors separately. |
| [`spectral-radiation/benchmark/earth.py`](spectral-radiation/benchmark/earth.py) `[PREFIX] [--reference-only]` | Driver | Keep | AFGLUS and TSIS-1 broadband comparison with REPTRAN. Reject misaligned bands, report spectral integration differences. |
| [`spectral-radiation/benchmark/generate_reference.py`](spectral-radiation/benchmark/generate_reference.py) `PREFIX` | Driver | Keep | Generate layer absorption with libRadtran 2.0.6. The shortwave tests use saved gas tables. Reject missing diagnostics, mismatched wavelengths or inconsistent dimensions. This produces the reference. |
| [`spectral-radiation/benchmark/low_sun.py`](spectral-radiation/benchmark/low_sun.py) `PREFIX` | Driver | Keep | Compare plane-parallel and pseudo-spherical DISORT at low Sun. Inspect geometry sensitivity, no native solver acceptance bound. |
| [`spectral-radiation/benchmark/native_fixture.py`](spectral-radiation/benchmark/native_fixture.py) `PREFIX` | Driver | Keep | Generate a fixture using external C DISORT. Downstream tests consume a fixed reference. Regeneration alone checks no native result. |
| [`spectral-radiation/benchmark/warp_scaling.py`](spectral-radiation/benchmark/warp_scaling.py) | Check | Keep | Warp CUDA versus CPU upward flux at 1, 16 and 64 columns. Check every column. Report warm synchronized timings separately from preparation. |
| [`voliotis-2022/joint/chains/chain_checks.py`](voliotis-2022/joint/chains/chain_checks.py) | Check | Keep | Voliotis CUDA chain extension. Require nested agreement and active transfer. Mass closure and minimum pool are reports. |
| [`voliotis-2022/joint/discovery/audit.py`](voliotis-2022/joint/discovery/audit.py) | Check | Keep | Saved discovery rounds versus recomputed results. Verify consistency before reporting final rate profiles. |
| [`voliotis-2022/joint/discovery/checks.py`](voliotis-2022/joint/discovery/checks.py) | Check | Strengthen | Require cross-reaction refinement against solve_ivp and a hidden pathway with transfer but no observable effect. Analytical self-reaction errors are only recorded. |
| [`voliotis-2022/joint/discovery/smoke.py`](voliotis-2022/joint/discovery/smoke.py) | Check | Keep | Nested wall-model predictions and GPU inventory before discovery. Detect a changed baseline before fitting. |
| [`voliotis-2022/joint/milestone2/verify.py`](voliotis-2022/joint/milestone2/verify.py) | Check | Strengthen | Saved milestone files, fixed size inputs and search rounds. Reject missing coverage. Lineage is checked only when lineage.json exists. |
| [`voliotis-2022/joint/pathway_checks.py`](voliotis-2022/joint/pathway_checks.py) | Check | Keep | Two-sink analytic reservoir and pure-component controls. Check selective diversion and untouched lanes. |
| [`voliotis-2022/joint/resolved/verify.py`](voliotis-2022/joint/resolved/verify.py) | Check | Keep | Manchester particle tables. Recover number density from known volumes and spectra to catch unit and population scaling errors. |
| [`voliotis-2022/joint/resolved/water_control.py`](voliotis-2022/joint/resolved/water_control.py) | Driver | Keep | Size-selected versus bulk water on identical particle paths. Inspect selection effects without treating the bulk response as a target. |
| [`voliotis-2022/joint/verify.py`](voliotis-2022/joint/verify.py) | Check | Strengthen | Saved joint study. Check analytic references, sample sizes and reconstructed errors against archived fits. An empty CUDA file glob skips budget checks. |
| [`voliotis-2022/joint/wall_checks.py`](voliotis-2022/joint/wall_checks.py) | Check | Keep | Independent CPU wall histories versus GPU and a zero-product control. Detect coupled loss and seed discrepancies. |
| [`voliotis-2022/verify.py`](voliotis-2022/verify.py) | Driver | Keep | Run 5 transfer envelope and count fit. Compare coarse peaks and interpolated trajectories against 3 s steps. Errors are tabulated. |
| [`weighted-particle-embedding/benchmark.py`](weighted-particle-embedding/benchmark.py) `ROOT CELL CHECKPOINT` | Driver | Keep | Torch CUDA timing and storage on saved pulse inputs. Invalid configurations fail. No minimum throughput or forecast skill. |
| [`weighted-particle-embedding/condensation_audit.py`](weighted-particle-embedding/condensation_audit.py) `FOLDER` | Driver | Keep | Compare lookup coefficients, fitted weights and vapor substeps. Out-of-table radii fail, refinement errors are reported. |
| [`weighted-particle-embedding/diagnostic_trajectory.py`](weighted-particle-embedding/diagnostic_trajectory.py) `ROOT CHECKPOINT OUTPUT` | Check | Keep | Check encoder identity, pulse configuration and finite observables. Report native versus forecast errors in physical units without renormalizing bins. |
| [`weighted-particle-embedding/kernel_transfer_audit.py`](weighted-particle-embedding/kernel_transfer_audit.py) `[FOLDER]` | Check | Keep | Native Particula collision laws versus physical formulas. Reject aggregate rate errors above 10⁻⁶ percent for physical formulas. Learned transfer errors are reported. |
| [`weighted-particle-embedding/kernel_transfer_shear_check.py`](weighted-particle-embedding/kernel_transfer_shear_check.py) `[FOLDER]` | Check | Keep | Warp and Torch CUDA. Check native and sampled shear histories before comparing independent event seeds and finer clocks. Error distributions are reports. |
| [`weighted-particle-embedding/quadrature_validation.py`](weighted-particle-embedding/quadrature_validation.py) `ROOT OUT` | Check | Keep | Native quadrature histories. Reject empty inputs, changed IDs or source digests before computing per-observation forecast errors. |
| [`weighted-particle-embedding/repeated_validation.py`](weighted-particle-embedding/repeated_validation.py) `ROOT OUT` | Check | Keep | Repeated pulse schedules. Check cohort uniqueness, independent families and equality of shared prefixes before evaluating transfer. |
| [`weighted-particle-embedding/validate_horizons.py`](weighted-particle-embedding/validate_horizons.py) `ROOT OUTPUT PATH ...` | Check | Keep | Refined pulse histories. Check two-leg inventory and member consistency before comparing time-resolved contrasts. |
| [`xiong-sea-spray/models/aiomfac/coating/parameter-fit/audit.py`](xiong-sea-spray/models/aiomfac/coating/parameter-fit/audit.py) | Driver | Keep | Xiong coating fit. Report activity gradient, electroneutrality and phase-grid sensitivity. Inspect printed convergence flags. |
| [`xiong-sea-spray/models/aiomfac/coating/parameter-fit/reciprocal_check.py`](xiong-sea-spray/models/aiomfac/coating/parameter-fit/reciprocal_check.py) | Driver | Keep | Compare reciprocal onset prediction with actual feed humidity range. Record missing onset separately from lack of RH coverage. |
| [`xiong-sea-spray/models/aiomfac/native_check.py`](xiong-sea-spray/models/aiomfac/native_check.py) `--tag TAG` | Check | Keep | Fixed-forcing sodium reduction, default CUDA. Check elemental closure and inventory differences below 0.001 mol per original mol of sodium. |
| [`xiong-sea-spray/models/aiomfac/thermo/verify.py`](xiong-sea-spray/models/aiomfac/thermo/verify.py) | Driver | Keep | Direct AIOMFAC roots versus interpolation and sulfate saturation. Report on-grid and off-grid errors separately, no acceptance threshold. |

## Decisions and limits

- **Lund replay, corrected here.** Comparing the values of JSON objects
  positionally could hide a renamed quantity or reject reordered fields.
  Match by quantity within each sample and keep chronological order.
  The [replay procedure](lund-freezing/README.md) distinguishes the comparison of two
  ledgers from the published endpoint check.
- **Bai smoke and week, follow-up.** Match nonempty updraft speed indices before
  comparing CPU and CUDA values. Equal arrays alone cannot detect different
  sampled velocities. For the week, check time coverage before interpolation
  to prevent a missing endpoint from being silently extended.
- **Braun and Hyytiälä, follow-up.** Keep refinement and radar residuals
  descriptive until tolerances are justified. Flag empty comparison masks
  and record sample counts. Test a power scale change and a reversed velocity
  axis independently of range alignment.
- **Voliotis, follow-up.** Check the analytical self-reaction separately
  from the cross-reaction. The final refinement test uses only the last
  partner. Require matching saved runs before summarizing budgets and
  disclose missing lineage inputs.
- **GPU campaign, follow-up.** Require a nonempty set of both equivalent
  process families before writing a qualified report. The current loop
  compares each selected case but would also finish with no matching cases.

### Changes since the starting inventory

The following additions are outside the original counts. Keep them separate
from the older checks because they use different inputs and references.

- [Super-droplet audit](../scripts/super_droplet_study/audit.py) is a check.
  Run `python -m scripts.super_droplet_study.audit` to reject changes to
  the frozen input hashes. The [script tests](../scripts/tests/super_droplet_study_test.py)
  also call the report audit with perturbed evidence. Running the module
  alone does not validate a complete campaign.
- [Rosati replay](rosati-salt/replay.py) is a manual CUDA check. It verifies
  archive hashes, child success and plotted series against saved CSVs. Replotting saved salt data
  cannot establish device parity.
- [Wuhan replay](wuhan-ice/replay.py) is a manual driver in a fresh output
  directory. It stops on stage failures, including the [CPU reference](wuhan-ice/reference.py)
  mass budget and [scoring](wuhan-ice/score.py) input checks. Separately run
  [parity.py](wuhan-ice/parity.py) there on the generated controls. It checks
  finiteness and **prints** CPU/CUDA arrival disagreements and time errors.
  [Timing](wuhan-ice/timing.py) generates an independent time integration
  for comparison with spatial stepping.

This is a source and workflow audit. It does not qualify the historical
datasets, external solvers, installed packages or devices, or measure hosted
costs. A reproduction claim needs the owning study's inputs and actual run.
