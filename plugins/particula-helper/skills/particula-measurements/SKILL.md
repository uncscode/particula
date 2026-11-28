---
name: particula-measurements
description: "Import CPC and SMPS data, align instrument campaigns on UTC windows, apply quality policies and dated calibrations, and replay derived measurement products from Python, YAML or JSON."
---

# Instrument measurements

Use `python -m particula_docs` in the selected environment to locate
`guide/data-model/measurements.md` and `studies/examples/measurement_import.py`.
Check for the measurement API and optional `data` dependencies. Choose the
reader from the export layout, clock and reported quantities. A CPC 3010
counter log and a TSI AIM number-weighted mobility spectrum have different
output types and units.

Inspect a built-in definition with `particula.data.describe_profile("cpc-3010")`
or `describe_profile("smps-aim")`. For a custom export, adapt a named JSON or
YAML profile, run `validate_profile(profile, source=path).raise_for_errors()`
and inspect the source layout before import. Use `Instrument(profile).read(path)`
for an in-memory result. Preserve source identity, scan IDs, physical line
spans, repaired fragments, nulls, flags, coordinates and units. Set the
deployment timezone for a local calendar clock.

A CPC count rate needs calibrated volumetric sampling flow on the same basis
to give number concentration. An AIM export reports number per decade of
mobility diameter. Keep segment-specific grids and correction flags, and
compare `MobilityNumberSpectrum.integrated_number()` with the vendor total
using the reported channels per decade. A missing channel makes a scan
total unknown. For each QC exclusion report its flag, affected interval and
remaining sample count.

For data larger than memory use `import_to_parquet` with the selected profile,
reopen with `open_measurement`, and project and filter `lazy_frame` and
`lazy_issues` before collecting. Check that sample identities, units and flags
survive the round trip.

## Compare instruments on a common clock

Follow `guide/data-model/measurement-collections.md`. Give each deployment a
distinct name in a `MeasurementCollection`. For minute summaries, select a
half-open UTC interval with `select_time(start, stop)`, then call
`average(every="1m", origin=start, weighting="sample", fields=fields)` and
`align_windows(how="grid")`. Inspect each field’s contributor counts alongside
its values. A window with zero contributors has a null mean. Apply vendor flag
exclusions per member and scope a `CampaignEvent` to the affected deployment,
field and interval. Keep the window object to save the policy with the results.

Use exposure weighting only with verified acquisition durations. A nominal
scan period cannot establish live sampling time. For individual readings on
different clocks, choose a justified `match_nearest` tolerance and inspect
the signed time offsets. This exploratory match differs from the exact UTC
pairing used by the calibrated concentration operation.

## Calibrate and replay derived products

Use `guide/data-model/measurement-processing.md` and the worked
`studies/examples/calibrated_particle_count.py`. For a lab operation, register
a named, versioned `MeasurementProcess` with an `OperationRegistry`. Declare
input and output quantities and units with `FieldContract`. Attach dated
`Calibration` records to the instrument deployment. Check certificate coverage
at the observation timestamps, especially across a calibration change.

The built-in `particula.particle_counter.number_concentration` operation binds
`rate` and `sample_flow` by role. It requires unique exact UTC matches and
compatible inlet and volume basis. Verify that both measurements sampled the
same air over compatible exposures. At 100 counts/s, 0.60 L/min gives
10 particles/cm³ and 1.20 L/min gives 5. A measured zero rate and positive
flow gives zero. A missing or nonpositive flow yields a flagged null.

Run a bound Python pipeline or call `run_recipe` with the YAML/JSON recipe,
named input products, registry and destination. Reopen the derived dataset with
`open_measurement` and inspect the parent product IDs, contributing scan IDs,
quality flags and calibration references. For replay, supply the original
inputs and matching operation versions. A saved product can be read directly.

For installed documentation and older-version lookup, use the bundled
[version-matched documentation guide](../../references/sources.md).
