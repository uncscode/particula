---
name: particula-measurements
description: "Read particle-counter logs and mobility-sizer spectra, validate custom instrument profiles, preserve measurement quality flags, and stream large Particula datasets to Parquet."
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
survive the round trip. For cross-instrument alignment or calibration recipes,
verify that the installed version exposes the processing API. Match clocks,
inlet, coverage and sampling basis before combining measurements.

For installed documentation and older-version lookup, use the bundled
[version-matched documentation guide](../../references/sources.md).
