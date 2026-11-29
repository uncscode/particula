---
name: particula-data-arm
description: "Discover and download ARM datastreams, verify original files and convert quality-screened ARM surface meteorology to Particula EnvironmentData."
---

# Use DOE ARM data

Use the selected environment's `guide/data-model/arm.md` for the tested SGP case. For account setup use `setup-data-sources`. Select the site, facility, instrument, processing level and UTC interval. Query with `particula-data arm-list STREAM START END` and download the returned filename with `particula-data arm-download FILENAME TARGET`. Tape-only files may require an ARM archive order.

Run `particula-data verify TARGET` and retain the receipt alongside the file. Compare checksums when the archive and an example use the same filename. For the verified January 1, 2019 SGP MET file, the first temperature is 273.807 K; the public test fixture gives 274.727 K.

Use `read_arm_environment(path, when)` from `particula.data.sources` with an aware datetime to select a single classic NetCDF MET observation. For already-decoded station fields use `arm_environment_from_fields` with UTC timestamps, source units, missing markers and all three QC arrays. Supply non-water ratios in model order and an explicit water index for multispecies cases. Preserve failed QC and gaps in the comparison. SMPS spectra require a separate product mapping and instrument diameter bounds.
