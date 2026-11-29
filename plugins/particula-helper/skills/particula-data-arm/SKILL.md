---
name: particula-data-arm
description: "Discover and download ARM datastreams, verify files and process surface meteorology and aerosol instrument measurements in Particula."
---

# Use DOE ARM data

Use the selected environment's `guide/data-model/arm.md` for the tested SGP case. For account setup use `setup-data-sources`. Select the site, facility, instrument, processing level and UTC interval. Query with `particula-data arm-list STREAM START END` and download the returned filename with `particula-data arm-download FILENAME TARGET`. Tape-only files may require an ARM archive order.

Run `particula-data verify TARGET` and retain the receipt alongside the file. Compare checksums when the archive and an example use the same filename. For the verified January 1, 2019 SGP MET file, the first temperature is 273.807 K; the public test fixture gives 274.727 K.

Use `read_arm_environment(path, when)` from `particula.instruments` with an aware datetime to select a single classic NetCDF MET observation. For already-decoded station fields use `arm_environment_from_fields` with UTC timestamps, source units, missing markers and all three QC arrays. Supply non-water ratios in model order and an explicit water index for multispecies cases. Preserve failed QC and gaps in the comparison.

For aerosol measurements, use the ARM datastream profiles in `guide/data-model/arm-aerosol.md`. Call `read_arm_aerosol` from `particula.instruments` on the verified local file. Keep diameter basis, bin bounds, QC, and the source-reported total with each spectrum. For scalar products, check the quantity and SI unit before comparing instruments.
