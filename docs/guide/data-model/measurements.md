# Read instrument measurements

Install the instrument readers and Matplotlib with `pip install "particula[data]"`.
Use `particula.data` for a new delimited format and `particula.instruments`
for a named instrument. A measurement carries a Polars scan table, its units,
the source profile, any coordinate grids, and diagnostics.

## Start with a local instrument file

Use the [counter and mobility-sizer walkthrough](../../studies/examples/measurement_import.py)
for a first import. Its two short files let you check a result against the
original text: two split logger lines form one counter reading, while the
sizer's bin concentrations sum to its printed scan total. Choose a profile
by instrument and export layout. The counter yields a count rate in counts/s;
the integrated sizer spectrum yields a number concentration in cm⁻³.

For a new delimited layout, [map its columns with a custom profile](#choose-an-import-profile).
For a long recording, [stream the rows to Parquet](#work-with-a-dataset-larger-than-memory)
before selecting columns or calculating averages.

### Cite the measurement and its processing

Use a separate collector for each import to see which instrument and size
convention support each result. This example uses the two excerpts bundled
with Particula. The named readers select the same built-in profiles as
`ParticleCounter().read` and `MobilitySizer().read`.

```python
from particula import citations
from particula.instruments import read_mobility_sizer, read_particle_counter
from particula_docs import documentation_path

files = documentation_path() / "data/measurement-import"
with citations.collect() as counter_run:
    counter = read_particle_counter(files / "counter.csv")
with citations.collect() as sizer_run:
    sizer = read_mobility_sizer(files / "mobility.csv")

print(counter_run.cite().explain("TSI3010"))
print(sizer_run.cite().explain("TSI2012AerosolStatistics"))
```

The first logger record gives **32,660 counts/s**. A number concentration
requires the sample flow. Coincidence prediction and correction each have
their own citation when called explicitly. The ARM fine and ultrafine
counters already report concentration.

The AIM scan reports number per decade of electrical mobility diameter.
The reader converts nm to m and cm⁻³ to m⁻³. It keeps the vendor total and
correction settings. It performs no inversion. To check the printed total,
divide the sum of the 203 channel values by 128 channels per decade.
Convert back to cm⁻³ by dividing by 10⁶. The result, 2,168.99816 cm⁻³,
rounds to the printed 2,169.00 cm⁻³.
The flow and incomplete-scan warnings still matter when deciding whether
to use the scan.

The report distinguishes supplied spectra from local calculations.
For example, the ARM and ORACLES PCASP readers divide each bin concentration
by its log₁₀ diameter width. The [ARM POPS reader](arm-aerosol.md#choose-a-pops-size-calibration)
selects one of two supplied calibrations. The ATom AMP reader cites the
provider's description of the spectrum retrieval. The provider did that
work before the file was read.

Keep the file manifest and download receipt with the report. The ATom and
SAFARI readers cite dataset records as `Definition` sources for the fields.
Those citations alone cannot establish which edition supplied a local file.
The MAIAC reader selects a `Dataset` source after checking the embedded
collection and edition. Use `report.explain(key)` to check these roles before
using a BibTeX or CSL JSON export, which omits the reasons for citation.

An ARM stream name alone cannot establish the dataset for a site and time.
Only exact copies of the built-in delimited profiles select their instrument
sources. Generic storage imports and subsequent lazy queries have no
automatic instrument attribution. Check remaining gaps before publication.

## Authenticate once and download archive files

Use `particula.data.sources` to find, download, and verify original archive
files. Use `particula.instruments` for instrument-specific processing and
analysis, such as applying ARM MET quality flags and converting the measured
temperature, pressure, and humidity into model inputs. For size distributions,
optics, composition and particle counters, see [ARM aerosol instruments](arm-aerosol.md).

Compare the available measurements, reanalysis and terrain in the
[data sources table](../data-sources/index.md). For providers that require
credentials, use the setup steps below and follow the provider's walkthrough.

To use `particula-data`, activate a Python 3.12+ environment in your project.
If you need to create one, use the commands for your shell.

| Shell | Create the environment | Activate it |
| --- | --- | --- |
| Bash or Zsh on Linux or macOS | `python3 -m venv .venv` | `source .venv/bin/activate` |
| PowerShell on Windows | `py -3 -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |
| Command Prompt on Windows | `py -3 -m venv .venv` | `.venv\Scripts\activate.bat` |

Install Particula with credential storage and check the archive commands.

```text
python -m pip install "particula[auth]>=0.5.0"
particula-data --help
```

The help output should list `login`, `status`, `logout` and the
archive commands. If the command is missing, try
`python -m particula.data.sources --help` in the same environment.

`login` prompts for the token with hidden input. The optional `auth` extra
stores credentials under your OS account in Linux Secret Service, macOS
Keychain or Windows Credential Manager. Unlock the desktop credential store
if prompted. A fresh terminal using the same account can reuse the token.
`status` reports its source. The first protected request checks provider
access. Run `login` again to replace an expired token. Use `logout` to
remove the saved entry and the provider portal to revoke the token itself.

For a batch job, supply the following variables through the job's secret
store. The base installation supports this path. An environment token takes
precedence over the saved credential and remains active until unset.

| Provider | Environment variables |
| --- | --- |
| ARM | `PARTICULA_ARM_USERNAME` and `PARTICULA_ARM_TOKEN` together |
| [EarthCARE](../data-sources/earthcare.md) | `PARTICULA_EARTHCARE_TOKEN` for a short-lived access token. To save a [90-day MAAP offline token](../data-sources/earthcare.md#download-through-esa-maap) use `particula-data login earthcare --offline`. [JAXA SFTP](../data-sources/earthcare.md#download-through-jaxa-g-portal-over-sftp) uses a separate SSH key. |
| Earthdata | `PARTICULA_EARTHDATA_TOKEN` |
| Copernicus ADS | `PARTICULA_COPERNICUS_TOKEN` |

### Verify an archive file offline

Each completed download writes a JSON receipt under
`.particula-provenance/` in the target file's directory. The receipt records
the provider, source identifier, retrieval time, byte count, SHA-256 and
available product, selection and citation information. Downloading from a
bare NASA URL can leave catalog fields unknown. Follow the dataset reference
for the provider's publication citation.

Run `particula-data verify FILE`, substituting your local path, or call
`verify_download(path)` from `particula.data.sources`. Both rehash the file and
return the matching receipt offline. Keep the original local filename and
copy the adjacent hidden directory when moving data. Verification requires the
filename, size and digest to match the receipt. For older files without a receipt,
compare against a known digest or retrieve a fresh copy into a new location.

## Choose an import profile

`cpc-3010` reads a five-field condensation particle counter log. It returns
a `ParticleCountRate` with detector counts/s and temperature in kelvin.
`smps-aim` reads an AIM number-weighted export. It returns a
`MobilityNumberSpectrum` with an electrical-mobility diameter axis in metres
and number per log₁₀ diameter decade in m⁻³. The profile supplies the clock
zone for the AIM export. Set it for the deployment before interpreting times.

For a counter with a different export layout, call `describe_profile("cpc-3010")`
to get an editable copy of the built-in profile. This example keeps the
counter’s Unix clock and measurement units and maps them to three named
columns. Save these sample readings as `bench.csv` in your working directory.

```csv
seconds,pulses_per_second,temp_C
1700000000,100,20
1700000001,120,21
```

Run the following block in that directory to save the edited profile as JSON,
check it against the CSV header, and import the readings.

```python
import json
from pathlib import Path

from particula.data import describe_profile, inspect_source, validate_profile
from particula.instruments import Instrument

profile = describe_profile("cpc-3010")
profile.update(profile_id="bench_counter", on_bad_record="report")
profile["input"].update(header_record=0, record_width=3)
profile["time"]["column"] = "seconds"
profile["fields"][0]["column"] = "pulses_per_second"
profile["fields"][1]["column"] = "temp_C"

path = Path("bench-counter.json")
path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
validate_profile(path, source="bench.csv").raise_for_errors()
layout = inspect_source("bench.csv", path)
product = Instrument(path).read("bench.csv")
print(product.frame.select("time_utc", "count_rate", "temperature"))
```

### Check the first reading against the logger

Match the first source row to the three imported fields before applying
this profile to a longer file. Unix time 1700000000 becomes
2023-11-14 22:13:20 UTC, 100 pulses per second stays 100 counts/s, and
20 °C becomes 293.15 K. The second row is one second later at 294.15 K.
A temperature near 20 in the imported table would suggest that Celsius
was declared as kelvin. A shifted timestamp with the correct count rate
calls for checking the clock encoding and units separately from the field
mapping.

To inspect the rules for writing profiles, call `describe_profile()` with no
argument. Its JSON Schema lists the available top-level keys under
`schema["properties"]` and the mandatory ones under `schema["required"]`,
where `schema = describe_profile()`. To inspect the saved column mappings,
use `describe_profile(path)["fields"]`.

Validation errors expose a `code`,
`path` (JSON Pointer), and `message`. A source inspection also returns the
bound header, a sample clock token and the preamble. A calendar clock needs an
explicit timezone. An ambiguous daylight-saving transition produces a
diagnostic. Field-level missing tokens become nulls and retain their original
spelling in the report.

For a beta settings dictionary, call
`migrate_settings(settings, on_bad_record="report")`. Inspect `.errors` and
supply any unknown quantity definitions by legacy output label through
`fields=`. Call `.resolved_profile()` to obtain a validated configuration.
Select the 3010 fragment-repair policy only for its documented logger layout.
The profile retains the legacy file-selection rules and filters for audit.
Supply the source path explicitly.

## Work with a dataset larger than memory

Use the `bench.csv` and profile path from the preceding example to check
the reduction on a small file first. Count the imported rows, the rates
contributing to the mean and the repairs separately. Only the summaries
need to fit in memory.

```python
import polars as pl

from particula.data import import_to_parquet, open_measurement

import_to_parquet("bench.csv", "bench-dataset", profile=path)
dataset = open_measurement("bench-dataset")
summary = dataset.lazy_frame.select(
    pl.len().alias("rows"),
    pl.col("count_rate").count().alias("valid_rates"),
    pl.col("count_rate").mean().alias("mean_rate"),
).collect()
repairs = dataset.lazy_issues.filter(pl.col("code") == "split_record_repaired")
print(summary, repairs.select(pl.len()).collect())
```

The two bench rows contribute two valid rates, a mean of 110 counts/s
and zero repairs. On a longer run, a valid-rate count below the row count
means some imported scans lack a rate. A repaired record can still supply
a valid rate. Inspect the corresponding issue and its source lines before
deciding whether to exclude it. To detect records omitted entirely, also
compare the imported timestamps with the expected acquisition schedule.

`.frame` and `.issues` collect all rows in memory. Use `.lazy_frame` and
`.lazy_issues` to project or filter on disk. The reader stages parts in the
destination's parent and publishes a versioned manifest after the last part.
A matching retry reopens the completed product. A different source digest or
profile requires a separate destination. Move the whole directory to relocate
a dataset.

`input_chunk_bytes` controls raw reads. `batch_scans` limits the number of
scans buffered for a part and `batch_bytes` provides a second budget for wide
or irregular input. A single logical record may occupy a batch by itself.
`max_record_bytes` caps the size of an individual CSV record. Physical line
spans are one-based and inclusive. `(source_sha256, scan_id)` identifies a
reading across source files, filters and batch sizes.

## Weight an ambient spectrum by a sampling target

How much of an inert aerosol meets a nominal respirable sampling target?
Use **aerodynamic diameter in metres**. The functions in
`particula.instruments.sampling_targets` accept a positive finite scalar or
array through 100 µm and assume wind speeds below 4 m/s. A mobility sizer's
reported diameter generally needs conversion first.

`get_inhalable_fraction`, `get_thoracic_fraction` and `get_respirable_fraction`
each return a dimensionless fraction of the ambient supply at each size.
The last two already include inhalability. Multiplying either by the first
would count entry twice.

For compact spheres of density 1000 kg/m³, physical and aerodynamic
diameters coincide. Use the number concentration in each point class for
the count average and multiply by diameter cubed for the mass average.
The common density and geometry factors cancel. These are class totals,
so no bin widths enter the calculation.

```python
import numpy as np
from particula.instruments.sampling_targets import get_respirable_fraction

diameter_um = np.array([0.1, 0.3, 1.0, 10.0])
count_cm3 = np.array([900, 90, 9, 1])
fraction = get_respirable_fraction(diameter_um * 1e-6)
for n in (4, 3):
    count = count_cm3[:n]
    mass = count * diameter_um[:n] ** 3
    by_count = np.average(fraction[:n], weights=count)
    by_mass = np.average(fraction[:n], weights=mass)
    print(by_count, by_mass)
```

The target selects **99.53% by count and 2.52% by mass**. The 10 µm class
contributes just one particle per cm³ but most of the mass. Removing that
class and recomputing both totals gives **99.62% and 97.66%**, respectively.

These historical targets use the printed coefficients in
[Hinds, *Aerosol Technology*, 2nd ed. (1999), pp. 246, 250–251 and 254](https://ftp.cdc.gov/pub/Documents/OEL/02.%20Kuempel/References/Hinds_1999-Aerosol%20technology.pdf#page=15),
Eqs. 11.7, 11.10–11 and 11.15–16. They do not predict individual deposition,
inlet losses or actual instrument response, or provide regulatory guidance.
See how the [respirable convention compares with cyclone measurements](../../theory/properties/equivalent-diameters.md#theory-3.4.3-eq2).

## Predict what reaches the counter

How much coarse dust reaches a counter through a horizontal sampling line?
Consider three point classes of dry spheres at 298.15 K and 101325 Pa.
A thin-walled inlet faces the wind directly. Its outer diameter is less
than 1.1 times its inner diameter. The straight round tube has absorbing
walls. Assume a fully developed laminar profile and no change in size.

Check the Reynolds number yourself before using the tube functions.
Use actual flow at tube conditions to calculate the mean tube speed.
For the inlet Stokes number, use **wind speed** and the slip-corrected
relaxation time (particle mass times mobility). Multiply the ratios at
each size before summing the concentrations.

```python
import numpy as np
from particula import gas, particles
from particula.instruments import sampling_line

diameter = np.array([7, 8, 10]) * 1e-6  # m
ambient = np.array([100, 50, 10])  # particles per litre in each class
temperature, air_density, density = 298.15, 1.184, 1000.0  # K, kg/m³, kg/m³
tube, length, wind = 0.010, 5.0, 4.0  # m, m, m/s
flow = 8 / 60000  # actual 8 L/min in m³/s
speed = flow / (np.pi * tube**2 / 4)
viscosity = gas.get_dynamic_viscosity(temperature)
if air_density * speed * tube / viscosity >= 2000:
    raise ValueError("The tube models require laminar flow.")

radius = diameter / 2
path = gas.get_molecule_mean_free_path(temperature=temperature)
slip = particles.get_cunningham_slip_correction(
    particles.get_knudsen_number(path, radius)
)
mobility = particles.get_aerodynamic_mobility(radius, slip, viscosity)
stokes = density * np.pi * diameter**3 / 6 * mobility * wind / tube
settling = particles.get_particle_settling_velocity(
    radius, density, slip, viscosity, fluid_density=air_density
)
diffusivity = particles.get_diffusion_coefficient(temperature, mobility)
aspiration = sampling_line.get_inlet_aspiration_ratio(stokes, wind, speed)
entry = sampling_line.get_inlet_entry_ratio(stokes, wind, speed)
gravity = sampling_line.get_tube_settling_ratio(settling, length, tube, speed)
diffusion = sampling_line.get_tube_diffusion_ratio(diffusivity, length, flow)
delivered = ambient * aspiration * entry * gravity * diffusion
print(delivered.round(2), delivered.sum().round(2))
```

About **81 of 160 particles per litre** reach the counter (56.61, 22.35
and 2.01 per litre). At 10 µm aspiration raises the concentration by 30%,
but settling alone removes 82%. An enriched concentration ratio can exceed
one. Apply it to the spectrum before modelling detection, since
`get_counter_response` accepts probabilities only.

Both inlet functions raise `ValueError` if any input falls outside the
ranges in [von der Weiden et al. (2009), Eqs. 5 and 12](https://doi.org/10.5194/amt-2-479-2009).
Aspiration requires Stokes numbers 0.05–2.03 and wind/tube speed ratios
0.17–5.6. Entry requires 0.01–100 and 1–10, respectively.
For an isokinetic calculation, set `wind = speed` before computing the
Stokes number. Converting the same speed twice through different units
can put the ratio just below 1, which the entry function rejects.
The [handbook](../../theory/measurements/inlet-sampling.md#theory-10.1.1-p9)
uses a narrower aspiration speed range of 0.2–5 and allows for unit
conversion roundoff at equal speeds.

Use the full length of an undisturbed tube in one diffusion calculation.
Splitting it would assume fresh mixing at each cut. The product assumes
weak interaction between settling and diffusion. Here diffusion is small
at every size. These calculations exclude bends, charge losses and
detector response.

## Work with spectra and matrices

Within one grid, `number_spectrum` is a fixed-shape Polars Array column.
Retrieve the coordinates from `product.grids[grid_id]["coordinates"]["diameter"]`.
A repeated AIM header or preamble starts a new segment. Match a scan's
source line to the inclusive `source_line_start` and `source_line_end` in
`product.manifest["segments"]` to recover the corrections active for that
scan, including when consecutive segments share a grid. When widths differ,
the combined frame exposes a List column and the stored segments retain
their native widths. `MobilityNumberSpectrum.integrated_number()` returns
lazy totals using the reported channels per decade. A missing channel yields
a null total. Vendor warnings remain available for a separate quality decision.

Use `product.flag_summary().collect()` to count each vendor condition and
inspect its first and last occurrence. For a stated analyst exclusion,
`product.quality_summary("total_number", exclude_flags=["Incomplete Scan"])`
returns a lazy sample mean with its denominator, the excluded time range and
the applied flags. Empty selections yield zero contributors and a null mean.

A custom `arrays` field declares an ordered list of named axes with numeric
`values` and `unit`, and one input column per element in row-major order.
For example, two axes of lengths 2 and 3 with six selectors produce a 2 × 3
array per timestamp. Missing readings remain null at their channel positions.
Access units and the full shape definition through `product.manifest["profile"]`.

The worked example includes both source excerpts, the recovered observations
and the plotted spectrum. [Worked imports](../../studies/examples/measurement_import.py)
and [streaming qualification](../../studies/validation/workflows-and-releases/measurement-import.md).

To compare observations from several instruments, preserve their separate sampling
rates and align window summaries. [Compare instruments on a common time grid](measurement-collections.md).
To combine a detector rate with calibrated sample flow, see
[Calibrate instrument signals and prescribe a measurement product](measurement-processing.md).

## Interpret frozen wells at one temperature

By −20 °C, 8 of 32 sample wells and 1 of 32 matched blank wells froze in
this synthetic example. A frozen well can contain several active units.
Under independent Poisson allocation, the negative log of the unfrozen
fraction estimates the mean number per well. Subtract the blank **after**
this transformation. This assumes additive background, equal well volumes
and matching dilution and temperature histories.

Use the base package to compare the cumulative counts. Enter the original
suspension volume and the final-to-original dilution factor. Convert air
volume to standard liters at 0 °C and 101.32 kPa first.

```python
from particula.instruments import infer_immersion_activity

result = infer_immersion_activity(
    sample_frozen=8, sample_wells=32, blank_frozen=1, blank_wells=32,
    well_volume_ul=50, suspension_volume_ml=8,
    dilution_factor=1, air_volume_standard_l=27_000,
)
print(result.standard_l_per_well, result.compatible_with_zero)
```

The signed interval includes zero. Each well represents 168.75 standard
liters, so the difference between 0.288 gross and 0.032 blank equivalents
per well gives 1.517 equivalents per 1,000 standard liters. Multiply
`equivalents_per_standard_l`, `lower_per_standard_l` and
`upper_per_standard_l` by 1,000 to get this estimate and its limits of
−0.569 to 3.641. Keep negative estimates as diagnostics. If the upper
limit is negative, check the blank and model assumptions. Otherwise, for
a physical concentration, you can restrict the reported range to nonnegative
values as in [ice-nucleating particle measurements](../../theory/measurements/ice-nucleating-particles.md).

If no sample wells freeze, inspect the upper limit. If all freeze, report
only the lower limit. A saturated blank leaves the comparison unresolved.
Pass `0` for a measured zero, `None` for a missing count and `"censored"`
for a censored report without an exact count. The last two retain distinct
statuses and give no net result.

The limits combine opposite endpoints of two 97.5% exact binomial
intervals. Across repeated experiments at this temperature, the chance of
reporting an interval that misses the true difference is at most 5% for
counting alone. This guarantee does not extend to a subset selected by
dropping saturated blanks or to a whole temperature spectrum. Recovery,
volume errors and differences between blank filters remain unaccounted for.
