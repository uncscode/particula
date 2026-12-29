# Process ARM aerosol instrument data

Select an ARM datastream by instrument and processing level, download an
original file, and process it with `particula.instruments`. A mobility sizer,
an aerodynamic sizer and an optical instrument each retain their own diameter
basis. Number concentration, cloud activation, composition and optical
coefficients are scalar measurement fields with explicit quantities and units.

The catalog covers 26 datastreams from ARM's surface and
airborne programs. It includes standard Aerosol Observing System equipment
and instruments used at selected sites or during campaigns. Each linked ARM
Data Object Design (DOD) specifies the variables for that stream.
[ARM aerosol operations plan, section 2](https://www.arm.gov/publications/programdocs/DOE-SC-ARM-TR-311.pdf)

## Read a size distribution

Install the `data` extra with `python -m pip install "particula[data]>=0.5.0"`.
SciPy reads classic NetCDF files.
For NetCDF-4 or CDF-5, also install `netCDF4`. The instrument reader works
on a local file and reads one file into memory. To obtain the APS example
through Particula, follow the ARM login guide and run the download command.
[ARM account setup](arm.md)

```text
particula-data arm-download sgpaosapsE13.b1.20240701.000000.nc data/aps.nc
```

The reader identifies the instrument from the datastream. This example
shows the aerodynamic size bins and compares the first scan's integral with
the archive's total number concentration. Both quantities are in m⁻³.

```python
from particula.instruments import read_arm_aerosol

aps = read_arm_aerosol("data/aps.nc")
grid = next(iter(aps.grids.values()))
print(grid["axes"][0]["basis"], grid["bounds_m"][:2])
print(aps.bin_number_concentration().head(1).collect())
print(aps.integrated_number().head(1).collect())
print(aps.lazy_frame.select("time_utc", "total_N_conc").head(1).collect())
```

In the verified July 1, 2024 Southern Great Plains file, the first scan
integrates to **4.3453 × 10⁶ m⁻³** across the supplied bins. ARM's
`total_N_conc` is **8.2041 × 10⁶ m⁻³** for that scan. The cause of the
difference has not been established. Keep both values and check the size
range and processing notes before using either as a comparison target.

To compare this scan with a counter reporting cm⁻³, divide both concentrations
by one million. The bin integral becomes 4.3453 cm⁻³ and the archived total
becomes 8.2041 cm⁻³. Converting units preserves their discrepancy. If the
counter reports counts per second, first establish its sample flow before
comparing the two instruments. The [counter log example](../../studies/examples/measurement_import.py)
shows where that distinction enters an import.

For a number-per-decade spectrum, bin concentration equals
`dN_dlogDp × log10(upper / lower)` after unit conversion. PCASP supplies
number per bin. Its reader divides by the measured log width to expose the
same spectrum interface. A complete-grid integral is null when any bin is
missing or flagged. Per-bin results retain each usable channel.
Converting a diameter to a different physical basis requires additional
particle properties and assumptions. [ARM size-distribution processing report](https://www.arm.gov/publications/tech_reports/doe-sc-arm-tr-294.pdf)

### Choose a POPS size calibration

In the [ARM stream definition, version 1.0](https://pcm.arm.gov/pcm/api/dods/microaospops1m.b1),
both spectra use the same count rate per detector channel. Each calibration
assigns its own optical diameter limits. For bin 8, the
[ARM POPS handbook, §§1.0 and 1.1.6](https://www.osti.gov/servlets/purl/3012391)
gives **250–350 nm** for polystyrene latex spheres (PSL) and **469–540 nm**
for ammonium sulfate.

Read a local `microaospops1m.b1` file twice to compare the two assignments.
The default is `pops_calibration="psl"`, including for PSL-only files.

```python
from particula.instruments import read_arm_aerosol

psl = read_arm_aerosol("data/pops.nc")
sulfate = read_arm_aerosol("data/pops.nc", pops_calibration="ammonium_sulfate")
for product in (psl, sulfate):
    print(product.manifest["profile"]["pops_calibration"])
    print(product.bin_number_concentration().head(1).collect())
```

Each import uses one spectrum. The sulfate option requires
`dN_dlogDp_AS`, `diameter_optical_AS` and `diameter_optical_bounds_AS`.
If any is missing, the reader raises `ValueError`. Compare number per bin
using each spectrum’s own log width. In a synthetic file with 20 cm⁻³
in bin 8, both imports recover 2 × 10⁷ m⁻³ despite different densities
per decade. This check used synthetic NetCDF data. An original site file
has yet to be verified.

`save_measurement` retains the selected `material` and the `source` mapping
of variable names to supplied calibration text, including any refractive
index. Missing attributes leave no entry. Reimport older POPS snapshots
from the original file to recover this information. The added profile
metadata changes product IDs even for the default PSL import.

## Choose an instrument

The file column gives a verified original when available. Use its filename
with `particula-data arm-download FILENAME TARGET` to repeat the import.
“Schema fixture” means the reader passed an offline NetCDF test based on
ARM's published fields, dimensions and units. These profiles
still need a check against an original file.

| Instrument | ARM datastream and reference DOD revision | Measurement output | Verification file |
| --- | --- | --- | --- |
| Scanning mobility particle sizer | [`aossmps.b1`](https://pcm.arm.gov/pcm/api/dods/aossmps.b1) · 3.0 | Mobility number spectrum and reported total | `crgaossmpsS2.b1.20241215.000000.nc` |
| Nano scanning mobility particle sizer | [`aosnanosmps.b1`](https://pcm.arm.gov/pcm/api/dods/aosnanosmps.b1) · 1.0 | Mobility number spectrum and reported total | `sgpaosnanosmpsE13.b1.20240701.000000.nc` |
| Aerodynamic particle sizer | [`aosaps.b1`](https://pcm.arm.gov/pcm/api/dods/aosaps.b1) · 1.3 | Aerodynamic number spectrum and reported total | `sgpaosapsE13.b1.20240701.000000.nc` |
| Ultra-high sensitivity aerosol spectrometer | [`aosuhsas.b1`](https://pcm.arm.gov/pcm/api/dods/aosuhsas.b1) · 1.3 | Optical number spectrum and reported total | `sgpaosuhsasE13.b1.20230420.000003.nc` |
| Portable optical particle spectrometer (micro-AOS) | [`microaospops1m.b1`](https://pcm.arm.gov/pcm/api/dods/microaospops1m.b1) · 1.0 | Optical number spectrum (PSL or ammonium sulfate) and reported total | Schema fixture |
| Passive cavity aerosol spectrometer probe | [`aafpcasp.b1`](https://pcm.arm.gov/pcm/api/dods/aafpcasp.b1) · 1.0 | Optical number spectrum from per-bin concentration, plus reported total | `enaaafpcaspF1.b1.20170706.082313.nc` |
| Optical particle counter | [`aosopc.b1`](https://pcm.arm.gov/pcm/api/dods/aosopc.b1) · 1.1 | Reported total number concentration only | Schema fixture |
| Fine condensation particle counter | [`aoscpcf.b1`](https://pcm.arm.gov/pcm/api/dods/aoscpcf.b1) · 4.0 | Number concentration | `sgpaoscpcfE13.b1.20240701.000000.nc` |
| Ultrafine condensation particle counter | [`aoscpcuf.b1`](https://pcm.arm.gov/pcm/api/dods/aoscpcuf.b1) · 5.2 | Number concentration | `sgpaoscpcufE13.b1.20230420.000000.nc` |
| Single-column cloud condensation nuclei counter | [`aosccn1col.b1`](https://pcm.arm.gov/pcm/api/dods/aosccn1col.b1) · 3.9 | CCN number concentration and calculated supersaturation (fraction) | `enaaosccn1colC1.b1.20190615.000000.nc` |
| Quadrupole aerosol chemical speciation monitor | [`aosacsm.b1`](https://pcm.arm.gov/pcm/api/dods/aosacsm.b1) · 3.5 | Organics, sulfate, nitrate, ammonium and chloride mass concentrations | `sgpaosacsmE13.b1.20230420.000109.nc` |
| Time-of-flight aerosol chemical speciation monitor | [`aosacsmtofspec.b1`](https://pcm.arm.gov/pcm/api/dods/aosacsmtofspec.b1) · 1.1 | Organics, sulfate, nitrate, ammonium and chloride mass concentrations | Schema fixture |
| Single-particle soot photometer | [`aossp2bc60s.b1`](https://pcm.arm.gov/pcm/api/dods/aossp2bc60s.b1) · 1.2 | Refractory black carbon mass concentration, number per size bin, calibration and averaging interval | `mosaossp2bc60sM1.b1.20200411.000000.nc` (mass only). Synthetic files verify bins, calibration and intervals. |
| Dual-spot aethalometer | [`aosaeth2spot.b1`](https://pcm.arm.gov/pcm/api/dods/aosaeth2spot.b1) · 4.1 | Equivalent black carbon mass concentration at 880 nm | Schema fixture |
| Dry nephelometer | [`aosnephdry.b1`](https://pcm.arm.gov/pcm/api/dods/aosnephdry.b1) · 3.5 | Blue, green and red total scattering and optional [hemispheric backscattering](#calculate-the-reported-backscatter-fraction) coefficients, sample RH (fraction) and [optional density fields](#check-air-density-before-subtracting-scattering-from-extinction) | `sgpaosnephdryE13.b1.20240701.000001.nc`. Only synthetic files were used to check backscatter, reference conditions and optional density fields. |
| RH-scanning nephelometer | [`aosnephwet.b1`](https://pcm.arm.gov/pcm/api/dods/aosnephwet.b1) · 3.4 | Blue, green and red total scattering and optional [hemispheric backscattering](#calculate-the-reported-backscatter-fraction) coefficients, sample RH (fraction) and [optional density fields](#check-air-density-before-subtracting-scattering-from-extinction) | `sgpaosnephwetE13.b1.20230420.000004.nc`. Only synthetic files were used to check backscatter, reference conditions and optional density fields. |
| Three-wavelength cavity attenuated phase shift monitor | [`aoscaps3w.b1`](https://pcm.arm.gov/pcm/api/dods/aoscaps3w.b1) · 1.2 | Blue, green and red extinction coefficients and optional pressure and temperature | `sgpaoscaps3wE13.b1.20230420.000000.nc`. Synthetic files verify the reference conditions and optional fields. |
| Continuous light absorption photometer | [`aosclap3w.c1`](https://pcm.arm.gov/pcm/api/dods/aosclap3w.c1) · 1.3 | Blue, green and red absorption coefficients | Schema fixture |
| Particle soot absorption photometer | [`aospsap3w.b1`](https://pcm.arm.gov/pcm/api/dods/aospsap3w.b1) · 3.6 | Blue, green and red filter transmittance and optional [sample flow, spot area, filter ID and dilution factor](#check-the-air-volume-and-filter-spot) | `sgpaospsap3wE13.b1.20230420.000000.nc` (transmittance). Local PSAP 2.5 files verify flow, area and dilution. Synthetic files verify filter IDs. |
| Tricolor absorption photometer | [`aostaprgb.b1`](https://pcm.arm.gov/pcm/api/dods/aostaprgb.b1) · 1.1 | Blue, green and red active-spot transmittance and optional [sample flow, filter ID, active spot number and area](#check-the-air-volume-and-filter-spot) | Schema fixture. Revision 1.1 labels area in metres, so its value is unavailable. |
| Dual-column CCN counter, column A | [`aosccn2cola.b1`](https://pcm.arm.gov/pcm/api/dods/aosccn2cola.b1) · 2.13 | CCN concentration, calculated supersaturation, stability flag and time since transition | `sgpaosccn2colaE13.b1.20241030.000000.nc` |
| Dual-column CCN counter, column B | [`aosccn2colb.b1`](https://pcm.arm.gov/pcm/api/dods/aosccn2colb.b1) · 2.13 | Same measurements for the independent second column | `sgpaosccn2colbE13.b1.20241030.000000.nc` |
| Humidified tandem differential mobility analyzer | [`aoshtdmakappa.c1`](https://pcm.arm.gov/pcm/api/dods/aoshtdmakappa.c1) · 1.0 | Dry diameter, sample RH, peak growth factor and retrieved κ | Schema fixture |
| Cimel sun photometer | [`csphotaodfiltqav3.a1`](https://pcm.arm.gov/pcm/api/dods/csphotaodfiltqav3.a1) · 1.1 | AERONET V3 Level 2.0 column aerosol optical depth and exact wavelength at eight nominal bands | `sgpcsphotaodfiltqav3C1.a1.20230708.160016.nc` |
| Single-wavelength CAPS extinction monitor | [`aoscaps.b1`](https://pcm.arm.gov/pcm/api/dods/aoscaps.b1) · 1.1 | Red extinction coefficient, impactor state and optional pressure and temperature | `enaaoscapsC1.b1.20180702.000000.nc`. Synthetic files verify the reference conditions and optional fields. |
| Airborne fast integrated mobility spectrometer | [`aaffims.b1`](https://pcm.arm.gov/pcm/api/dods/aaffims.b1) · 1.0 | Reported size-resolved number concentration, geometric-diameter bounds and heater flag | `enaaaffimsF1.b1.20170707.103233.nc` |

<details>
<summary>SHA-256 checksums for the verified archive files</summary>

Compare the checksum in the download receipt or in
`measurement.manifest["source_sha256"]` with the entry for the original
filename. A different checksum identifies a different copy or revision.

```text
f2a6ef602d87e3060445056b9c557cb0e16a0d1523745ed1e24f388aa23dc954  crgaossmpsS2.b1.20241215.000000.nc
10a40a602f7c6ee52db004e74620bd7b8eba00eeb65bd6496163f6ffcc8a741e  enaaafpcaspF1.b1.20170706.082313.nc
820a859930723c6b9c2855ac96639a5561b65d9c257b94b2096d8aa4adce3267  enaaosccn1colC1.b1.20190615.000000.nc
4de80cb0e4304f8db2da8d83d184ca908ae50f6bd8d0e3f247e48826deb748d3  mosaossp2bc60sM1.b1.20200411.000000.nc
041c0cde508c51c43fba8e358ee8070f7573d71a3dd22c427b57b79d57dd1940  sgpaosacsmE13.b1.20230420.000109.nc
d03cc630da5e55ae771c31ea04a2d03eaca6ceeb7da51416ef18034812f511c5  sgpaosapsE13.b1.20240701.000000.nc
1d82aafba338759c1555b306731e5a66189138143369ecefd28a816fa041a59f  sgpaoscaps3wE13.b1.20230420.000000.nc
5c96b3e25c160f33c7c52406178c5622e04622667203783eb1dd76c66888dc2f  sgpaoscpcfE13.b1.20240701.000000.nc
64bedfda4d6145390f61e4d0d736046d05836a8f627f40e89f778fdebc0dd8ba  sgpaoscpcufE13.b1.20230420.000000.nc
879bd6f0b4fcdb2d686ccc1b362c33e0fdb257c099fa6a4efd84c2588111e3cf  sgpaosnanosmpsE13.b1.20240701.000000.nc
61d6e7a6c9a673e8137740812d33839bd468ae38f5a7a48472a3d96c76ef28b0  sgpaosnephdryE13.b1.20240701.000001.nc
4eb25947ca667f3d2dfc79677bb2d65943ebe95c16ef13ad9a717168acbe5018  sgpaosnephwetE13.b1.20230420.000004.nc
587082b1558192d9926c35a9576237171ac36032f453e11db99401ce4f99fbe8  sgpaospsap3wE13.b1.20230420.000000.nc
cd0f54dc97945134f7ef4317d40cf3ae6d7bee00da0dbb788835992215312da8  sgpaosuhsasE13.b1.20230420.000003.nc
42c816b9b97992b7bd9256fd8daaf1d618d8125e979f44b524273791bfc3f0d2  sgpaosccn2colaE13.b1.20241030.000000.nc
bf64a7bfd18b9f78950be7d99d318ba6fd91e7d222113524b1f9eb7cef6f1425  sgpaosccn2colbE13.b1.20241030.000000.nc
1f2e0e3ce9d268ff4cccdb4a0d62be66641d447974b24a39f6da172aa39dd50e  sgpcsphotaodfiltqav3C1.a1.20230708.160016.nc
c795ddf625ca8bf7bbfb4327e183919a74ff75639fd91b2ca20d3d246d2033d5  enaaoscapsC1.b1.20180702.000000.nc
be7d0f07a785c599a4f51825f9216f8e49e13e8d66acb318f5b134923fc82147  enaaaffimsF1.b1.20170707.103233.nc
```

</details>

## Interpret the additional instruments

- **Dual-column CCN.** Select column A or B by its datastream ID. Keep its
  `N_CCN`, `supersaturation_calculated`, `temp_unstable` and
  `seconds_after_transition` together. Supersaturation is a fraction.
  For stabilized scans, filter for `temp_unstable == 0`. Choose the time
  to discard after a transition according to the study protocol.
  See [how salt calibration sets the supersaturation](../../theory/measurements/ccn-counters.md#theory-10.20.1-p9).
- **HTDMA.** Select `aoshtdmakappa.c1` for the processed retrieval. Pair
  `kappa_calculated` and `growth_factor_calculated` with the same scan's
  `dry_diameter_setting` (m) and `dma_rh_avg` (fraction). ARM reports growth
  factor at the peak of the number distribution. See how [RH error and
  curvature change the retrieved κ](../../theory/measurements/hygroscopic-growth.md#theory-10.19.1-eq5).
  [ARM HTDMA handbook](https://www.arm.gov/publications/tech_reports/handbooks/htdma_handbook.pdf)
- **Cimel.** Each column optical depth is dimensionless. For the nominal
  500 nm band, use `aod_500` with its exact per-scan `wavelength_500`
  in metres. The profile records the AERONET V3 Level 2.0 screening level
  and links each optical depth to its wavelength field.
- **Single-wavelength CAPS.** Use `Bext_R` (m⁻¹) with `impactor_state`.
  Its field metadata retains the measured wavelength when ARM supplies it.
  The verified Eastern North Atlantic file reports 630 nm.
- **CLAP.** When `impactor_setting` is present, group absorption by the
  1 µm and 10 µm aerodynamic size cuts before averaging. Exclude rows
  coded `0` from both groups because the inlet was switching cuts.
  The reader keeps the source codes beside each scan and saves the supplied
  unit, flag values and meanings in `manifest["context_variables"]`.
- **Airborne FIMS.** Read `number_concentration` as a fixed-width array
  of the archive's reported channels in m⁻³. Its grid contains
  `geometric_diameter` midpoints and bounds converted to metres.
  Use `heated_flag` to distinguish ambient and heated observations.
  The ACE-ENA processing code integrates the campaign's original ICARTT
  channels using natural-log bin widths. The archived NetCDF gives no
  normalization for its repackaged channels, so this profile exposes the
  measured values and leaves integration to a separately verified analysis.
  [ACE-ENA processing code](https://github.com/eagles-project/ESMAC_diags/blob/main/src/esmac_diags/preprocessing/prep_ACEENA_flight.py) · [ARM FIMS dataset](https://doi.org/10.5439/1908565)

## Work with a measurement

`read_arm_aerosol(path)` returns a `Measurement`, or a
`MobilityNumberSpectrum`, `AerodynamicNumberSpectrum` or
`OpticalNumberSpectrum` for a supported distribution. For a renamed file
without a datastream attribute, pass the catalog ID as
`stream="aosaps.b1"`. To enumerate or select profiles in Python, use
`ARM_AEROSOL_INSTRUMENTS` from `particula.instruments`. Each entry has a
`stream`, `name`, `revision`, `channels` and `read(path)` method.

Number concentrations are in m⁻³, mass concentrations in kg m⁻³, optical
coefficients in m⁻¹, diameters in metres, pressure in Pa, temperature in K,
and humidity and supersaturation in fractions. Column names follow
the source file. The manifest records
the source and output units, datastream, actual DOD version when supplied,
filename and SHA-256.

The reader masks fill values and values outside declared valid ranges before
applying scale and offset. By default, any nonzero or missing field-level
QC code masks that observation or bin. This also applies to conditions such as
`impactor_state`. A flagged inlet selection becomes null while a valid
transmittance from the same scan remains available. QC columns retain
the source codes for inspection. A missing time coordinate, including
an unwritten NetCDF timestamp, causes the import to fail before UTC conversion.
A field without source QC is identified by `qc_variable=None` in its
profile. Use sampling-context columns such as `impactor_state`,
`impactor_setting` or `cloud_flag` to select the conditions for your study.
Interpret the codes with the source metadata. Filter transmittance is
dimensionless. Estimating a light absorption coefficient from it requires
additional calibration and corrections.

### Check the air volume and filter spot

To estimate raw attenuation, use two positive transmittances at the same
wavelength on the same filter spot. Check `filter_id` and, for TAP,
`active_spot_number` before differencing. PSAP revisions 2.3–2.7 omit
`filter_id`, so establish filter continuity separately. PSAP can also supply
`dilution_correction_factor`. The reader leaves this factor unapplied.
ARM defines no QC fields for these three columns or for the spot area.

`sample_flow_rate` converts from L/min or liter/min to m³/s. Each supplied
flow series requires `qc_sample_flow_rate`. A missing or nonzero code masks
only that flow reading. Inspect the flow field in
`measurement.manifest["profile"]["fields"]` for the file's `flow_type`
and `reference_conditions` when supplied. The volume used for attenuation
has those same reference conditions. [PSAP 3.6](https://pcm.arm.gov/pcm/api/dods/aospsap3w.b1)
reports mass flow as a volume rate at 0 °C and 1013.25 hPa. PSAP 2.3,
3.5 and [TAP 1.1](https://pcm.arm.gov/pcm/api/dods/aostaprgb.b1) instead
say 1013.25 **Pa**. The reader preserves that text. Confirm disputed or
missing conditions before comparing coefficients.

Find the file-wide scalar in
`measurement.manifest["profile"]["spot_size_area"]["value"]` (m²).
The reader accepts `mm^2` and `m^2`. A fill value becomes null. The TAP
1.1 unit `m` triggers a warning and leaves the value null while retaining
the source unit and scans. Other unexpected units, non-scalar areas and
nonpositive unmasked areas stop the import. Absent fields remain absent.
Reimport the original file to add these fields to an older measurement.
The extra profile information changes the product ID.

For a **synthetic** PSAP example, 1 L/min (1.667 × 10⁻⁵ m³/s) for 60 s
draws 0.001 m³ through a 17.81 mm² spot (1.781 × 10⁻⁵ m²). If transmittance
falls from 0.900 to 0.899, the [raw attenuation](../../theory/measurements/filter-absorption.md#theory-10.24.1-eq1)
is `(1.781e-5 / 0.001) × ln(0.900 / 0.899)` m⁻¹, or **19.8 Mm⁻¹**.
Estimating absorption requires further corrections.

### Calculate the reported backscatter fraction

For a dry green scan, divide `Bbs_G_Dry_Neph3W` by `Bs_G_Dry_Neph3W`.
Use the same scan, wavelength and reference conditions, with both readings
valid and total scattering positive. For example, **synthetic** inputs of
6 and 50 Mm⁻¹ become 6 × 10⁻⁶ and 5 × 10⁻⁵ m⁻¹, giving a fraction of **0.12**.
Use `Wet` for the RH-scanning instrument and `B` or `R` for blue or red.

Each `Bbs_*` band is optional. A supplied band requires its own `qc_Bbs_*`
variable. A flag masks only that band and leaves the code available.
Check `measured_wavelength` and the density comment in each field's metadata
when supplied. Reimport the source file to add these bands to an older
measurement. The added fields change the product ID.

The quantity `hemispheric_backscattering_coefficient` describes light
scattered into the backward hemisphere. The radar convention for
`backscatter` in `particula.optics` uses the direction at 180° alone.
See how [the instrument's angular limits affect the reported fraction](../../theory/measurements/nephelometers.md#theory-10.23.1-p25).

### Check air density before subtracting scattering from extinction

Both coefficients are in m⁻¹, but the air volumes they describe can differ.
Inspect each coefficient by `name` in `measurement.manifest["profile"]["fields"]`.
The reader keeps the file's own comments and leaves the density correction
to you. A missing comment leaves the reference conditions unconfirmed.

| ARM definition | Reference conditions | Optional scan fields in the measurement |
| --- | --- | --- |
| [Three-wavelength CAPS 1.2](https://pcm.arm.gov/pcm/api/dods/aoscaps3w.b1) | `comment_conditions` describes internal temperature and pressure | `internal_pressure` (torr to Pa), `ambient_temperature` (K) |
| [Single-wavelength CAPS 1.1](https://pcm.arm.gov/pcm/api/dods/aoscaps.b1) | Same internal conditions convention | `caps_pressure` (Pa), `ambient_temperature` (K) |
| [Dry nephelometer 3.5](https://pcm.arm.gov/pcm/api/dods/aosnephdry.b1) | `density_correction_comment` reports scattering at 0 °C and 1013.25 hPa | `P_Neph_Dry` (hPa to Pa), `T_Neph_Dry` (°C to K), `density_correction_factor` (dimensionless) |
| [Wet nephelometer 3.4](https://pcm.arm.gov/pcm/api/dods/aosnephwet.b1) | Same density reference, at the sample's measured humidity | `P_Neph_Wet` (hPa to Pa), `T_Neph_Wet` (°C to K), `density_correction_factor` (dimensionless) |

Absent optional fields are skipped. An unexpected unit or dimension on a
supplied field stops the import. Each field uses its own QC when supplied.
A flagged pressure leaves valid scattering intact. CAPS measures
`ambient_temperature` near the instrument. Establish whether it represents
the cell temperature before using it.

The density factor's field metadata retains `correction_equation` when
supplied. ARM's equation uses the source pressure in hPa and temperature
in °C. With the reader's Pa and K columns, the equivalent factor is
`(101325 / pressure) × (temperature / 273.15)`. It converts sample scattering
to the reference density. Avoid applying it again to standardized values.

In a **synthetic** sample at 97500 Pa and 298.15 K, extinction is 30 Mm⁻¹
and scattering is 27 Mm⁻¹ at the same wavelength and humidity. Assume
only the number per unit air volume changes with ideal-gas density.
Reporting scattering at the reference density multiplies it by
`(101325 / 97500) × (298.15 / 273.15)`, giving about 30.6 Mm⁻¹. Direct
subtraction gives −0.6 Mm⁻¹. Divide the reported scattering by that factor
before subtracting to recover **3.0 Mm⁻¹**.

For real scans, also match time, inlet size cut, humidity and wavelength.
The green channels in these definitions are 532 nm for three-wavelength
CAPS and 550 nm for the nephelometers. Check `measured_wavelength` and
[the limits of extinction minus scattering](../../theory/measurements/cavity-extinction.md).
The reference fields were tested with synthetic NetCDF files. Reimport
original files to recover missing information. Even a newly retained
comment changes the product ID. Existing snapshots remain readable.

### Compare SP2 black carbon with a filter sample

Before comparing refractory black carbon mass with filter elemental carbon,
check the calibration material, size range and overlap with the filter hours.
The reader keeps the reported mass in `sp2_rbc_conc` (kg/m³). Look in
`sp2.manifest["profile"]["sp2_calibration"]` for the file's `Calibration`
text and `cal_values`. For example, the [ARM SP2 definition](https://pcm.arm.gov/pcm/api/dods/aossp2bc60s.b1)
lists “Fullerene equivalent AquaDag”. Missing attributes leave no entry.

When present, `sp2_cnts` gives number concentration **per bin** (m⁻³).
Read the limits in metres from `next(iter(sp2.grids.values()))["bounds_m"]`.
The same grid keeps the supplied `bin` medians in `coordinates["bin"]` and
their description in `axes[0]["long_name"]` when available. ARM calls this
coordinate “SP2 bin size median” and leaves the diameter type unspecified.
The reader leaves absent medians unknown. It applies no logarithmic width
correction and estimates no mass outside the reported limits.

For example, in a synthetic scan with 100 ng/m³ of refractory black carbon,
the 0.08–0.20 and 0.20–0.50 µm bins retain 5 × 10⁷ and 10⁶ m⁻³ respectively.
A nonzero or missing `qc_sp2_cnts` code masks only the affected bin.
Mass uses its own QC. Revisions 1.0 and 1.1 can omit QC. Revision 1.2
and unknown revisions require QC for each reported channel. The MOSAiC
1.0 file spells the mass field `SP2_rBC_conc`. Mass-only files remain
readable. If a file includes bin concentrations, missing or invalid limits,
inconsistent medians or absent required QC stop the entire import.

Use `time_bounds_start` and `time_bounds_end` for each scan when supplied.
Check their `source_unit` in `sp2.manifest["context_variables"]`. Bounds
without units inherit the time coordinate's units. The edges are numeric
source values. For a bare `s`, confirm the time origin before aligning
scans with a filter. The profile's `averaging`
entry keeps the original `time_unit` and any `bound_offsets`. The reader
leaves `time_utc` unchanged and infers no intervals from gaps between scans.
Reimport the original NetCDF to recover these details in older measurements.
The new SP2 profile changes product IDs.

### Match ACSM mass to filter hours

ARM has already divided the reported mass by the collection efficiency
(`CE`). Dividing again by 0.5 would double the reported concentration.
Inspect the dimensionless `CE` column alongside each scan. The quadrupole
stream can also supply relative ionization efficiencies (`RIE_ORG`,
`RIE_SO4`, `RIE_NH4`, `RIE_NO3` and `RIE_CL`). The reader keeps these
values as context and applies no further efficiency correction.
[ARM collection efficiency report, Table 1](https://www.osti.gov/servlets/purl/1813010)

Both [quadrupole](https://pcm.arm.gov/pcm/api/dods/aosacsm.b1) and
[time-of-flight](https://pcm.arm.gov/pcm/api/dods/aosacsmtofspec.b1)
timestamps mark the **end** of the average. Check
`acsm.manifest["profile"]["averaging"]` for the supplied interval, comments
and bound offsets. When the file supplies time bounds, the columns
`time_bounds_start` and `time_bounds_end` give the two edges of each scan.
Use each column's `source_unit` in `acsm.manifest["context_variables"]`
to identify the epoch. Bounds inherit the time coordinate's units when
they have none of their own. Missing optional variables produce no column.
If the duration is unknown, leave it unknown. A gap between timestamps
can include downtime.

For example, suppose a **synthetic** file contains four verified half-hour
averages ending at 00:30, 01:00, 01:30 and 02:00 UTC. Sulfate is 1, 1, 3
and 3 µg/m³. Shift the ends to starts **before** selecting the two hours.
Here `correct_clock` records the change of time convention on a copy and
keeps the original `reported_time_utc`. Its upper limit is exclusive, so
extend it past the last end time.

```python
from datetime import UTC, datetime, timedelta

from particula.data import MeasurementCollection, correct_clock
from particula.instruments import read_arm_aerosol

acsm = read_arm_aerosol("data/acsm.nc")
start = datetime(2024, 1, 1, tzinfo=UTC)
stop = start + timedelta(hours=2)
duration = timedelta(minutes=30)  # verified for all four scans
starts = correct_clock(
    acsm,
    offset_seconds=-duration.total_seconds(),
    start=start,
    stop=stop + duration,
    source="Synthetic ACSM interval ends to starts",
)
hourly = (
    MeasurementCollection({"acsm": starts})
    .select_time(start, stop)
    .average(
        every="1h", origin=start, weighting="sample", fields={"acsm": ["sulfate"]}
    )
    .align_windows(how="grid")
    .collect()
)
print(hourly["acsm.sulfate"] * 1e9)  # µg/m³
```

The hourly means are **1 and 3 µg/m³**. Using the ends directly puts the
01:00 scan in the second hour and drops the 02:00 scan, giving 1 and 2.
Equal weights work here because all scans have the same duration and fit
inside one hour. For unequal or straddling intervals, use the actual
overlap of each interval with the filter window to weight its contribution.
Reimport older snapshots from the source file to recover this context.
The averaging metadata changes ACSM product IDs.

### Check which ACSM readings enter a mean or sum

Consider four synthetic ammonium readings of 0.02, 0.05, 0.08 and
0.60 µg/m³. Suppose the first three carry code 8 (bit 4) and the last
has code 0. The default mean is 0.60 µg/m³ from one valid scan. If bit 4
is **Indeterminate**, keeping those readings gives 0.1875 µg/m³ from four
scans. Removing just the low readings raises the mean in this example.
The effect at a site depends on which readings were flagged.

Check each species in the file. For ammonium, the
[time-of-flight definition 1.1](https://pcm.arm.gov/pcm/api/dods/aosacsmtofspec.b1)
marks bit 4 below `warn_min` and bit 5 above `warn_max` as Indeterminate.
Keeping high readings can also change the mean. The
[quadrupole definition 3.5](https://pcm.arm.gov/pcm/api/dods/aosacsm.b1)
marks bit 4 below `fail_min` as **Bad**. To compare the two screening
choices, read the same local ACSM file twice. Masked values cannot be
recovered from a saved measurement alone.

```python
from particula.instruments import read_arm_aerosol

for keep in (False, True):
    acsm = read_arm_aerosol("data/acsm.nc", keep_indeterminate=keep)
    fields = {f["name"]: f for f in acsm.manifest["profile"]["fields"]}
    print(fields["ammonium"]["qc_attributes"])
    summary = acsm.quality_summary("ammonium").collect()
    print(keep, summary.select("retained", "valid_samples", "mean"))
```

For `aosacsm.b1` and `aosacsmtofspec.b1`, `keep_indeterminate=True`
retains a flagged species only when its own QC variable identifies
**every** set bit as `Indeterminate`. A Bad or unrecognized bit, a missing
assessment or code, a fill value or a failed range check still leaves a
gap. The reader uses ARM's one-based bit numbers when `flag_method` is
`bit` or absent. Other methods keep the default screening.
Sampling conditions retain their usual screening. The original
`qc_ammonium` codes remain available under either policy.

The mean is in kg/m³. Multiply by 10⁹ for µg/m³. The field's
`qc_attributes` preserve supplied bit descriptions, assessments and
limits such as `warn_min` in their original units. `source_limits` records
the mass variable's stored limits and packing. The profile records
`keep_indeterminate`, so the two imports have distinct product IDs.
Reimporting ACSM files with this additional metadata also changes the
product ID compared with older imports.

For a five-species sum, leave a gap on any scan missing even one species.
Average complete sums over the common scans and report their count.
Adding five separate means can combine different sets of scans.

### Count the observations behind a CPC mean

The fine CPC reports number concentration directly. Download its own file
after completing the [ARM account setup](arm.md), then summarize the
concentration field. The summary lets you report how much of the time
series contributed to the mean.

```bash
particula-data arm-download sgpaoscpcfE13.b1.20240701.000000.nc data/sgpaoscpcfE13.b1.20240701.000000.nc
```

```python
from particula.data import save_measurement
from particula.instruments import read_arm_aerosol

cpc = read_arm_aerosol("data/sgpaoscpcfE13.b1.20240701.000000.nc")
summary = cpc.quality_summary("concentration").collect()
print(summary.select("scans", "retained", "valid_samples", "mean"))
saved = save_measurement(cpc, "data/processed/cpc")
```

`scans` counts imported timestamps. With the default summary policy,
`retained` counts all of those rows, including ones whose concentration
the reader masked. `valid_samples` counts the non-null concentrations
that enter the mean in m⁻³. For example, if two scans each report
2 cm⁻³ and the second has a nonzero concentration QC flag, the summary
has two retained rows, one valid sample and a mean of 2 × 10⁶ m⁻³.
Each valid scan carries equal weight, even when the time between scans
varies.

### Weight a CPC mean by observed duration

For exposure over time, first check whether the instrument reports an
average for each known interval. Suppose three consecutive intervals span
a minute. The first 10 seconds average 2 cm⁻³, the next 30 seconds average
6 cm⁻³ and the final 20 seconds fail quality control. The higher reading
represents more time, so the duration-weighted mean exceeds the scan mean.

This independent example uses disjoint intervals clipped to the minute.
It retains the missing interval when calculating coverage.

```python
import numpy as np

seconds = np.array([10, 30, 20])
concentration = np.array([2.0, 6.0, np.nan]) * 1e6  # m⁻³
valid = np.isfinite(concentration)
covered = seconds[valid].sum()
if covered:
    mean = np.average(concentration[valid], weights=seconds[valid])
    print(mean, covered, covered / 60)
else:
    print("No valid interval in this minute")
```

The observed 40 seconds average 5 × 10⁶ m⁻³, compared with 4 × 10⁶ m⁻³
for the two equally weighted scans. Report 40 of 60 seconds covered and
leave exposure during the remaining 20 seconds unknown. If you have only
point timestamps, a long gap can reflect an instrument outage. Check the
integration periods before assigning the gap to the preceding reading.
