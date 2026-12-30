# Find and process NASA Earthdata aerosol products

Use the [aerosol catalog](#aerosol-research-catalog) to choose among 40
versioned NASA collections, from aircraft particle counts to gridded reanalysis.
A *collection* groups files for one data product and version. A *granule* is a
downloadable unit, such as one aircraft flight, satellite tile or model month.

For a first download, follow the steps below to retrieve MODIS Terra+Aqua
MAIAC aerosol optical depth over New Mexico for January 1, 2025. Searching
NASA’s Common Metadata Repository (CMR) is public. This download requires an
Earthdata Login token. If you already have a file, go directly to
[Choose a reader for a downloaded file](#choose-a-reader-for-a-downloaded-file).

## Set up Earthdata Login in your browser

1. Open Earthdata Login. New users can choose **Register**, complete the
   profile and activate it through the email link. Then sign in.
   [Earthdata Login](https://urs.earthdata.nasa.gov/) · [Registration guide](https://urs.earthdata.nasa.gov/documentation/for_users/how_to_register)
2. From your profile, select **Generate Token**, generate a user token, then
   select **Show Token** and copy it. NASA user tokens expire after 60 days.
   [NASA token instructions](https://urs.earthdata.nasa.gov/documentation/for_users/user_token)
3. Follow the [Particula installation steps](measurements.md#authenticate-once-and-download-archive-files).
   Install the `auth` extra for your operating system’s credential store. With
   that environment active, save the token and check which credential source
   Particula will use.

```bash
particula-data login earthdata
particula-data status earthdata
```

Use your terminal’s paste command at the access-token prompt, then press
**Enter**. The prompt stays blank even after a successful paste. If you see `Supply a nonempty provider access
token.`, copy just the token value again and rerun
`particula-data login earthdata`. Once you see
`Saved earthdata credential.`, you can close the window. The saved token
is available to later processes in the same desktop account. For a batch job,
set `PARTICULA_EARTHDATA_TOKEN` through the job’s secret store. An environment
token takes precedence over a saved desktop token. `status` identifies the
source; a successful protected download confirms that NASA accepts the token.

## Find the science file and verify the download

Search the public catalog from the terminal. Preserve the leading zero in
product version `061`. The bounding box is in west, south, east, north order.
The query returned two intersecting tiles for this day. Each output line
identifies one science file, including its granule ID and collection ID.
[MAIAC Collection 6.1](https://doi.org/10.5067/MODIS/MCD19A2.061)

```bash
particula-data earthdata-search --short-name MCD19A2 --version 061 --start 2025-01-01T00:00:00Z --end 2025-01-01T23:59:59Z --bbox -109.1 31.3 -103 37
```

For a single-file reader check, download the example granule below. For
coverage of the entire search region, retain the IDs of both intersecting
tiles from the listing and download each to a distinct local filename.
The search bounds select whole granules; apply the region and quality
filters to their pixels before computing a regional statistic.

```bash
particula-data earthdata-download G3357593965-LPCLOUD data/earthdata/maiac.hdf
particula-data verify data/earthdata/maiac.hdf
```

The download command takes a granule ID when it resolves to one science
file. You can also pass a NASA-hosted science-file URL. To preserve the
original search in the receipt, select the matching asset in Python. Use the
following as an alternative to the terminal download. The
iterator fetches additional pages as needed. For a different collection,
use its version-specific `collection_id` or a short name and version.

```python
from particula.data.sources import download_earthdata, search_earthdata

files = search_earthdata(
    short_name="MCD19A2", version="061",
    start="2025-01-01T00:00:00Z", end="2025-01-01T23:59:59Z",
    bounding_box=(-109.1, 31.3, -103, 37),
)
asset = next(f for f in files if f.granule_id == "G3357593965-LPCLOUD")
path = download_earthdata(asset, "data/earthdata/maiac.hdf")
```

Confirm that the returned path contains an HDF4 file. This identifies the
container format. Interpreting aerosol optical depth also requires the
product's fill, scale and QA metadata.

```python
with path.open("rb") as stream:
    assert stream.read(4) == bytes.fromhex("0e031301")
print(path, path.stat().st_size, "bytes")
```

## Cite the selected collection

To record the MAIAC dataset, wrap the Python download above in
`with citations.collect() as run:` after importing `citations` from
`particula`. Once the block closes, `run.cite().explain("NASA.MCD19A2.061")`
shows the dataset DOI and why it was selected. Keep the receipt for the
granule, retrieval time and file hash. The citation identifies the collection
edition and records acquisition. Choose the acquisitions that actually
contributed to your analysis.

A successful download by search asset or single-file granule ID can identify
a reviewed CMR collection. Listing, verifying a file, passing a plain URL or
using an unknown collection adds no citation. Particula checks the CMR
identifiers and skips conflicts in versioned directories, ORNL dataset
paths, LAADS product folders and MODIS-style filenames. ORNL companion
documents under `comp/` receive no dataset credit. Files ending in
`.sha256`, `.sha1` or `.md5` add no citation. Keep the original search result
because Particula cannot authenticate a manually edited asset. The Sentinel-5P
aerosol index remains outside the current citation coverage.

For the OMPS limb profile, include the access date from your receipt.
The [provider’s citation instructions](https://omps.gesdisc.eosdis.nasa.gov/data/SNPP_OMPS_Level2/OMPS_NPP_LP_L2_AER_DAILY.2.5/doc/README.OMPS_NPP_LP_L2_AER_DAILY_v2.5.pdf)
cover all three slits. For the ATom aerosol synthesis, the
[ORNL DAAC guide](https://data.ornldaac.earthdata.nasa.gov/public/atom/ATom_Aerosol_Properties_V2/comp/ATom_Aerosol_Properties_V2.pdf)
identifies revision 2.2 under the Version 2 DOI. Downloading that synthesis
credits the combined product only.

For a local MODIS surface, collecting a successful `read_mcd43_surface`
call records the MCD43A1 parameters and the matching MCD43A2 quality flags
separately. The returned surface retains its source filenames, pixel and
flags. Particula assigns no new dataset DOI to that local result.

## Check the downloaded granule

On November 28, 2026, a fresh Particula process used a saved desktop token to
download this granule. The HDF4 file was **9,621,859 bytes**, matching NASA's
reported granule size. Its locally computed SHA-256 was
`1cc64dcd5386ede1bf23289f5ee6aa18f98fe36c85160366b4eb918dd093489b`.
Use that digest to compare another copy of this specific file.
[NASA granule metadata](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3357593965-LPCLOUD)

The file contains four overpasses. Both `Optical_Depth_055` and `AOD_QA`
have shape `(4, 1200, 1200)`, with orbit first. The geographic search box
selected the intersecting tile. Apply a spatial mask if you need values
only within New Mexico. To inspect HDF4 in Python, install the optional
reader with `python -m pip install pyhdf`.

The following check uses the first overpass across the full tile. It selects
clear land pixels with best-quality aerosol retrievals and applies the
scale factor once. The QA flags are packed bits in an unsigned integer.
[NASA MAIAC user guide, section 4.4](https://www.earthdata.nasa.gov/s3fs-public/2025-04/MCD19_User_Guide_V6.pdf)

```python
import numpy as np
from pyhdf.SD import SD, SDC

dataset = SD("data/earthdata/maiac.hdf", SDC.READ)
aod = dataset.select("Optical_Depth_055")
quality = dataset.select("AOD_QA")
raw = aod[0]
qa = quality[0]
attrs = aod.attributes()
low, high = attrs["valid_range"]
keep = (
    (raw != attrs["_FillValue"]) & (raw >= low) & (raw <= high)
    & ((qa & 7) == 1)           # bits 0–2: clear sky
    & (((qa >> 3) & 3) == 0)    # bits 3–4: land
    & (((qa >> 8) & 15) == 0)   # bits 8–11: best AOD quality
)
values = (raw[keep].astype(float) - attrs["add_offset"]) * attrs["scale_factor"]
print(f"{values.size:,} / {raw.size:,} pixels retained ({values.size / raw.size:.1%})")
if values.size:
    print("Median 550 nm AOD:", np.median(values))
aod.endaccess()
quality.endaccess()
dataset.end()
```

For this file, **334,185 of 1,440,000 pixels (23.2%)** pass the screen on the
first overpass. Their median 550 nm column optical depth is **0.102**.
The denominator covers the entire tile, including pixels outside the search
region. For a regional estimate, intersect the region mask with
`keep` and use the number of pixels inside the region as the denominator.
Report the resulting coverage alongside the median. If the intersection
is empty, report zero coverage and leave the median undefined.

## If NASA asks for authorization

Open the science-file link in your browser while signed into Earthdata Login.
Review the archive application's authorization prompt if one appears, then
retry the Python request. If the token has expired, generate a replacement
and run `particula-data login earthdata` again. An HTTP 403 can also mean
that your account lacks access to the selected product.
[NASA application authorization](https://urs.earthdata.nasa.gov/documentation/for_users/what_is_app_auth)

## Aerosol research catalog

NASA CMR returned a collection and at least one granule with a NASA HTTPS data link for each of these 40 versioned products on November 29, 2026 (UTC). The catalog records a sample file per collection. Campaign archives may contain different instruments, and inventories may include both factor tables and spatial fields. Select the file for the quantity of interest.

The bundled catalog works offline. Filter by science target or geometry, then pass the version-specific collection ID to the existing Earthdata search. For example, find a real ATom AMP flight file in the first second of its recorded coverage.

```python
from particula.data.sources import search_earthdata
from particula.data.sources.earthdata_catalog import aerosol_products

amp = next(p for p in aerosol_products() if p.short_name == "ATom_AMP_Instrument_Data_1671")
assets = search_earthdata(
    collection_id=amp.collection_id, start=amp.sample_start, end=amp.sample_start
)
flight = next(a for a in assets if a.granule_id == amp.sample_granule
              and a.url.endswith("/" + amp.sample_asset))
print(flight.granule_id, flight.url)
```

To save the selected asset with its search receipt, pass it to `download_earthdata(flight, "data/earthdata/" + amp.sample_asset)`. For another collection, use its own coverage dates. The catalog records example granules for discovery. Product decoding depends on the file format, instrument and processing version. [NASA CMR search API](https://cmr.earthdata.nasa.gov/search/site/docs/search/api.html)

### Choose the ATom particle file by measurement

The July 29, 2016 DC-8 flight has two companion ICARTT files in the AMP collection. Both were retrieved with the saved Earthdata login. For a Particula size-distribution comparison, choose the second file.

| File | What the verified file contains |
| --- | --- |
| [NAerosol R3](https://cmr.earthdata.nasa.gov/search/concepts/G3013175007-ORNL_CLOUD.html) | 33,793 records with integrated dry particle number, surface area, volume and calculated optics. For 30,572 records with all four number fields nonnegative, the median absolute difference between reported fine number and nucleation + Aitken + accumulation number was 0.03 cm⁻³. |
| [SDAerosol R1](https://cmr.earthdata.nasa.gov/search/concepts/G3013175143-ORNL_CLOUD.html) | 66 channels of dry dN/dlog₁₀D at ammonium-sulfate-equivalent optical diameter centers from 2.7 to 4,755 nm. The file specifies 20 bins per decade, so multiply each valid channel by 0.05 and by 10⁶ for number per bin per m³ at 273.15 K and 1013 hPa. |

```bash
particula-data earthdata-download G3013175143-ORNL_CLOUD data/earthdata/atom-spectrum.ict
particula-data earthdata-download G3013175007-ORNL_CLOUD data/earthdata/atom-integrated.ict
```

The spectrum header identifies the missing value (−9999), upper and lower detection-limit flags (−7777 and −8888), and seconds since midnight UTC. Preserve these distinctions, the dry inlet condition and the reference volume when comparing against Particula. Aircraft positions come from the separate MMS-1HZ file. The file header asks researchers to contact the principal investigators before scientific use. [ATom AMP collection](https://cmr.earthdata.nasa.gov/search/concepts/C3012767955-ORNL_CLOUD.html)

With `particula[data]` installed, read either file locally with `read_atom_amp`. The spectrum is a Particula `OpticalNumberSpectrum`. Its values are already in m⁻³ per decade and its integration uses the reported width. A scan with any missing or detection-limited channel has a null integral. The integrated file exposes the archive's named fields in SI units. The file-level `DATA_INFO` specifies volume concentration units for V, including where individual descriptions contain a squared-unit typo. Calculated asymmetry is dimensionless. [AMP measurement methods](https://doi.org/10.5194/amt-12-3081-2019)

```python
import polars as pl
from particula.instruments import read_atom_amp

spectrum = read_atom_amp("data/earthdata/atom-spectrum.ict")
modes = read_atom_amp("data/earthdata/atom-integrated.ict")
reference = modes.lazy_frame.select(
    "time_utc", (pl.col("N_fine_AMP") + pl.col("N_coarse_AMP")).alias("mode_sum")
)
paired = spectrum.integrated_number().join(reference, on="time_utc", validate="1:1")
error_cm3 = (pl.col("integrated_number") - pl.col("mode_sum")).abs() / 1e6
print(paired.select(error_cm3.count().alias("valid_pairs"),
                    error_cm3.median().alias("median_error_cm3")).collect())
```

For this flight the check gives **30,572 valid pairs** and a **median absolute difference of 0.0025 cm⁻³**. Use `qc_spectrum` or the integrated field's `qc_` column to distinguish valid (0), missing (1), below detection (2) and above detection (3). The manifest records the source checksum, revision, reference conditions and raw sentinel values. Each call reads one flight file into memory. Use `particula.data.save_measurement` to store a selected product in Parquet for subsequent lazy analysis.

### Read a 550 nm optical-depth window

Two local readers return a `ColumnOpticalDepth` with a two-dimensional array, native coordinates, UTC timestamp, averaging period, source and product version. Install `pyhdf` for MAIAC or `netCDF4` for MERRA-2 using pip in the environment that will read the file. Catalog search and HTTPS downloads work independently of these readers.

```python
from particula.instruments.earthdata_optics import read_maiac_aod

tile = read_maiac_aod(
    "data/earthdata/maiac.hdf", orbit=0, rows=slice(500, 550), columns=slice(600, 650),
)
print(tile.time_utc, tile.axes, tile.values.shape)  # 50 rows by 50 columns
```

MAIAC values are dimensionless. Excluded pixels carry NaN and the original QA word remains available. Row and column indices refer to the native sinusoidal tile. The file's HDF-EOS grid definition is in `tile.grid_metadata`. The version check uses the embedded granule name because the verified 061 file also contains an older 006 DOI attribute.

#### Report how much of the overpass was observed

Before averaging the tile window, count how many pixels passed the reader’s
screen. Keep the valid count beside the mean so a change in cloud cover or
retrieval quality is visible when you compare overpasses.

```python
import numpy as np

valid = np.isfinite(tile.values)
count = int(valid.sum())
print(tile.time_utc, count, tile.values.size, count / tile.values.size)
mean_aod = tile.values[valid].mean() if count else None
print("Mean 550 nm AOD over valid pixels:", mean_aod)
```

If 500 of the 2,500 pixels survive, the mean describes 20% of the window.
For repeated overpasses, compare the locations of the valid pixels as well.
Two windows can have identical coverage fractions and sample opposite sides
of a plume. With zero valid pixels, retain the time as a gap.

#### Identify the averaging period of a MERRA-2 field

For an hourly `M2T1NXAER` or monthly `M2TMNXAER` file, pass a local NetCDF path. A sample download command is `particula-data earthdata-download G1277981219-GES_DISC data/earthdata/merra-month.nc4`. This command retrieved the January 1980 monthly archive file using the saved Earthdata login. The downloaded bytes matched the copy saved in a browser.

```python
from particula.instruments.earthdata_optics import read_merra2_aod

grid = read_merra2_aod("data/earthdata/merra-month.nc4", time_index=0,
                       rows=slice(245, 255), columns=slice(112, 122))
print(grid.y, grid.x, grid.time_support)  # latitude, longitude, monthly_mean
```

For this January 1980 file, the first cell in the example window (32.5° N, 110° W) has a monthly mean 550 nm optical depth of 0.06228257. Across the 100 cells, the maximum absolute difference between total optical depth and the sum of the dust, sea salt, sulfate, organic carbon and black carbon extinction optical depths was 7.8 × 10⁻⁷. The file timestamp is January 1 at 00:30 UTC and the averaging period covers January. [January 1980 MERRA-2 granule](https://cmr.earthdata.nasa.gov/search/concepts/G1277981219-GES_DISC.html)

To compare mass at the surface or in the atmospheric column, use the same window with `read_merra2_diagnostic`. Choose the species prefix BC (black carbon), OC (organic carbon), DU (dust), SS (sea salt) or SO4 (sulfate). The suffix SMASS selects near-surface concentration in kg m⁻³ and CMASS selects column burden in kg m⁻².

```python
from particula.instruments.earthdata_optics import read_merra2_diagnostic

sulfate = read_merra2_diagnostic(
    "data/earthdata/merra-month.nc4", variable="SO4SMASS", time_index=0,
    rows=slice(245, 246), columns=slice(112, 113),
)
print(sulfate.values.item(), sulfate.units)  # about 1.80e-9 kg m-3
```

For `M2I3NVAER`, supply `level_index` to select a native model layer. On January 1, 1980 at 00:00 UTC, the same cell at zero-based index 71 (native layer 72) has an instantaneous sulfate mixing ratio of 1.03003 × 10⁻⁹ kg kg⁻¹. Read `AIRDENS` on that same layer to convert to mass per m³, or `DELP` for its pressure thickness in Pa. For `M2T1NXADG`, select an archived flux such as `BCEM001` (black carbon emission) or `BCDP001` (dry deposition), both in kg m⁻² s⁻¹. Each field retains the source variable name, description, sign and averaging period. [Model-level granule](https://cmr.earthdata.nasa.gov/search/concepts/G1277026164-GES_DISC.html) · [Budget granule](https://cmr.earthdata.nasa.gov/search/concepts/G1277230650-GES_DISC.html)

Both readers request only the selected science window from the local file. To compare the two arrays, project the tile pixels to geographic coordinates, aggregate valid pixels onto the model grid with an explicit coverage rule, and match overpasses to the model averaging interval. To compare Particula output, integrate modeled 550 nm extinction (m⁻¹) over layer thickness (m). Column optical depth alone does not determine a surface particle number or mass concentration.

### Read an individual aircraft or station instrument

For a supported ICARTT campaign file, the flight reader identifies the instrument from the mission and channels in the header. It retains the UTC time, measurement conditions and channel-specific missing or detection-limit flags. In the ACTIVATE Falcon collection, choose the filename containing the instrument you need. The following example selects the scanning mobility particle sizer on February 14, 2020.

```bash
particula-data earthdata-download G4168877692-LARC_CLOUD data/earthdata/activate-smps.ict
```

```python
from particula.instruments import read_earthdata_flight

smps = read_earthdata_flight("data/earthdata/activate-smps.ict")
print(smps.manifest["profile"]["spectrum"]["axis"]["basis"])  # electrical_mobility
print(smps.integrated_number().collect().head())  # number per m³ at file conditions
```

The same entry point reads ACTIVATE CCN, CPC, PILS, AMS, LAS and optical files, FIREX-AQ AOP optical and thermodenuded UHSAS files, ORACLES UND PCASP, CAMP2Ex and KORUS-AQ LARGE APS, and ATom SP2 and PALMS. The number spectra retain their mobility, optical or aerodynamic [diameter basis](../../theory/properties/equivalent-diameters.md#theory-3.4). For scalar channels, consult the profile's `source_description` and `output_unit`. In particular, CCN number corresponds to the counter's water supersaturation, and PILS reports ions in the sampled size range.

When comparing an aircraft size spectrum with a reported total, check which bins the total covers. For ORACLES PCASP, `SPP200TotIn` covers all channels and `SPP200Total` excludes the first. On the sampled CAMP2Ex flight, the APS bin integral differed from the reported number concentration by a median of 7.9% and a 95th percentile of 92%. The reader preserves both quantities.

Download the station archive with
`particula-data earthdata-download G2788356365-ORNL_CLOUD data/earthdata/aeronet_2000.zip`.
The SAFARI 2000 AERONET archive stores each station as a separate CSV. Pass the ZIP member name to load that station's time-by-wavelength array of dimensionless optical depth. For Ascension Island the first 500 nm value is 0.095303 and the first 380 nm value is missing. Use the station latitude and longitude to match a model column. [Station archive](https://cmr.earthdata.nasa.gov/search/concepts/G2788356365-ORNL_CLOUD.html)

```python
from particula.instruments.earthdata_station import read_safari_aeronet

site = read_safari_aeronet("data/earthdata/aeronet_2000.zip",
                           member="aeronet_2000/aeronet2000_ascension_is.csv")
print(site.wavelength_nm, site.values[0])
```

### Choose a reader for a downloaded file

NASA search and download use Python’s standard library. The readers below accept
a local file from the Particula downloader, a browser or a provider’s Python
tools. Keep the original granule filename when possible. Some products use it
to identify the instrument or version.

Install the dependencies in the row for your file. For tabular data,
run `python -m pip install "particula[data]>=0.5.0"`.
For a NetCDF file, for example, install `netCDF4` in the same environment with
`python -m pip install netCDF4`.

| Local product | Reader in `particula.instruments` | Optional dependency | Result |
| --- | --- | --- | --- |
| [ATom AMP ICARTT](#choose-the-atom-particle-file-by-measurement) | `read_atom_amp` | `particula[data]` | Dry optical number spectra or integrated channels with UTC timestamps and quality flags |
| [Campaign ICARTT](#read-an-individual-aircraft-or-station-instrument) | `read_earthdata_flight` | `particula[data]` | Time series or number spectra with the instrument’s diameter basis |
| [SAFARI 2000 AERONET station ZIP](#read-an-individual-aircraft-or-station-instrument) | `earthdata_station.read_safari_aeronet` | Base installation | Column optical depth by time and wavelength at one station |
| [MODIS MAIAC tile](#read-a-550-nm-optical-depth-window) | `earthdata_optics.read_maiac_aod` | `pyhdf` | Screened 550 nm optical depth for one overpass and tile window |
| [MERRA-2 reanalysis](#read-a-550-nm-optical-depth-window) | `earthdata_optics.read_merra2_aod`, `earthdata_optics.read_merra2_diagnostic` | `netCDF4` | A spatial window for the selected time, variable and, for model-level files, layer |
| Satellite swaths, Deep Blue daily grids, MISR daily grids, CALIOP, OMPS, FIREX-AQ CPL and ATom synthesis | `earthdata_array.read_earthdata_array` | `pyhdf` for HDF4, `netCDF4` for NetCDF or HDF5 | Masked multidimensional fields with named axes, geolocation or grid metadata, and companion quality or sampling fields |
| ATom flight observations and paired CAM5/GEOS APM model spectra | `earthdata_intercomparison.read_atom_intercomparison` | Base installation | Number per dry diameter bin per m³ of standard air, with flight time, pressure and position |
| GFED 4.1s monthly emissions | `earthdata_surface.read_gfed_emissions` | `netCDF4` | Emitted kg of a selected species per m² per month, and grid-cell area in m² |
| SEDAC global annual PM₂.₅ | `earthdata_surface.read_sedac_pm25` | `netCDF4` | A latitude–longitude window of annual mean kg m⁻³ |
| SEDAC U.S. annual PM₂.₅ components | `earthdata_surface.read_sedac_component` | `particula[data]` and `pyreadr>=0.5.9` | Row-aligned longitude, latitude and component concentration in kg m⁻³ on the 50 m urban or 1 km non-urban grid |

#### Read one satellite window

Download a daytime Terra MODIS 10 km swath from August 1, 2023. This granule has an aerosol retrieval at the selected footprint. The archive can also return swaths where every aerosol pixel is missing.

```bash
particula-data earthdata-download G2747940788-LAADS data/earthdata/MOD04_L2.A2023213.1740.061.2023214191104.hdf
```

Inspect the dimension names before choosing a slice. The 550 nm optical depth at zero-based row 5, column 32 is 0.15. The accompanying latitude, longitude, scan time and quality code refer to that same footprint.

```python
from particula.instruments.earthdata_array import (
    earthdata_array_dimensions,
    read_earthdata_array,
)

path = "data/earthdata/MOD04_L2.A2023213.1740.061.2023214191104.hdf"
print(earthdata_array_dimensions(path))
swath = read_earthdata_array(path, window={
    "Cell_Along_Swath:mod04": slice(5, 6),
    "Cell_Across_Swath:mod04": slice(32, 33),
})
print(swath.fields["Optical_Depth_Land_And_Ocean"].values.item())
print(swath.fields["Land_Ocean_Quality_Flag"].values.item())
```

Use the same entry point for the supported swath, daily grid and lidar products in the reader table. MAIAC tiles use `read_maiac_aod`. Inspect `field.dimensions`, `field.units` and `field.attributes` before combining fields. Swath geolocation is two-dimensional. MISR daily grids carry their HDF-EOS definition in `metadata["StructMetadata.0"]`. For stacked fields the window can select individual wavelengths, altitudes and aerosol classes. Each field retains its axes even when the slice contains one element. Use a small window for the first read.

Fill and out-of-range science values are masked. Apply the product-specific quality flags appropriate to your analysis. The Deep Blue L2 reader selects the archive's QA-filtered best estimate. PACE OCI UAA v3.1 supplies conflicting distance metadata on a categorical AOD flag, so its values are returned as the original integer codes. CALIOP extinction in km⁻¹ is returned in m⁻¹. CPL layer slots outside each profile's reported layer count are masked. Some CPL variables have no unit attribute in the file. Their native values retain `units=None`.

#### Compare the observed and modeled ATom spectra

For the July 29, 2016 flight, download the daily CAM5 or GEOS size file and its APM diameter table. The fifth CAM5 scan has 40 bins. The model archive repeats four bin labels in its header, and the reader uses the 40 column positions and the accompanying diameter table. For the observed product, use the mission's number spectrum, matching flight parameters and observed diameter table. The measured product reports number per decade of diameter, with 66 bins on its own grid. [ATom intercomparison and data guide](https://doi.org/10.3334/ORNLDAAC/1684)

For these two comparisons, download the five inputs to the same folder.
The observed spectrum uses the flight-parameter file for time and position.

```bash
particula-data earthdata-download G2704957498-ORNL_CLOUD data/earthdata/ATom1CAM5size20160729.txt
particula-data earthdata-download G2704957418-ORNL_CLOUD data/earthdata/APM_diameters.txt
particula-data earthdata-download G2704957587-ORNL_CLOUD data/earthdata/ATom1_final_dndlogd.txt
particula-data earthdata-download G2704957615-ORNL_CLOUD data/earthdata/ATom_diameters.txt
particula-data earthdata-download G2704957606-ORNL_CLOUD data/earthdata/ATom1_SDparams.txt
```

Read one CAM5 scan and the first 100 observation records using their respective diameter tables.

```python
from pathlib import Path
from particula.instruments.earthdata_intercomparison import read_atom_intercomparison

folder = Path("data/earthdata")
model = read_atom_intercomparison(
    folder / "ATom1CAM5size20160729.txt",
    diameters=folder / "APM_diameters.txt", rows=slice(4, 5),
)
observed = read_atom_intercomparison(
    folder / "ATom1_final_dndlogd.txt", diameters=folder / "ATom_diameters.txt",
    flight_parameters=folder / "ATom1_SDparams.txt", rows=slice(0, 100),
)
print(model.origin, model.time_utc, observed.edges_m)
```

Select coincident UTC times and a common diameter interval for comparison. Each result preserves its native bin edges, position, and standard air-volume basis. For the separate ATom synthesis collection, `read_earthdata_array` accepts both the 60-second flight file and the altitude-binned profile file.

#### Read emissions and annual surface mass

For GFED, download the **yearly emissions HDF5** and the **emission factors summary CSV**. For the example below, the granule IDs are `G2764666409-ORNL_CLOUD` (1997 emissions) and `G2764668937-ORNL_CLOUD` (factor table). Save each file with its original name. Select a species label from the summary. For PM₂.₅, the reader weights dry matter consumption by the six fire-type fractions and their emission factors. Multiplying by cell area gives emitted kilograms over that calendar month. [GFED collection](https://doi.org/10.3334/ORNLDAAC/1293)

```python
from pathlib import Path
from particula.instruments.earthdata_surface import read_gfed_emissions

folder = Path("data/earthdata")
january = read_gfed_emissions(
    folder / "GFED4.1s_1997.hdf5", folder / "GFED4_Emission_Factors_Summary.csv",
    month=1, species="PM2.5", rows=slice(300, 320), columns=slice(700, 720),
)
emitted_kg = (january.mass_per_area * january.cell_area_m2).sum()
```

Both SEDAC readers accept an original ZIP or an extracted data file. For repeated windows, extract the science file once. The global NetCDF uses geographic row and column indices. The U.S. RDS stores coordinates alongside each predicted concentration, so request a row window and use the returned coordinates. A row limit bounds the returned data, while decompression still requires space for the archive member. For the files below, use granules `G3550277828-ESDIS` (global PM₂.₅) and `G3553462561-ESDIS` (U.S. sulfate) and save each ZIP with its original name.

```python
from pathlib import Path
from particula.instruments.earthdata_surface import read_sedac_pm25, read_sedac_component

folder = Path("data/earthdata")
global_pm = read_sedac_pm25(
    folder / "sdei-global-annual-gwr-pm2-5-modis-misr-seawifs-viirs-aod-v5-gl-04-1998-netcdf.zip",
    rows=slice(8000, 8001), columns=slice(6878, 6879),
)
sulfate = read_sedac_component(
    folder / "aqdh-pm2-5-component-ec-nh4-no3-oc-so4-50m-1km-contiguous-us-2000-2019-so4-2016-non-urban-rds.zip",
    start_row=0, row_count=1000,
)
print(global_pm.year, global_pm.values, sulfate.species, sulfate.resolution)
```

### Satellite column retrievals

| Collection and version | Instrument or source | Particula research use |
| --- | --- | --- |
| [MCD19A2 061](https://cmr.earthdata.nasa.gov/search/concepts/C2324689816-LPCLOUD.html) | MODIS MAIAC | Compare 550 nm optical depth at individual overpasses over land. |
| [MOD04_L2 6.1](https://cmr.earthdata.nasa.gov/search/concepts/C1443533440-LAADS.html) | Terra MODIS | Compare morning AOD at the native 10 km retrieval footprint. |
| [MYD04_L2 6.1](https://cmr.earthdata.nasa.gov/search/concepts/C1443533683-LAADS.html) | Aqua MODIS | Sample afternoon AOD separately when testing diurnal variability. |
| [MOD04_3K 6.1](https://cmr.earthdata.nasa.gov/search/concepts/C1443420430-LAADS.html) | Terra MODIS | Resolve plume gradients with 3 km Dark Target retrievals. |
| [MIL2ASAE 003](https://cmr.earthdata.nasa.gov/search/concepts/C2854336973-LARC_CLOUD.html) | Terra MISR | Compare multi-angle optical depth and aerosol mixtures. |
| [MIL3DAE 4](https://cmr.earthdata.nasa.gov/search/concepts/C3387017630-LARC_CLOUD.html) | Terra MISR | Compare daily regional component optical depths. |
| [AERDB_L2_VIIRS_SNPP 2.1](https://cmr.earthdata.nasa.gov/search/concepts/C4217896394-LAADS.html) | S-NPP VIIRS | Compare Deep Blue AOD across land and ocean scenes. |
| [AERDB_L2_ABI_G16 1](https://cmr.earthdata.nasa.gov/search/concepts/C3352432008-LAADS.html) | GOES-16 ABI | Follow plume evolution within a day in the Americas. |
| [AERDB_L2_AHI_H08 1](https://cmr.earthdata.nasa.gov/search/concepts/C3352415929-LAADS.html) | Himawari-8 AHI | Test the timing of aerosol transport over East Asia. |
| [AERDB_D3_GEOLEO_Merged 1](https://cmr.earthdata.nasa.gov/search/concepts/C3348072630-LAADS.html) | Merged Deep Blue | Compare daily multi-platform AOD at one-degree resolution. |
| [OMAERUV 004](https://cmr.earthdata.nasa.gov/search/concepts/C3185856256-GES_DISC.html) | Aura OMI near UV | Evaluate aerosol absorption using UV AOD and single-scattering albedo. |
| [OMAERO 004](https://cmr.earthdata.nasa.gov/search/concepts/C3454342619-GES_DISC.html) | Aura OMI multiwavelength | Identify absorbing plumes with the version 004 absorbing aerosol index. |
| [S5P_L2__AER_AI_HiR 3](https://cmr.earthdata.nasa.gov/search/concepts/C4392195663-GES_DISC.html) | Sentinel-5P TROPOMI | Screen absorbing-aerosol events along the satellite track. |
| [PACE_OCI_L2_AER_UAA 3.1](https://cmr.earthdata.nasa.gov/search/concepts/C3620139465-OB_CLOUD.html) | PACE OCI UAA | Compare spectral aerosol retrievals from a hyperspectral imager. |
| [PACE_SPEXONE_L2_AER_RTAPLAND 4.0](https://cmr.earthdata.nasa.gov/search/concepts/C4126554461-OB_CLOUD.html) | PACE SPEXone RemoTAP land | Evaluate a polarimetric land retrieval at its own wavelengths. |
| [PACE_SPEXONE_L2_AER_RTAPOCEAN 4.0](https://cmr.earthdata.nasa.gov/search/concepts/C4126554526-OB_CLOUD.html) | PACE SPEXone RemoTAP ocean | Test marine optical closure against the ocean retrieval. |

### Vertical profiles and layers

| Collection and version | Instrument or source | Particula research use |
| --- | --- | --- |
| [CAL_LID_L2_05kmAPro-Standard-V5-00 V5-00](https://cmr.earthdata.nasa.gov/search/concepts/C3551627908-LARC_CLOUD.html) | CALIPSO CALIOP | Integrate altitude-resolved extinction over valid lidar bins. |
| [CAL_LID_L2_05kmALay-Standard-V5-00 V5-00](https://cmr.earthdata.nasa.gov/search/concepts/C3463063987-LARC_CLOUD.html) | CALIPSO CALIOP | Match smoke or dust to detected layer boundaries and subtype. |
| [CAL_LID_L3_Tropospheric_APro_AllSky-Standard-V5-00 V5-00](https://cmr.earthdata.nasa.gov/search/concepts/C3964849274-LARC_CLOUD.html) | CALIPSO CALIOP | Compare monthly all-sky tropospheric profile statistics. |
| [CAL_LID_L3_Stratospheric_APro-Standard-V2-00 V2-00](https://cmr.earthdata.nasa.gov/search/concepts/C3964849308-LARC_CLOUD.html) | CALIPSO CALIOP | Compare stratospheric aerosol profiles separately from the troposphere. |
| [OMPS_NPP_LP_L2_AER_DAILY 2.5](https://cmr.earthdata.nasa.gov/search/concepts/C3623516487-GES_DISC.html) | S-NPP OMPS limb profiler | Test stratospheric spectral extinction along limb profiles. |
| [FIREXAQ_AerosolCloud_AircraftRemoteSensing_ER2_CPL_Data 1](https://cmr.earthdata.nasa.gov/search/concepts/C3880608138-LARC_CLOUD.html) | FIREX-AQ CPL | Locate smoke vertically along an ER-2 flight track. |

### Surface and aircraft observations

| Collection and version | Instrument or source | Particula research use |
| --- | --- | --- |
| [AERONET_aerosol_706 1](https://cmr.earthdata.nasa.gov/search/concepts/C2788355135-ORNL_CLOUD.html) | SAFARI 2000 AERONET | Collocate model columns with ground-based sun photometers. |
| [ATom_AMP_Instrument_Data_1671 1](https://cmr.earthdata.nasa.gov/search/concepts/C3012767955-ORNL_CLOUD.html) | ATom AMP | Compare binned airborne particle number and microphysical properties. |
| [ATom_SP2_Instrument_Data_1672 1](https://cmr.earthdata.nasa.gov/search/concepts/C2676881465-ORNL_CLOUD.html) | ATom SP2 | Compare refractory black carbon to simulated absorbing material. |
| [ATom_PALMS_Instrument_Data_1733 1](https://cmr.earthdata.nasa.gov/search/concepts/C2704946432-ORNL_CLOUD.html) | ATom PALMS | Compare composition classes across particle sizes and air masses. |
| [ATom_Aerosol_Properties_V2_2111 2.2](https://cmr.earthdata.nasa.gov/search/concepts/C2698465642-ORNL_CLOUD.html) | ATom multi-instrument synthesis | Evaluate size and composition against a common flight dataset. |
| [ATom_Aerosols_Meteorology_1684 1](https://cmr.earthdata.nasa.gov/search/concepts/C2704953786-ORNL_CLOUD.html) | ATom observations and models | Compare tropical size distributions with collocated global simulations. |
| [ACTIVATE_Aerosol_AircraftInSitu_Falcon_Data 1](https://cmr.earthdata.nasa.gov/search/concepts/C3880544188-LARC_CLOUD.html) | ACTIVATE Falcon suite | Relate boundary-layer aerosol observations to marine cloud cases. |
| [FIREXAQ_Aerosol_AircraftInSitu_DC8_Data 1](https://cmr.earthdata.nasa.gov/search/concepts/C3880608070-LARC_CLOUD.html) | FIREX-AQ DC-8 suite | Follow aerosol evolution across aircraft smoke-plume transects. |
| [ORACLES_Aerosol_AircraftInSitu_Data 1](https://cmr.earthdata.nasa.gov/search/concepts/C3880790404-LARC_CLOUD.html) | ORACLES aircraft suite | Evaluate aerosol measured above southeast Atlantic clouds. |
| [CAMP2Ex_Aerosol_AircraftInSitu_P3_Data 1](https://cmr.earthdata.nasa.gov/search/concepts/C3880547436-LARC_CLOUD.html) | CAMP2Ex P-3 suite | Compare tropical maritime aerosol across sampled environments. |
| [KORUSAQ_Aerosol_AircraftInSitu_DC8_Data 1](https://cmr.earthdata.nasa.gov/search/concepts/C3880705660-LARC_CLOUD.html) | KORUS-AQ DC-8 suite | Compare pollution aerosol across Korean flight segments. |

### Reanalysis, emissions and surface fine mass

| Collection and version | Instrument or source | Particula research use |
| --- | --- | --- |
| [M2T1NXAER 5.12.4](https://cmr.earthdata.nasa.gov/search/concepts/C1276812830-GES_DISC.html) | MERRA-2 GOCART | Compare hourly column aerosol optical depth and species diagnostics. |
| [M2TMNXAER 5.12.4](https://cmr.earthdata.nasa.gov/search/concepts/C1276812866-GES_DISC.html) | MERRA-2 GOCART | Compare monthly mean AOD with matching model averages. |
| [M2I3NVAER 5.12.4](https://cmr.earthdata.nasa.gov/search/concepts/C1276812882-GES_DISC.html) | MERRA-2 GOCART | Compare species mass mixing ratios on native model levels. |
| [M2T1NXADG 5.12.4](https://cmr.earthdata.nasa.gov/search/concepts/C1276812829-GES_DISC.html) | MERRA-2 GOCART | Evaluate hourly species emission and deposition budgets. |
| [fire_emissions_v4_R1_1293 4.1](https://cmr.earthdata.nasa.gov/search/concepts/C2763353619-ORNL_CLOUD.html) | GFED v4.1 | Use biomass burning emissions and documented species factors as source terms. |
| [CIESIN_SEDAC_SDEI_GWRPM25_MMSVAOD_5GL04 5.04](https://cmr.earthdata.nasa.gov/search/concepts/C3540908987-ESDIS.html) | SEDAC global PM2.5 | Compare annual near-surface fine mass with the satellite-derived estimate. |
| [CIESIN_SEDAC_AQDH_PM25COM_US_1KM 1.00](https://cmr.earthdata.nasa.gov/search/concepts/C3540908161-ESDIS.html) | SEDAC US PM2.5 components | Compare annual component mass for sulfate, nitrate, ammonium and carbon. |
