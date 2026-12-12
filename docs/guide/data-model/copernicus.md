# Download Copernicus atmospheric reanalysis

Use the Copernicus Atmosphere Data Store (ADS) to retrieve a CAMS EAC4 field
of total aerosol optical depth at 550 nm. ADS creates a job for each selection.
The job ID lets you start the request, close the terminal, and collect the
result later. This walkthrough uses one analysis time and a New Mexico region.

## Set up ADS access in your browser

1. Open the ADS API setup page. Select **Login** or **Register**, complete
   the account steps, and return to the setup page while signed in.
   [ADS API setup](https://ads.atmosphere.copernicus.eu/how-to-api)
2. Under **Setup the CDS Api key**, find the configuration for
   `https://ads.atmosphere.copernicus.eu/api`. Copy just the personal access
   token value after `key:`. Particula can save this value directly.
3. Open the EAC4 dataset's **Download** tab. Review the terms at the bottom
   of the form and accept them if you agree. ADS requires this step in the
   browser before API retrieval. [EAC4 download form](https://ads.atmosphere.copernicus.eu/datasets/cams-global-reanalysis-eac4?tab=download)
4. Follow the [Particula installation steps](measurements.md#authenticate-once-and-download-archive-files).
   With your Python environment active, run the following commands. Paste the ADS token
   at the hidden prompt. On a desktop, expect `system credential store`.

```bash
particula-data login copernicus
particula-data status copernicus
```

## Submit one job

Save the following as `eac4-request.json`. It requests the January 1, 2025
18:00 UTC analysis. The area coordinates in degrees are north, west, south,
east. To adapt the selection, use **Show API request code** on the dataset
form to find the accepted variable names, dates and formats.

```json
{
  "variable": ["total_aerosol_optical_depth_550nm"],
  "date": ["2025-01-01/2025-01-01"],
  "time": ["18:00"],
  "area": [37, -109.1, 31.3, -103],
  "data_format": "grib"
}
```

When pairing this field with the [NASA MAIAC tiles](earthdata.md#find-the-science-file-and-verify-the-download),
use the same region in each service's coordinate order. The ADS area above
starts at the northwest corner. The matching Earthdata search starts at the
southwest corner: `--bbox -109.1 31.3 -103 37`. Matching bounds selects a
common region; use each satellite observation's time when comparing it with
the 18:00 UTC analysis.

Run this command once. Copy the job ID it prints. Submission confirms that
ADS accepted the request. File generation can take longer.

```bash
particula-data copernicus-submit cams-global-reanalysis-eac4 eac4-request.json
```

Open a fresh terminal, activate the same environment, and replace `JOB_ID`
below with the ID you saved. The command waits for the job and writes its
result to the displayed path. After an interruption or wait timeout, repeat
this download command with the same ID.

```bash
particula-data copernicus-download JOB_ID data/cams/aod550.grib
particula-data verify data/cams/aod550.grib
```

The receipt includes the job ID and, when ADS supplies them, the collection
and selection fields such as variable, time, area and format. Keep your
request JSON so you can reproduce the selection if the job expires.
For the selection above, a fresh Particula process used the saved ADS token to
download a 300-byte GRIB edition 1 file. Its size and SHA-256 matched the
download receipt. A fresh request for the same selection receives its own
job ID and receipt.

Check the format from Python. Optical depth is dimensionless and describes
the atmospheric column. Preserve the analysis time, grid cell and wavelength
when comparing the reanalysis with satellite retrievals or model output.
[EAC4 product description](https://ads.atmosphere.copernicus.eu/datasets/cams-global-reanalysis-eac4)

```python
from pathlib import Path

path = Path("data/cams/aod550.grib")
with path.open("rb") as stream:
    assert stream.read(4) == b"GRIB"
print(path, path.stat().st_size, "bytes")
```

## Select a grid point for a site

A `GRIB` header identifies the file format. To compare a surface site's
column measurement with EAC4, also check the field, valid time and distance
to the nearest grid point. For example, sample the downloaded New Mexico
field at 35.08° N, 106.65° W. Install the Python reader with
`python -m pip install eccodes` and run this on the single-message file
from the download step.

```python
import eccodes as ec

with open("data/cams/aod550.grib", "rb") as stream:
    message = ec.codes_grib_new_from_file(stream)
    try:
        assert ec.codes_get(message, "paramId") == 210207  # Total AOD at 550 nm
        print(ec.codes_get(message, "validityDate"), ec.codes_get(message, "validityTime"))
        point, = ec.codes_grib_find_nearest(message, 35.08, -106.65)
        print(point["lat"], point["lon"], point["distance"], point["value"])
    finally:
        ec.codes_release(message)
```

For 18:00 UTC on January 1, 2025, the nearest grid point is 35.25° N,
106.50° W, about 23.3 km from the site. Its dimensionless AOD is **0.03894**.
Report the site and grid coordinates together so the spatial separation is
clear. A sun photometer comparison also needs a measurement at a compatible
time and wavelength. [Match the AERONET wavelength and time](../data-sources/aeronet.md#match-the-wavelength-and-time)

### Check sensitivity to the chosen grid point

For this site, bilinear interpolation gives nearly the same AOD as the nearest
center. To reproduce the comparison, use the four centers that bracket the
site in the [bundled field](../../studies/examples/copernicus_aerosol_optical_depth.py).
At 34.50° N the values at 107.25° W and 106.50° W are 0.040551 and
0.043759. At 35.25° N they are 0.032076 and 0.038943 in the same order.

The site lies 80% of the way east across this rectangle. Weight the western
value by 0.20 and the eastern value by 0.80 in each row. Then interpolate
between the two row estimates using the northward fraction
`(35.08 - 34.50) / 0.75`. The result is 0.03883, about 0.00012 below the
nearest-center value using unrounded data. This difference measures sensitivity
to the sampling method at this time. Both estimates use the same coarse field
and can miss an aerosol plume narrower than the grid spacing.

## Plot aerosol optical depth

The worked example maps aerosol optical depth on the 0.75° EAC4 grid for
January 1, 2025 at 18:00 UTC. Each value describes how strongly aerosols in
the atmospheric column scatter and absorb 550 nm light. You can reproduce
the figure offline with the example data, or use the download steps above
to retrieve the field directly from ADS.
[Plot the New Mexico aerosol field](../../studies/examples/copernicus_aerosol_optical_depth.py)

The map uses data from the Copernicus Atmosphere Monitoring Service (CAMS),
distributed by ECMWF through the Atmosphere Data Store. Cite the dataset
when reusing the example or its figure.
[CAMS global reanalysis (EAC4), DOI 10.24381/d58bbf47](https://doi.org/10.24381/d58bbf47)

## Use the same selection from Python

For a new request, the programmatic equivalent reads the same JSON and
records the job ID before waiting. For a job already submitted from the
terminal, pass its existing ID directly to `download_copernicus`.

```python
import json
from pathlib import Path
from particula.data.sources import submit_copernicus, download_copernicus

inputs = json.loads(Path("eac4-request.json").read_text())
job_id = submit_copernicus("cams-global-reanalysis-eac4", inputs)
Path("eac4-job.txt").write_text(job_id)
path = download_copernicus(job_id, "data/cams/aod550.grib")
```

If ADS returns HTTP 401 or 403, check that the token came from ADS and
that the same account accepted the EAC4 terms. Use
`particula-data login copernicus` to replace the saved token. For a failed
job, inspect the request in your ADS account and compare its selection with
the current download form before submitting a corrected request.
