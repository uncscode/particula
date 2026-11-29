---
name: particula-data-copernicus
description: "Retrieve and verify CAMS reanalysis fields with Particula, or plot regional 550 nm aerosol optical depth from a local EAC4 GRIB file."
---

# Use Copernicus ADS data

For CAMS use the Atmosphere Data Store. ERA5 and Sentinel workflows use other catalogs. Read `guide/data-model/copernicus.md` from the user's Particula docs. Set up the ADS account with `setup-data-sources`. If ADS reports that a dataset licence has not been accepted, direct the user to the dataset’s Download tab. Retry the selection after they accept the terms with the account that issued the token.

Select a collection, variable, UTC date/time, format, and north, west, south, east area. Use the dataset form's **Show API request code** to confirm current field names. The EAC4 example uses one analysis time and `total_aerosol_optical_depth_550nm`. Submit once with `particula-data copernicus-submit COLLECTION INPUTS.json`. Save the returned job ID before waiting. To continue the same job use `particula-data copernicus-download JOB_ID TARGET`. For an expired result check its status in ADS before submitting again.

Run `particula-data verify TARGET`. Check the GRIB parameter, valid time, grid and units before comparing with a measurement. Label the field as reanalysis and state how you matched a satellite overpass to the analysis time. Catalog access, job acceptance and a verified file are distinct outcomes; report the stage actually reached.

For a map of EAC4 aerosol optical depth, use the worked example at
`studies/examples/copernicus_aerosol_optical_depth.py` in the Particula docs.
The example ZIP includes the original regional GRIB and its ADS request JSON.
From the extracted ZIP, run `python example.py --output cams-aod.png` for an
offline example, or pass `--grib PATH` for a different single-time regional
550 nm field. Decoding and plotting use ecCodes, NumPy and Matplotlib. Report
the valid UTC time and interpret each cell as dimensionless column optical depth.
