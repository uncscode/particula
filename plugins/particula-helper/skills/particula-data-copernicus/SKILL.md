---
name: particula-data-copernicus
description: "Select CAMS atmospheric reanalysis fields, submit or resume Copernicus Atmosphere Data Store jobs and verify downloaded assets with Particula."
---

# Use Copernicus ADS data

For CAMS use the Atmosphere Data Store. ERA5 and Sentinel workflows use other catalogs. Read `guide/data-model/copernicus.md` from the user's Particula docs. Set up the ADS account with `setup-data-sources`. The user reviews dataset-specific terms in the browser.

Select a collection, variable, UTC date/time, format, and north, west, south, east area. Use the dataset form's **Show API request code** to confirm current field names. The EAC4 example uses one analysis time and `total_aerosol_optical_depth_550nm`. Submit once with `particula-data copernicus-submit COLLECTION INPUTS.json`. Save the returned job ID before waiting. To continue the same job use `particula-data copernicus-download JOB_ID TARGET`. For an expired result check its status in ADS before submitting again.

Run `particula-data verify TARGET`. Check the GRIB parameter, valid time, grid and units before comparing with a measurement. Label the field as reanalysis and state how you matched a satellite overpass to the analysis time. Catalog access, job acceptance and a verified file are distinct outcomes; report the stage actually reached.
