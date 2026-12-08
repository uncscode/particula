---
description: Compare study datasets, atmospheric observations, reanalysis and terrain archives by data product, search access and download credentials.
---

# Data sources

Choose the source by the quantity your study needs. A 3DEP tile gives the ground
elevation beneath a site. An ARM instrument can measure aerosol properties at
that site. AERONET measures spectral aerosol optical depth through the atmospheric
column above a station. Earthdata offers satellite and aircraft products, while the Copernicus
Atmosphere Data Store supplies gridded atmospheric fields. When reproducing a
published study, use its Zenodo version DOI to retrieve the authors' original files.

If you already have a file, start with what you want to recover from it:

- For a counter log or a mobility-sizer export, [read the two bundled instrument excerpts](../../studies/examples/measurement_import.py) to trace a repaired count rate and reconstruct a scan total. You can run both without an archive account.
- For a downloaded ARM file, choose the [surface weather conversion](../data-model/arm.md#convert-a-utc-observation-to-model-inputs) or the [aerosol instrument reader](../data-model/arm-aerosol.md#read-a-size-distribution) according to its datastream.
- For a NASA granule, [match the product to a reader](../data-model/earthdata.md#choose-a-reader-for-a-downloaded-file) before installing a file-format dependency.

| Source and Particula walkthrough | Data available | Search or browse | Retrieve files |
| --- | --- | --- | --- |
| [ESA WorldCover](worldcover.md) | Categorical land cover for screening possible dust-source surfaces | Find 2021 v200 classification tiles intersecting a bounding box | Public download of original GeoTIFFs. [WorldCover access](https://esa-worldcover.org/en/data-access) |
| [E3SM reference inputs](e3sm.md) | CASS forcing, prescribed-aerosol climatology, initial state, terrain, cloud microphysics and radiation tables | List the 16 pinned inputs offline by path and role | Public HTTPS archive. Verify the complete input tree offline. [E3SM atmosphere inputs](https://web.lcrc.anl.gov/public/e3sm/inputdata/atm/) |
| [PANGAEA](pangaea.md) | Aircraft meteorology, radar profiles and lidar cloud tops for an ACLOUD flight | Preview an explicit DOI, its child records or linked files | Public originals for the selected flight. [PANGAEA data access](https://wiki.pangaea.de/wiki/Data_Access_and_Reuse) |
| [Zenodo](zenodo.md) | Original files deposited with a study, including instrument data and supplementary tables | Preview filenames, byte counts, MD5 checksums and attribution by record ID or Zenodo DOI | Public files by version DOI and filename. [Zenodo records API](https://developers.zenodo.org/#records) |
| [USGS 3DEP](usgs-3dep.md) | Bare-earth elevation for a US study domain in one-arc-second GeoTIFF tiles, with edition metadata | Open bounding-box search | Open. No account or API token. [USGS National Map](https://apps.nationalmap.gov/tnmaccess/) |
| [AERONET V3](aeronet.md) | Direct-sun spectral aerosol optical depth, spectral deconvolution and provisional lunar AOD | Select an exact site name or geographic bounds and an explicit date interval | Public web service. [NASA AERONET](https://aeronet.gsfc.nasa.gov/print_web_data_help_v3.html) |
| [DOE ARM](../data-model/arm.md) | Site meteorology and instrument time series, including aerosol number, size, optical properties and composition | ARM Live file listing uses an ARM username and access token | Same username and token. [ARM Live](https://armlive.svcs.arm.gov/) |
| [NASA Earthdata](../data-model/earthdata.md) | Satellite aerosol optical depth and vertical profiles, aircraft observations, and atmospheric model products | Open search of public NASA Common Metadata Repository records | Earthdata Login token for protected science files. [NASA account guidance](https://urs.earthdata.nasa.gov/documentation/what_do_i_need_to_know) |
| [Copernicus Atmosphere Data Store](../data-model/copernicus.md) | CAMS atmospheric composition reanalysis, including gridded aerosol optical depth by time and region | Open dataset catalog | Sign in, accept the dataset terms, and use a personal access token to submit and collect an ADS job. [ADS API setup](https://ads.atmosphere.copernicus.eu/how-to-api) |

For downloads with receipts, keep each file and its adjacent
`.particula-provenance/` directory together. Use `particula-data verify FILE`
to check a file against its receipt offline. For the E3SM collection,
`particula-data e3sm-verify DIRECTORY` checks all 16 paths against the
packaged manifest. For a protected archive, the
[credential setup guide](../data-model/measurements.md#authenticate-once-and-download-archive-files)
covers desktop and batch access.

Looking for **ESA EarthCARE**? The Particula integration for extinction and
target-classification profiles is proposed in [issue #1806](https://github.com/uncscode/particula/issues/1806).
ESA's own walkthrough supports open catalog discovery and uses an authorized EO
Sign In account token for data access. [ESA EarthCARE access example](https://catalog.maap.eo.esa.int/doc/examples/ESAMAAP_ecdataaccess.html)
