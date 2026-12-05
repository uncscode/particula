---
description: Compare atmospheric observations, reanalysis and terrain archives by data product, search access and download credentials.
---

# Data sources

Choose the source by the quantity your study needs. A 3DEP tile gives the ground
elevation beneath a site. An ARM instrument can measure aerosol properties at
that site. Earthdata offers satellite and aircraft products, while the Copernicus
Atmosphere Data Store supplies gridded atmospheric fields.

| Source and Particula walkthrough | Data available | Search or browse | Retrieve files |
| --- | --- | --- | --- |
| [Zenodo](#retrieve-a-versioned-zenodo-record) | Original files deposited with a study, including instrument data and supplementary tables | Preview filenames, byte counts, MD5 checksums and attribution by record ID or Zenodo DOI | Public files by version DOI and filename. [Zenodo records API](https://developers.zenodo.org/#records) |
| [USGS 3DEP](usgs-3dep.md) | Bare-earth elevation for a US study domain in one-arc-second GeoTIFF tiles, with edition metadata | Open bounding-box search | Open. No account or API token. [USGS National Map](https://apps.nationalmap.gov/tnmaccess/) |
| [DOE ARM](../data-model/arm.md) | Site meteorology and instrument time series, including aerosol number, size, optical properties and composition | ARM Live file listing uses an ARM username and access token | Same username and token. [ARM Live](https://armlive.svcs.arm.gov/) |
| [NASA Earthdata](../data-model/earthdata.md) | Satellite aerosol optical depth and vertical profiles, aircraft observations, and atmospheric model products | Open search of public NASA Common Metadata Repository records | Earthdata Login token for protected science files. [NASA account guidance](https://urs.earthdata.nasa.gov/documentation/what_do_i_need_to_know) |
| [Copernicus Atmosphere Data Store](../data-model/copernicus.md) | CAMS atmospheric composition reanalysis, including gridded aerosol optical depth by time and region | Open dataset catalog | Sign in, accept the dataset terms, and use a personal access token to submit and collect an ADS job. [ADS API setup](https://ads.atmosphere.copernicus.eu/how-to-api) |

Each walkthrough shows how to obtain one original file with the
`particula-data` command or `particula.data.sources` in Python. Retain the
file and its adjacent `.particula-provenance/` directory together. Later,
`particula-data verify FILE` recomputes the SHA-256 and finds the receipt
without contacting the provider. For a protected archive, the
[credential setup guide](../data-model/measurements.md#authenticate-once-and-download-archive-files)
covers desktop and batch access.

Looking for **ESA EarthCARE**? The Particula integration for extinction and
target-classification profiles is proposed in [issue #1806](https://github.com/uncscode/particula/issues/1806).
ESA's own walkthrough supports open catalog discovery and uses an authorized EO
Sign In account token for data access. [ESA EarthCARE access example](https://catalog.maap.eo.esa.int/doc/examples/ESAMAAP_ecdataaccess.html)

## Retrieve a versioned Zenodo record

The King Sejong Station archive contains measurements of cloud condensation
nuclei, dry particle sizes and hygroscopic growth. Preview the collection by
its concept DOI to see the current version and each original file's size and
checksum. A concept DOI can resolve to a newer version on a later visit.

```bash
particula-data zenodo-preview 10.5281/zenodo.19103877
```

To recover the counter observations used in the published comparison, select
its **version DOI** and the exact filename. Particula checks the byte count and
Zenodo MD5 before publishing the file. The receipt retains the record title,
creators, license, version DOI, provider checksum and local SHA-256.

```bash
particula-data zenodo-download 10.5281/zenodo.22008294 data "KSJ CCN clean 20260731.csv"
particula-data verify "data/22008294/KSJ CCN clean 20260731.csv"
```

The counter file is 1,881,275 bytes. Its SHA-256 is
`b8e97cd9e9f1a8a15aa2fd48ea9237d53bfd3eaff945b178a72c6b31e17b5912`.
Pass additional filenames to the same download command to recover multiple
instruments from this version. The [source-to-figure guide](../../../scripts/antarctic_ccn/README.md)
retrieves all three CSVs and aligns them on common observation hours.
[Versioned study archive](https://doi.org/10.5281/zenodo.22008294)
