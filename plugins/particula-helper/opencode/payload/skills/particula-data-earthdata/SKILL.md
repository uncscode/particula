---
name: particula-data-earthdata
description: "Search the NASA CMR granule catalog by collection, time and region, download protected science files and interpret MODIS MAIAC aerosol optical depth."
---

# Use NASA Earthdata

Read `guide/data-model/earthdata.md` from the user's Particula docs for the tested MAIAC selection and QA code. Search CMR without credentials. Pin the collection concept ID or short name plus version string (e.g. `MCD19A2`, `061`). Give UTC bounds and a west, south, east, north box. The box selects intersecting tiles; a region-specific analysis also needs a pixel mask.

Use `particula-data earthdata-search` or iterate `search_earthdata` from `particula.data.sources`. Keep the returned science asset, including its collection and granule IDs. Pass it to `download_earthdata` to preserve the search selection. The CLI accepts `particula-data earthdata-download GRANULE_ID TARGET` for a single-asset granule. For multiple science files choose the intended asset from the search results. Protected retrieval uses the Earthdata account set up by `setup-data-sources`.

Run `particula-data verify TARGET`. MAIAC is HDF4 and carries multiple orbits per tile. Read packing and fill metadata, choose the orbit, decode the QA bit field, and apply the scale once. Compare dimensionless column optical depth at the product wavelength with vertically integrated model extinction.
