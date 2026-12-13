---
description: Find paired ESA EarthCARE ATLID extinction and target classification profiles, verify their coordinates, and select a region along the satellite track.
---

# Match EarthCARE extinction to ATLID target classes

Does a peak in particle extinction occur in an aerosol layer or a cloud? EarthCARE’s atmospheric lidar (ATLID) reports extinction at 355 nm in A-EBD (`ATL_EBD_2A`) and assigns target classes in A-TC (`ATL_TC__2A`). Compare cells at the same time, location, height and horizontal resolution. The classification draws on the optical retrieval, so it cannot independently validate the aerosol type. [Irbah et al., ATLID target classification](https://amt.copernicus.org/articles/16/2795/2023/)

## Find the two original products

From a checkout containing the EarthCARE reader, install the HDF5 and desktop credential extras with `python -m pip install -e ".[earthcare,auth]"`. Catalog discovery alone uses the base installation. Save the public search result to pin both ESA IDs before downloading.

```sh
particula-data earthcare-search 2025-10-30T21:30:00Z 2025-10-30T21:41:00Z --bbox -110 36 -100 46 > pairs.json
```

The search window selects a frame crossing the western United States. The public catalog returned orbit 8090, frame D, baseline BB, covering 21:29:56–21:41:43 UTC on October 30, 2025. The two HDF5 files total 81,164,587 bytes. Pairing requires matching sensing intervals, orbit, frame and baseline. A frame missing either product drops out of the list. [Extinction record](https://catalog.maap.eo.esa.int/catalogue/collections/EarthCAREL2Validated_MAAP/items/ECA_EXBB_ATL_EBD_2A_20251030T212956Z_20251030T231535Z_08090D) · [Classification record](https://catalog.maap.eo.esa.int/catalogue/collections/EarthCAREL2Validated_MAAP/items/ECA_EXBB_ATL_TC__2A_20251030T212956Z_20251030T231535Z_08090D)

## Retrieve and verify the pair

Sign in with an authorized ESA EO Sign In account. Follow ESA’s instructions to exchange your offline token for a short-lived MAAP `access_token`. Enter that access token at the hidden login prompt or supply it through `PARTICULA_EARTHCARE_TOKEN` in a batch job. Repeat the exchange when the access token expires. [ESA MAAP access walkthrough](https://catalog.maap.eo.esa.int/doc/examples/ESAMAAP_ecdataaccess.html) · [Credential storage](../data-model/measurements.md#authenticate-once-and-download-archive-files)

Select the pair by its full extinction product ID. The download command prints both local paths.

```sh
particula-data login earthcare
particula-data earthcare-download pairs.json ECA_EXBB_ATL_EBD_2A_20251030T212956Z_20251030T231535Z_08090D originals
```

The public catalog check confirmed the pair and file sizes. The reader checks below have run on synthetic HDF5 fixtures. Validation against the protected orbit 8090 science arrays is pending.

Keep the originals with their adjacent `.particula-provenance/` directory. The following check restores the saved selection, checks both local SHA-256 receipts, and verifies alignment across the entire frame before selecting profile centers inside the requested bounds. The time window selects frames. The geographic bounds select individual profiles within a frame.

```python
import json
from pathlib import Path

import numpy as np
from particula.data import sources

records = json.loads(Path("pairs.json").read_text(encoding="utf-8"))
pair, = (
    sources.EarthcarePair.from_dict(record)
    for record in records
    if (record["orbit"], record["frame"], record["baseline"]) == (8090, "D", "BB")
)
root = Path("originals")
for asset in (pair.extinction, pair.classification):
    receipt = sources.verify_download(root / asset.filename)
    assert receipt["product_id"] == asset.product_id
    print(asset.filename, receipt["sha256"])

profiles = sources.read_earthcare_profiles(pair, root, resolution="high")
assert profiles.indices.size > 0
assert profiles.extinction.shape == profiles.classification.shape == profiles.height.shape
assert np.all((-110 <= profiles.longitude) & (profiles.longitude <= -100))
assert np.all((36 <= profiles.latitude) & (profiles.latitude <= 46))
print(profiles.indices.size, profiles.time_units, profiles.resolution)
print(profiles.extinction_flags.keys(), profiles.classification_flags.keys())
```

## Locate extinction peaks along the track

The native grid gives a height for each cell. For each profile with a positive retrieval, find the largest finite extinction and inspect its target code. This gives a screening table for locating cloud and aerosol features. This screen applies no quality threshold. Check the quality fields of both products before interpreting any peak. Choose `medium` or `low` in the same reader call to repeat the comparison with the corresponding smoothed fields in both products.

```python
for row, source_index in enumerate(profiles.indices):
    extinction = profiles.extinction[row]
    if not np.any(extinction > 0):
        continue
    level = np.nanargmax(extinction)
    print(
        source_index, profiles.time[row], profiles.latitude[row],
        profiles.longitude[row], profiles.height[row, level],
        extinction[level], profiles.classification[row, level],
    )
```

The final three columns give native height in metres, extinction in m⁻¹ and the coincident target code. Codes 1–3 indicate cloud, while codes 10–15 identify tropospheric aerosol classes such as dust (10) and smoke (13). Profiles retain their original vertical order. [ATLID target code legend](https://github.com/TROPOS-RSD/earthcarekit/blob/main/earthcarekit/colormap/atl_tc.py)

Negative target codes distinguish missing data (−3), surface (−2) and attenuation (−1). These bins and fill values yield NaN extinction. A fully attenuated return leaves the aerosol burden below it unknown. To describe height above ground, subtract local surface elevation in the same vertical reference.

Retain both product IDs and cite each product DOI alongside the resolution and region. [A-EBD](https://doi.org/10.57780/eca-e7e0502) · [A-TC](https://doi.org/10.57780/eca-bb53b79) · [ESA Earth Observation terms](https://earth.esa.int/eogateway/documents/20142/1564626/Terms-and-Conditions-for-the-use-of-ESA-Data.pdf)
