---
description: Retrieve a dated ESA WorldCover classification tile and use a separate Sentinel-2 vegetation composite to screen possible dust-source pixels in Arizona.
---

# Screen possible dust sources with ESA WorldCover

Where might exposed land supply dust west of Phoenix, Arizona? In a small area near Buckeye, the 2021 WorldCover map classifies 7,933 of 57,600 pixels as bare or sparsely vegetated. A separate Sentinel-2 vegetation screen retains 7,734 of those pixels. These counts describe candidate surfaces. Establishing emissions during a dust event also requires event-time winds, surface moisture and information about erodible material. [WorldCover 2021 v200](https://doi.org/10.5281/zenodo.7254221) · [ESA annual composites](https://esa-worldcover.org/en/data-access)

## Select and retain the 2021 classification

From the development checkout, run `python -m pip install -e ".[terrain]"` to read the GeoTIFFs. The 0.4.1 release predates the WorldCover reader. The map is available without an archive account. Specify the bounding box as west, south, east and north in decimal degrees. This box fits inside one three-degree tile. The archive also contains a 2020 map made with a different classification algorithm, so keep the observation year and algorithm version with the data. [WorldCover access and versions](https://esa-worldcover.org/en/data-access)

```python
from particula.data.sources import download_worldcover, search_worldcover, verify_download

bbox = (-112.60, 33.34, -112.58, 33.36)
tile, = search_worldcover(bbox, year=2021, version="v200")
print(tile.tile_id, tile.bounds, tile.size_bytes)
west, south, east, north = tile.bounds
assert west <= bbox[0] < bbox[2] <= east
assert south <= bbox[1] < bbox[3] <= north

digest = "8499d64226784344486b3255cf368f1d62f8e33bf2a99ba3e7d2b89f3b96a93d"
path = download_worldcover(tile, "data/worldcover", expected_sha256=digest)
assert verify_download(path)["sha256"] == digest
```

Tile `N33W114` runs from 114° W to 111° W and from 33° N to 36° N. The original map is 120,157,309 bytes. Keep it with its adjacent `.particula-provenance/` directory to verify the original bytes offline. For a larger domain, inspect all returned tiles and check their combined coverage of the requested area. [Original Arizona map tile](https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N33W114_Map.tif)

## Read native class codes and missing pixels

The map contains one unsigned-byte band on a geographic WGS 84 grid (EPSG:4326) with 12,000 pixels per degree. Code 0 means no data. The legend has eleven classes. This window contains tree cover (10), shrubland (20), grassland (30), cropland (40), built-up (50), bare or sparse vegetation (60) and permanent water bodies (80). The other mapped classes are snow and ice (70), herbaceous wetland (90), mangroves (95) and moss and lichen (100). Read the original integer values with their mask to keep these categories intact. [WorldCover product manual](https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/docs/WorldCover_PUM_V2.0.pdf)

```python
import numpy as np
import rasterio
from rasterio.windows import from_bounds

def read_box(dataset, band):
    window = from_bounds(*bbox, transform=dataset.transform)
    window = window.round_offsets().round_lengths()
    return dataset.read(band, window=window, masked=True), dataset.window_transform(window)

with rasterio.open(path) as src:
    assert src.crs.to_epsg() == 4326 and src.nodata == 0
    land, land_grid = read_box(src, 1)

codes, counts = np.unique(land.compressed(), return_counts=True)
print(dict(zip(codes.tolist(), counts.tolist())))
print("Unknown land-cover pixels:", land.size - land.count())
```

The window has 240 rows and 240 columns, all with a mapped class. Shrubland accounts for 20,839 pixels, tree cover for 13,895, and cropland for 11,113. Keep the unsigned-byte codes and the missing-pixel mask for a replay. If you display the map on a different grid, nearest-neighbor sampling retains class labels.

## Apply a separately dated vegetation screen

Use the 2021 annual median normalized difference vegetation index (NDVI) to screen for low greenness across the year. ESA distributes this product in one-degree tiles. The Arizona window lies within `N33W113`; its second band encodes the median, with the 90th and 10th percentiles in bands one and three. The example reads just the overlapping window from the public cloud-optimized GeoTIFF. [ESA Sentinel-2 composite bands](https://registry.opendata.aws/esa-worldcover-vito-composites/) · [Original 2021 NDVI tile](https://esa-worldcover-s2.s3.eu-central-1.amazonaws.com/ndvi/2021/N33/ESA_WorldCover_10m_2021_v200_N33W113_NDVI.tif)

```python
from hashlib import sha256

url = (
    "https://esa-worldcover-s2.s3.eu-central-1.amazonaws.com/ndvi/2021/N33/"
    "ESA_WorldCover_10m_2021_v200_N33W113_NDVI.tif"
)
with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(url) as src:
    assert src.crs.to_epsg() == 4326 and src.nodata == 255
    raw, vegetation_grid = read_box(src, 2)
    assert raw.shape == land.shape and vegetation_grid == land_grid
    median_ndvi = (raw.astype(float) * src.scales[1] + src.offsets[1]).round(3)

# Fingerprint the original median-band bytes in this window, including nodata.
assert sha256(raw.data.tobytes()).hexdigest() == (
    "30b5c23b360295dd93e0f46e1c3f93adaceff06c0c19304366805999f4676bb1"
)
candidate = (land == 60) & (median_ndvi <= 0.20)
print("Valid in both layers:", candidate.count())
print("Candidate pixels:", int(candidate.sum()))
```

The GeoTIFF specifies scale 0.008 and offset −1 for this NDVI band. The mask keeps an unknown value in either input out of the candidate count. All 57,600 pixels have data in both products here. The illustrative cutoff of 0.20 excludes 199 bare or sparsely vegetated pixels, leaving 7,734 for follow-up. An annual median can hide a short green-up or dry period. To assess a particular storm, use a vegetation observation dated close to the event and repeat the alignment and mask checks.

### Report the fraction of the landscape screened in

Choose the denominator to match the question. To report the fraction of the observed window that passes both criteria, divide the candidate count by the number of pixels valid in both layers. To report how many mapped bare pixels pass the vegetation screen, divide by the number of bare pixels with valid NDVI. Use the same joint mask for both calculations, particularly when comparing sites with different cloud or missing-data coverage.

```python
valid = ~(np.ma.getmaskarray(land) | np.ma.getmaskarray(median_ndvi))
bare = valid & (land.data == 60)
selected = bare & (median_ndvi.data <= 0.20)
for label, denominator in [("observed window", valid.sum()), ("bare pixels", bare.sum())]:
    if denominator:
        print(f"{label}: {selected.sum() / denominator:.1%}")
    else:
        print(f"{label}: no eligible pixels")
```

In Buckeye the screen retains 13.4% of the observed window (7,734 of 57,600 pixels) and 97.5% of its bare pixels (7,734 of 7,933). These are pixel fractions. If you need a physical land area across a wider latitude range, weight the geographic-grid pixels by their ground area before summing.

© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium. [Dataset citation and license](https://esa-worldcover.org/en/data-access)
