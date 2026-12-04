# Collect USGS 3DEP terrain tiles for an aerosol study domain

A researcher should be able to preview the original one-arc-second elevation tiles intersecting a study box, retrieve a specific edition, and later verify the same terrain offline. Start with the Glendale, Arizona, tile as the acceptance case. Terrain elevation sets the reference for a site or flow grid. Clipping, mosaicking, reprojection, and conversion to height above ground are downstream operations. [Source issue #1803](https://github.com/uncscode/particula/issues/1803) · [Collection requirements #1802](https://github.com/uncscode/particula/issues/1802)

## Implementation and verification

The collection is implemented on the issue branch. The [source comparison](../docs/guide/data-sources/index.md) describes public and authenticated access. The [terrain walkthrough](../docs/guide/data-sources/usgs-3dep.md) documents the shipped Python and CLI interfaces, and the [sampled Glendale transect](../docs/studies/examples/glendale_terrain.py) includes the original edition record and its eleven derived values. The design and original acceptance procedure below record the scope of this implementation.

On December 4, 2026 UTC the CLI retrieved both dated TIFFs and their edition XMLs from a saved two-tile search. The Glendale TIFF and its current alias matched the issue reference. The neighboring October 27 TIFF hashed to `b6e1aa0cd97b659b25ca1bc41c5ea38fbeb507fd7f0ca89652814c44fb6e6a50`. The two originals occupy 105,121,736 bytes before XML and receipts. The [offline regressions](../particula/data/sources/tests/usgs_3dep_test.py) exercise masked elevations, checksum mismatch and preservation of earlier originals.

## What the live archive returned

Checked on 2026-12-04 while planning against Particula `75ad38fd16`. TNMAccess accepts a west, south, east, north box in decimal degrees. Use the exact dataset selector `National Elevation Dataset (NED) 1 arc-second Current` and `prodFormats=GeoTIFF`. Omitting `Current` returned five editions for the Glendale box. Even with the current selector, the returned download URL points into a **dated historical directory**. Save that URL verbatim for replay. [API documentation](https://tnmaccess.nationalmap.gov/api/v1/docs) · [Dataset registry](https://tnmaccess.nationalmap.gov/api/v1/datasets)

| Current search box | Tile | Edition | ScienceBase source ID | Preview bytes |
| --- | --- | --- | --- | ---: |
| Glendale, `-112.25,33.50,-112.15,33.58` | `n34w113` | 2026-06-01 | `6a1e3b82b66b019f32f2b307` | 52,069,616 |
| Across 112°W, `-112.01,33.50,-111.99,33.58` | `n34w113` | 2026-06-01 | `6a1e3b82b66b019f32f2b307` | 52,069,616 |
| Same edge box | `n34w112` | 2026-10-27 | `6ae2aaff1ba49b24c5984e2c` | 53,052,120 |

The dated Glendale TIFF, the USGS `current` alias, and the previously preserved Glendale study TIFF independently hashed to **`681cec59d51535b9504554701b0b371953c63e251f6c5577e821292fa0e5a2b2`**. The dated file is named `USGS_1_n34w113_20260601.tif`. The product response and ScienceBase item JSON contained no explicit file checksum. Record the SHA-256 as locally computed and keep any HTTP ETag in its own field. USGS identifies the product as public domain. Retain the edition citation and use constraints in the selection. [Glendale edition](https://www.sciencebase.gov/catalog/item/6a1e3b82b66b019f32f2b307) · [USGS collection](https://data.usgs.gov/datacatalog/data/USGS%3A35f9c4d4-b113-4c8d-8691-47c428c29a5b)

The Glendale GeoTIFF has 3,612 × 3,612 Float32 cells. Its GeoKeys identify NAD83 (EPSG:4269), with one arc-second spacing on both axes. The edition XML supplies NAVD88 and metres. At the illustrative NAD83 coordinate (−112.20°, 33.54°), the containing cell (zero-based row 1661, column 2885) holds **346.15744 m NAVD88**. This is a bare-earth cell value. The TIFF declares `-999999` as nodata and has zero samples equal to that value. The dated and current XML had identical bytes. USGS specifies overlap between adjacent tiles and documents regional differences in vertical datum. [Dated tile metadata](https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1/TIFF/historical/n34w113/USGS_1_n34w113_20260601.xml) · [USGS seamless DEM specifications](https://pubs.usgs.gov/publication/tm11B9) · [USGS datum guidance](https://www.usgs.gov/faqs/what-projection-horizontal-datum-vertical-datum-and-resolution-a-usgs-digital-elevation-model)

## Proposed Particula interface

Use the same three operations as the [DOE ARM](../docs/guide/data-model/arm.md) and [NASA Earthdata](../docs/guide/data-model/earthdata.md) integrations: discover files, download a selected file to a caller-supplied path, and verify its receipt offline. ESA EarthCARE is a separate collection whose proposal specifies ESA sign-in for science files. For USGS 3DEP, both discovery and original TIFF/XML downloads succeeded anonymously on 2026-12-04. Start the walkthrough at search. Neither a credential lookup nor an API token is needed. [EarthCARE issue #1806](https://github.com/uncscode/particula/issues/1806) · [TNMAccess](https://tnmaccess.nationalmap.gov/api/v1/docs)

The proposed public Python functions live in `particula.data.sources`. Search returns a list of typed tile records that can be inspected before transfer. Download accepts a record or its edition-specific ScienceBase source ID and returns the local TIFF path. It saves the corresponding metadata XML alongside the TIFF. A geographic tile key such as `n34w113` can identify several editions.

```python
from pathlib import Path
from particula.data.sources import download_usgs_3dep, search_usgs_3dep, verify_download

tiles = search_usgs_3dep(bbox=(-112.25, 33.50, -112.15, 33.58))
for tile in tiles:
    print(tile.tile_id, tile.source_id, tile.filename, tile.size_bytes)
    path = download_usgs_3dep(tile, Path("data/terrain") / tile.filename)
    receipt = verify_download(path)
```

The equivalent proposed terminal commands for the verified Glendale edition are:

```bash
particula-data usgs-3dep-search --bbox -112.25 33.50 -112.15 33.58
particula-data usgs-3dep-download 6a1e3b82b66b019f32f2b307 data/terrain/USGS_1_n34w113_20260601.tif
particula-data verify data/terrain/USGS_1_n34w113_20260601.tif
```

For a repeatable multi-tile run, the same search command accepts `--save selection.json`. Use `particula-data usgs-3dep-download --selection selection.json --directory data/terrain` for batch replay. Both download forms call the same single-edition transfer routine.

## Implementation sequence

1. **Discover and freeze the selection.** Add a provider module at `particula/data/sources/usgs_3dep.py` with `search_usgs_3dep(*, bbox, resolution_arcsec=1)`, exported alongside the existing archive functions. Use the existing `_http.json_response` for public requests. Validate four finite geographic bounds, positive spans, and the supported resolution. For a box crossing the antimeridian, explain how to submit two boxes. Page with `offset` and `max` until complete. Check TNM `errors` even for HTTP 200. Detect stalled or short/inconsistent pagination and report an incomplete preview. Deduplicate identical source IDs, retain both tiles across a seam, and surface conflicting editions for one tile. Sort the results by tile and edition so pagination order cannot change the saved selection.

   Save a versioned JSON selection with the exact selector, box, retrieval time, collection citation and terms, plus each tile's ID, provider source ID, publication and modification dates, geographic footprint, resolution, size if supplied, original filename, and original asset and metadata URLs. Distinguish unknown size from zero and report a partial total when needed. Acceptance is a zero-download preview of the three table rows above, including a **105,121,736-byte** total for the two-tile case. An empty search produces an empty selection.

2. **Download originals, preserve earlier editions, and replay.** Implement `download_usgs_3dep(tile_or_source_id, target)` and route the command forms above through `particula/data/sources/__main__.py`. Resolve a source ID to the exact edition and validate the returned identity before transfer. A search record already carries its edition URLs. For batch replay, iterate saved records and preserve their original filenames under source-ID/edition directories. Fetch the matching edition XML, validate its tile and edition, and retain its original bytes and hash. Some TNM metadata links lead to a listing or a legacy host. Prefer a tile-specific edition document, using the sibling XML convention only after validating the response. Record the actual URL and any missing metadata explicitly.

   Reuse `_http.download` and the digest-keyed receipts in `provenance.py`. Today the transport validates lengths and then calls `partial.replace(target)`. A receipt alone cannot protect earlier bytes. Add an opt-in pre-publication check for expected replay SHA-256 and any explicit provider checksum with a known algorithm. Validate TIFF format before publishing. For this provider, publish without clobbering an existing verified original, including two concurrent downloads into the same directory. A duplicate with the same digest can reuse the verified file. Report disagreement with expected and observed digests and the affected edition. Check cached bytes before reuse. On interrupted batches, verify completed members and resume missing ones. Mark completion only after all required assets verify.

   Store a portable acquisition manifest with relative paths, sizes, checksums and receipt references, so a later process can run existing `particula-data verify FILE` per asset and compare against the manifest. Replay the frozen selection by its exact edition URLs. A missing edition or changed digest is an explicit replay result. Refreshing a geographic search creates a new selection.

3. **Inspect terrain semantics.** Add a concrete GeoTIFF inspector with a lazy Rasterio dependency in a proposed `terrain` extra. Keep search and raw transfer usable with the existing base installation. Record which checks completed if raster inspection is unavailable. Retain horizontal CRS, affine transform, shape, stored spacing and units, pixel registration, elevation units, source of the vertical datum, and band nodata/mask flags. Use the original raster's mask when reading a window and preserve any external mask asset if the selected product requires one. Report missing or contradictory references explicitly. Qualify physical elevations only with known units and datum. The transform and a masked band read must reproduce the Glendale example and recognize a synthetic missing cell alongside valid zero and negative elevations.

4. **Document and qualify.** Add a walkthrough under `docs/guide/data-model/` linked from its index. Use the Glendale coordinate above to show how to go from the box and byte preview to an original tile, verified receipt, and terrain elevation for a site. Show the datum a researcher must reconcile with instrument altitude. Include a second search across the tile boundary and explain why the original footprints overlap. Keep full USGS rasters outside Git. Commit a small catalog excerpt with its request and capture date, a tiny georeferenced fixture with known values/mask, and reproducible retrieval instructions.

## Regression and live acceptance

| Evidence | Pass condition |
| --- | --- |
| Offline discovery | Mock responses cover the one-tile and two-tile boxes, repeated IDs across pages, conflicting editions, missing size, no results, invalid bounds and provider errors. Preview performs no raster transfers. |
| Offline acquisition and replay | Exercise both the public Python imports and CLI with credential lookup configured to fail if called. Download the same fixture by search record, by edition ID and by saved selection. Assert matching bytes and receipt identity across all three paths. A fresh process can verify a moved download directory. Corruption, truncated or incorrect content, receipt failure, checksum mismatch and a changing alias all preserve previously verified originals. Concurrent and interrupted attempts converge on the same complete manifest or report the differing asset. |
| Offline raster | A small fixture has known transform, CRS, vertical metadata, valid zero, negative height and a missing pixel. A second case exercises an explicit validity mask. Missing vertical metadata remains unknown. Compare containing-cell values and masks independently of the production reader. |
| Focused checks | Run `python -m pytest particula/data/sources/tests -Werror --no-cov` with terrain support installed, including existing archive transfer and receipt regressions. Check lightweight discovery without the extra. Run the example and `python scripts/check_docs_structure.py` when the guide lands. |
| Live acceptance | Record the UTC run date, Particula revision, exact queries, returned IDs, editions, sizes, XML, mask metadata and digests. Verify the frozen Glendale edition against the issue hash. Refresh the current selection separately and compare the current alias in a new location. Report any replacement with both hashes. Check the edge query returns both nominal tiles, allowing the editions and sizes to advance. |

### Repeat the archive check today

Run in a new scratch directory with curl, jq and sha256sum. The first two calls only list metadata. The downloads below compare the frozen edition and the mutable alias in separate files.

```bash
scratch=$(mktemp -d)
cd "$scratch" || exit 1
api=https://tnmaccess.nationalmap.gov/api/v1/products
dataset='National Elevation Dataset (NED) 1 arc-second Current'
for box in '-112.25,33.50,-112.15,33.58' '-112.01,33.50,-111.99,33.58'
do
    curl -fsSG "$api" --data-urlencode "datasets=$dataset" \
        --data-urlencode "bbox=$box" --data-urlencode 'prodFormats=GeoTIFF' \
        --data-urlencode 'outputFormat=JSON' --data-urlencode 'max=100' \
        -o "products-$box.json" || exit 1
    jq '{total, errors, items: [.items[] | {sourceId, title, sizeInBytes, downloadURL}]}' \
        "products-$box.json"
done
base=https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1/TIFF
edition="$base/historical/n34w113/USGS_1_n34w113_20260601"
curl -fsS "$edition.tif" -o USGS_1_n34w113_20260601.tif || exit 1
curl -fsS "$edition.xml" -o USGS_1_n34w113_20260601.xml || exit 1
curl -fsS "$base/current/n34w113/USGS_1_n34w113.tif" -o USGS_1_n34w113.tif || exit 1
sha256sum USGS_1_n34w113*.tif
expected=681cec59d51535b9504554701b0b371953c63e251f6c5577e821292fa0e5a2b2
printf '%s  %s\n' "$expected" USGS_1_n34w113_20260601.tif \
    "$expected" USGS_1_n34w113.tif | sha256sum --check
```
