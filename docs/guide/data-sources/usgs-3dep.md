---
description: Find one-arc-second USGS terrain tiles, preserve a dated edition, and verify the ground-elevation reference for an aerosol study site.
---

# Collect USGS 3DEP terrain tiles

To locate an aerosol inlet or lidar profile relative to the ground, start with
the local bare-earth elevation and its vertical datum. This walkthrough retrieves
the one-arc-second tile covering Glendale, Arizona, from The National Map.
Both search and download are open. The base Particula installation provides the
archive commands. Raster inspection also uses the `terrain` extra, installable
from a development checkout with `python -m pip install -e ".[terrain]"`.
[USGS 3DEP product description](https://www.usgs.gov/3d-elevation-program/about-3dep-products-services)

## Preview the study domain

Enter minimum longitude, minimum latitude, maximum longitude and maximum
latitude in decimal degrees. The search returns metadata before any raster is
downloaded. Save the result to keep the edition-specific URLs for this run.

```bash
particula-data usgs-3dep-search --bbox -112.25 33.50 -112.15 33.58 --save glendale.json
```

The December 4, 2026 search returned tile `n34w113`, published June 1, 2026,
with a listed TIFF size of 52,069,616 bytes. A geographic tile name persists
across revisions. The ScienceBase source ID identifies the edition. A later
current search can select newer terrain. [Glendale edition record](https://www.sciencebase.gov/catalog/item/6a1e3b82b66b019f32f2b307)

## Retrieve and verify one edition

Supply the edition ID and a destination filename. The download saves the
original TIFF and its matching XML metadata. Keep both so a researcher opening
the raster later can recover the elevation units and reference surface.

```bash
particula-data usgs-3dep-download 6a1e3b82b66b019f32f2b307 data/terrain/USGS_1_n34w113_20260601.tif
particula-data verify data/terrain/USGS_1_n34w113_20260601.tif
particula-data verify data/terrain/USGS_1_n34w113_20260601.xml
```

For the June 1 edition, the TIFF receipt should report SHA-256
`681cec59d51535b9504554701b0b371953c63e251f6c5577e821292fa0e5a2b2`.
This is a locally verified reference for those bytes. If a new search returns a
different edition ID, save that edition separately. If downloaded bytes differ
from the recorded digest for the same edition, report the mismatch and retain
the verified original. [Dated GeoTIFF](https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1/TIFF/historical/n34w113/USGS_1_n34w113_20260601.tif)

In Python, the search records carry their original filenames and can be passed
directly to the download function. This also handles a domain that returns more
than one tile.

```python
from pathlib import Path
from particula.data.sources import download_usgs_3dep, search_usgs_3dep, verify_download

tiles = search_usgs_3dep(bbox=(-112.25, 33.50, -112.15, 33.58))
for tile in tiles:
    print(tile.tile_id, tile.source_id, tile.size_bytes)
    path = download_usgs_3dep(tile, Path("data/terrain") / tile.filename)
    print(verify_download(path)["sha256"])
```

## Collect tiles across an edge

A box spanning 112°W includes two tiles. Preview the filenames and sizes,
then download the archived editions from the saved selection. Use this form
to share a selection or resume a multi-tile study.

```bash
particula-data usgs-3dep-search --bbox -112.01 33.50 -111.99 33.58 --save edge.json
particula-data usgs-3dep-download --selection edge.json --directory data/edge
```

The download command prints the path of an `acquisition-*.json` manifest.
Keep it with the edition directories and their hidden receipt folders. Supply
that manifest to the same `--selection` option to check a moved collection
offline or retrieve the exact bytes in a fresh directory. Each member records
separate SHA-256 values for its raster and XML. A changed file fails verification.

In Python, pass the preview and its bounding box to
`save_usgs_3dep_selection(tiles, "edge.json", bbox=bounds)`, then call
`download_usgs_3dep_selection("edge.json", "data/edge")`. Both functions
are exported from `particula.data.sources`. The download returns the path to
the completed acquisition manifest.

The December 2026 preview listed `n34w112` and `n34w113`. Their original
footprints overlap at the seam. Keep both originals and account for that
overlap if you later mosaic the rasters or average terrain over an area.
[USGS seamless DEM specifications](https://pubs.usgs.gov/publication/tm11B9)

## Interpret a terrain height

Open the dated TIFF from the single-edition download. Inspect the references,
then sample the cell containing the site coordinate in the native horizontal
coordinate system. The sampler returns `None` for a masked cell.

```python
from pathlib import Path
from particula.data.sources.usgs_terrain import inspect_terrain, sample_terrain

raster = Path("data/terrain/USGS_1_n34w113_20260601.tif")
info = inspect_terrain(raster)
print(info["crs"], info["vertical_datum"], info["elevation_units"])
print(sample_terrain(raster, -112.20, 33.54))
```

At longitude −112.20°, latitude 33.54° in NAD83, the containing grid cell
in the June edition has elevation 346.16 m relative to NAVD88. The GeoTIFF
identifies the horizontal coordinate system and grid spacing. Its matching
XML identifies the vertical datum and elevation units. To calculate height
above ground, first express the instrument altitude in the same vertical datum
and units, then subtract the local terrain elevation. Use the raster's validity
mask at the sample location. A masked cell has unknown elevation, while a
valid zero means terrain at the datum surface. [Edition metadata](https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1/TIFF/historical/n34w113/USGS_1_n34w113_20260601.xml) · [USGS datum guidance](https://www.usgs.gov/faqs/what-projection-horizontal-datum-vertical-datum-and-resolution-a-usgs-digital-elevation-model)

For example, an inlet surveyed at 350.00 m NAVD88 at this coordinate would sit
3.84 m above the sampled terrain (350.00 − 346.16 m). This difference uses the
DEM cell as the ground reference. For a mast with a measured inlet height above
the local ground, retain that field measurement when comparing near-surface
observations.

### Compare a remote gate with the ground beneath it

For a slanting lidar or radar beam, convert the gate height to the terrain reference at the **gate location**. If the gate product reports height above the instrument, first add the instrument’s surveyed altitude in the DEM’s vertical datum. Then sample the terrain at the gate’s horizontal coordinates and subtract that elevation. A gate product already expressed as altitude in the same datum can go directly to the subtraction.

For example, take the illustrative 350.00 m NAVD88 instrument above and a gate 100 m vertically above it. Its altitude is 450 m NAVD88. If the ground beneath the remote gate is 370 m NAVD88, the gate is 80 m above local ground. Subtracting the Glendale instrument-site elevation instead would give 103.84 m. Here the 370 m terrain and gate height are illustrative; the 100 m is vertical separation, so slant range alone cannot supply it. Use this local height when judging whether a [radar gate and a surface observation](nexrad.md#project-a-station-wind-onto-a-radar-ray) sample comparable air.

### Diagnose an unavailable terrain height

Use the sampler’s outcome to decide whether you can calculate height above
ground for a particular site.

| Outcome | Interpretation and action |
| --- | --- |
| A finite elevation, including zero or a negative value | The cell contains valid terrain in metres relative to the identified datum. Use the signed value in the subtraction. |
| `None` | The containing cell is masked. Keep the derived height above ground missing for that location. |
| `ValueError` reporting coordinates outside the footprint | Check coordinate order and the native CRS, then use the tile that contains the site. |
| `ValueError` reporting inconsistent units or datum | Inspect `info["issues"]`, `info["elevation_units"]` and `info["vertical_datum"]`. Restore the matching edition XML if missing and reconcile any conflicting sources before sampling. |

For example, a cell at −12 m and an instrument at +3 m in the same vertical
datum yield 15 m above ground. Dropping elevations at or below zero would
discard that valid comparison.

Run the [Glendale terrain example](../../studies/examples/glendale_terrain.py)
to reproduce the site calculation and inspect the surrounding terrain.
