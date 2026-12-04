# particula.data.sources.usgs_3dep

*module*

Public USGS one-arc-second DEM discovery and original-file acquisition.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L1-L1)

## particula.data.sources.usgs_3dep.DATASET

*attribute* · *module attribute*

```python
DATASET = 'National Elevation Dataset (NED) 1 arc-second Current'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L12-L12)

## particula.data.sources.usgs_3dep.PRODUCTS

*attribute* · *module attribute*

```python
PRODUCTS = 'https://tnmaccess.nationalmap.gov/api/v1/products'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L13-L13)

## particula.data.sources.usgs_3dep.SCIENCEBASE

*attribute* · *module attribute*

```python
SCIENCEBASE = 'https://www.sciencebase.gov/catalog/item/'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L14-L14)

## particula.data.sources.usgs_3dep.TERMS

*attribute* · *module attribute*

```python
TERMS = 'USGS 3DEP public domain'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L15-L15)

## particula.data.sources.usgs_3dep._NAME

*attribute* · *module attribute*

```python
_NAME = re.compile('USGS_1_([ns]\\d{2}[ew]\\d{3})_(\\d{8})\\.tif', re.IGNORECASE)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L16-L16)

## particula.data.sources.usgs_3dep.TerrainTile

*class* · *dataclass*

```python
class TerrainTile
```

One dated USGS GeoTIFF with bounds in degrees and size in bytes.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L42-L99)

### particula.data.sources.usgs_3dep.TerrainTile.bounds

*attribute* · *instance attribute*

```python
bounds: tuple[float, float, float, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L50-L50)

### particula.data.sources.usgs_3dep.TerrainTile.checksum

*attribute* · *class attribute* · *instance attribute*

```python
checksum: dict | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L55-L55)

### particula.data.sources.usgs_3dep.TerrainTile.citation

*attribute* · *instance attribute*

```python
citation: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L52-L52)

### particula.data.sources.usgs_3dep.TerrainTile.download_url

*attribute* · *instance attribute*

```python
download_url: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L47-L47)

### particula.data.sources.usgs_3dep.TerrainTile.mask_url

*attribute* · *class attribute* · *instance attribute*

```python
mask_url: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L54-L54)

### particula.data.sources.usgs_3dep.TerrainTile.modified

*attribute* · *instance attribute*

```python
modified: str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L49-L49)

### particula.data.sources.usgs_3dep.TerrainTile.publication_date

*attribute* · *instance attribute*

```python
publication_date: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L48-L48)

### particula.data.sources.usgs_3dep.TerrainTile.resolution_arcsec

*attribute* · *class attribute* · *instance attribute*

```python
resolution_arcsec: int = 1
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L56-L56)

### particula.data.sources.usgs_3dep.TerrainTile.size_bytes

*attribute* · *instance attribute*

```python
size_bytes: int | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L51-L51)

### particula.data.sources.usgs_3dep.TerrainTile.source_id

*attribute* · *instance attribute*

```python
source_id: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L46-L46)

### particula.data.sources.usgs_3dep.TerrainTile.vendor_metadata_url

*attribute* · *class attribute* · *instance attribute*

```python
vendor_metadata_url: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L53-L53)

### particula.data.sources.usgs_3dep.TerrainTile.edition

*property*

```python
edition: str
```

Provider edition date encoded in the original filename.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L92-L94)

### particula.data.sources.usgs_3dep.TerrainTile.filename

*property*

```python
filename: str
```

Original provider filename.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L82-L84)

### particula.data.sources.usgs_3dep.TerrainTile.metadata_url

*property*

```python
metadata_url: str
```

Edition-specific XML in USGS's staged-products archive.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L97-L99)

### particula.data.sources.usgs_3dep.TerrainTile.tile_id

*property*

```python
tile_id: str
```

Geographic tile key, shared by editions.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L87-L89)

### particula.data.sources.usgs_3dep.TerrainTile.__init__

*method*

```python
def __init__(source_id: str, download_url: str, publication_date: str, modified: str | None, bounds: tuple[float, float, float, float], size_bytes: int | None, citation: str, vendor_metadata_url: str | None = None, mask_url: str | None = None, checksum: dict | None = None, resolution_arcsec: int = 1) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L0-L0)

### particula.data.sources.usgs_3dep.TerrainTile.__post_init__

*method*

```python
def __post_init__()
```

Check edition identity before consuming catalog or saved JSON.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L58-L79)

## particula.data.sources.usgs_3dep._bounds

*function*

```python
def _bounds(box, *, footprint=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L19-L33)

## particula.data.sources.usgs_3dep._pages

*function*

```python
def _pages(params)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L165-L186)

## particula.data.sources.usgs_3dep._resolve

*function*

```python
def _resolve(source_id)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L189-L221)

## particula.data.sources.usgs_3dep._source_id

*function*

```python
def _source_id(value)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L36-L39)

## particula.data.sources.usgs_3dep._tile

*function*

```python
def _tile(item)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L102-L131)

## particula.data.sources.usgs_3dep.download_usgs_3dep

*function*

```python
def download_usgs_3dep(tile: TerrainTile | str, target: str | Path) -> Path
```

Download a dated tile and companion metadata and return its TIFF path.

Pass a search result or ScienceBase edition ID and a local TIFF filename.
Existing originals are verified before reuse. The public USGS archive
requires no credentials.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L224-L234)

## particula.data.sources.usgs_3dep.search_usgs_3dep

*function*

```python
def search_usgs_3dep(bbox, resolution_arcsec: int = 1) -> list[TerrainTile]
```

Preview current tiles for west, south, east, north in decimal degrees.

No credentials or file transfers are needed. Each record identifies a
dated edition. Provider-reported sizes may be unknown.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L134-L162)
