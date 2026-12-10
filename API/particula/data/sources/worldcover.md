# particula.data.sources.worldcover

*module*

Discover and replay original ESA WorldCover 2021 v200 Map tiles.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L1-L1)

## particula.data.sources.worldcover._BUCKET

*attribute* · *module attribute*

```python
_BUCKET = 'https://esa-worldcover.s3.eu-central-1.amazonaws.com'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L13-L13)

## particula.data.sources.worldcover._CITATION

*attribute* · *module attribute*

```python
_CITATION = 'Zanaga et al. (2022), ESA WorldCover 10 m 2021 v200'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L16-L16)

## particula.data.sources.worldcover._DOI

*attribute* · *module attribute*

```python
_DOI = 'https://doi.org/10.5281/zenodo.7254221'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L17-L17)

## particula.data.sources.worldcover._PREFIX

*attribute* · *module attribute*

```python
_PREFIX = 'v200/2021/map/ESA_WorldCover_10m_2021_v200_'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L14-L14)

## particula.data.sources.worldcover._TILE_ID

*attribute* · *module attribute*

```python
_TILE_ID = re.compile('([NS])([0-9]{2})([EW])([0-9]{3})')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L15-L15)

## particula.data.sources.worldcover.WorldCoverTile

*class* · *dataclass*

```python
class WorldCoverTile
```

Identify an original Map GeoTIFF for replay.

**Attributes**

- `tile_id` (`str`) — Southwest corner identifier, for example N33W114.
- `year` (`int`) — Land-cover observation year.
- `version` (`str`) — Archive algorithm version.
- `size_bytes` (`int`) — Exact size in the ESA public bucket, in bytes.
- `etag` (`str`) — Unquoted S3 entity tag identifying the listed object.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L43-L86)

### particula.data.sources.worldcover.WorldCoverTile.etag

*attribute* · *instance attribute*

```python
etag: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L59-L59)

### particula.data.sources.worldcover.WorldCoverTile.size_bytes

*attribute* · *instance attribute*

```python
size_bytes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L58-L58)

### particula.data.sources.worldcover.WorldCoverTile.tile_id

*attribute* · *instance attribute*

```python
tile_id: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L55-L55)

### particula.data.sources.worldcover.WorldCoverTile.version

*attribute* · *instance attribute*

```python
version: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L57-L57)

### particula.data.sources.worldcover.WorldCoverTile.year

*attribute* · *instance attribute*

```python
year: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L56-L56)

### particula.data.sources.worldcover.WorldCoverTile.bounds

*property*

```python
bounds: tuple[int, int, int, int]
```

Return west, south, east and north tile edges in WGS84 degrees.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L71-L73)

### particula.data.sources.worldcover.WorldCoverTile.filename

*property*

```python
filename: str
```

Return the original Map GeoTIFF filename.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L76-L81)

### particula.data.sources.worldcover.WorldCoverTile.url

*property*

```python
url: str
```

Return the public HTTPS address for this edition and layer.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L84-L86)

### particula.data.sources.worldcover.WorldCoverTile.__init__

*method*

```python
def __init__(tile_id: str, year: int, version: str, size_bytes: int, etag: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L0-L0)

### particula.data.sources.worldcover.WorldCoverTile.__post_init__

*method*

```python
def __post_init__() -> None
```

Check edition and object identity, including saved selections.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L61-L68)

## particula.data.sources.worldcover._edition

*function*

```python
def _edition(year: int, version: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L20-L22)

## particula.data.sources.worldcover._raster_metadata

*function*

```python
def _raster_metadata(dataset, tile: WorldCoverTile) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L141-L196)

## particula.data.sources.worldcover._tile_bounds

*function*

```python
def _tile_bounds(tile_id: str) -> tuple[int, int, int, int]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L25-L40)

## particula.data.sources.worldcover.download_worldcover

*function*

```python
def download_worldcover(tile: WorldCoverTile, directory: str | Path, *, expected_sha256: str | None = None) -> Path
```

Download an original classification GeoTIFF with its provenance receipt.

**Parameters**

- `tile` (`WorldCoverTile`) — Entry from a current search or a saved WorldCover selection.
- `directory` (`str | Path`) — Destination for the original archive filename.
- `expected_sha256` (`str | None`) (default: `None`) — Optional 64-digit hexadecimal SHA-256 from a previous receipt. A mismatch is rejected before replacing a local file.

**Returns**

- (`Path`) — Path to the original GeoTIFF, with native grid, mask and class codes.

**Raises**

- `ImportError` — Install the terrain extra for GeoTIFF validation.
- `ValueError` — Invalid digest, unexpected grid or edition metadata.
- `DownloadError` — The selected object changed or the transfer failed.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L199-L252)

## particula.data.sources.worldcover.search_worldcover

*function*

```python
def search_worldcover(bounding_box: Sequence[float], *, year: int = 2021, version: str = 'v200') -> list[WorldCoverTile]
```

List published Map tiles overlapping a WGS84 rectangle.

**Parameters**

- `bounding_box` (`Sequence[float]`) — West, south, east and north in degrees. Split regions crossing the antimeridian into two requests.
- `year` (`int`) (default: `2021`) — Observation year, currently 2021.
- `version` (`str`) (default: `'v200'`) — Classification algorithm edition, currently v200.

**Returns**

- (`list[WorldCoverTile]`) — Tiles sorted by identifier. Edge-only contact is excluded. An area
- (`list[WorldCoverTile]`) — without published tiles returns an empty list.

**Raises**

- `ValueError` — Invalid box, edition or object metadata.
- `DownloadError` — The public S3 listing is unavailable or incomplete.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L89-L138)
