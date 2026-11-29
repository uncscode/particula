# particula.data.sources.earthdata

*module*

Discover NASA-hosted HTTPS science assets in the public CMR catalog.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L1-L1)

## particula.data.sources.earthdata._CMR

*attribute* · *module attribute*

```python
_CMR = 'https://cmr.earthdata.nasa.gov/search/granules.json'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L10-L10)

## particula.data.sources.earthdata.EarthdataFile

*class* · *dataclass*

```python
class EarthdataFile
```

A downloadable science asset with its CMR identifiers and UTC bounds.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L13-L25)

### particula.data.sources.earthdata.EarthdataFile.citation

*attribute* · *instance attribute*

```python
citation: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L24-L24)

### particula.data.sources.earthdata.EarthdataFile.collection_id

*attribute* · *instance attribute*

```python
collection_id: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L19-L19)

### particula.data.sources.earthdata.EarthdataFile.end

*attribute* · *instance attribute*

```python
end: str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L22-L22)

### particula.data.sources.earthdata.EarthdataFile.granule_id

*attribute* · *instance attribute*

```python
granule_id: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L18-L18)

### particula.data.sources.earthdata.EarthdataFile.query

*attribute* · *instance attribute*

```python
query: dict[str, str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L25-L25)

### particula.data.sources.earthdata.EarthdataFile.start

*attribute* · *instance attribute*

```python
start: str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L21-L21)

### particula.data.sources.earthdata.EarthdataFile.title

*attribute* · *instance attribute*

```python
title: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L20-L20)

### particula.data.sources.earthdata.EarthdataFile.url

*attribute* · *instance attribute*

```python
url: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L17-L17)

### particula.data.sources.earthdata.EarthdataFile.version

*attribute* · *instance attribute*

```python
version: str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L23-L23)

### particula.data.sources.earthdata.EarthdataFile.__init__

*method*

```python
def __init__(url: str, granule_id: str, collection_id: str, title: str, start: str | None, end: str | None, version: str | None, citation: str, query: dict[str, str]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L0-L0)

## particula.data.sources.earthdata._assets

*function*

```python
def _assets(entry: dict, params: dict[str, str]) -> Iterator[EarthdataFile]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L28-L58)

## particula.data.sources.earthdata._pages

*function*

```python
def _pages(params: dict, page_size: int) -> Iterator[dict]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L61-L77)

## particula.data.sources.earthdata.granule_file

*function*

```python
def granule_file(granule_id: str) -> EarthdataFile
```

Resolve a single-asset CMR granule for download by ID.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L120-L131)

## particula.data.sources.earthdata.search_earthdata

*function*

```python
def search_earthdata(collection_id: str | None = None, short_name: str | None = None, version: str | None = None, start: str, end: str, bounding_box: Sequence[float] | None = None, page_size: int = 100) -> Iterator[EarthdataFile]
```

Yield science files for a collection, UTC interval and optional region.

Supply a version-specific collection concept ID, or a short name and
version string (preserve leading zeros). Coordinates are west, south,
east, north in degrees. Pagination continues as results are consumed.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L80-L117)
