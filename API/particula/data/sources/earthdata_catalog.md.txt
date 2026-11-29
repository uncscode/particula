# particula.data.sources.earthdata_catalog

*module*

Version-pinned NASA aerosol collections for the public CMR granule search.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata_catalog.py#L1-L1)

## particula.data.sources.earthdata_catalog.EarthdataAerosolProduct

*class* · *dataclass*

```python
class EarthdataAerosolProduct
```

One collection with its primary geometry, science target and sample.

The sample identifies one published granule and one of its data assets.
A multi-instrument collection can contain additional geometries or fields.
Use collection_id with search_earthdata for unambiguous discovery.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata_catalog.py#L9-L27)

### particula.data.sources.earthdata_catalog.EarthdataAerosolProduct.collection_id

*attribute* · *instance attribute*

```python
collection_id: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata_catalog.py#L20-L20)

### particula.data.sources.earthdata_catalog.EarthdataAerosolProduct.geometry

*attribute* · *instance attribute*

```python
geometry: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata_catalog.py#L22-L22)

### particula.data.sources.earthdata_catalog.EarthdataAerosolProduct.instrument

*attribute* · *instance attribute*

```python
instrument: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata_catalog.py#L21-L21)

### particula.data.sources.earthdata_catalog.EarthdataAerosolProduct.research_use

*attribute* · *instance attribute*

```python
research_use: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata_catalog.py#L24-L24)

### particula.data.sources.earthdata_catalog.EarthdataAerosolProduct.sample_asset

*attribute* · *instance attribute*

```python
sample_asset: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata_catalog.py#L27-L27)

### particula.data.sources.earthdata_catalog.EarthdataAerosolProduct.sample_granule

*attribute* · *instance attribute*

```python
sample_granule: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata_catalog.py#L25-L25)

### particula.data.sources.earthdata_catalog.EarthdataAerosolProduct.sample_start

*attribute* · *instance attribute*

```python
sample_start: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata_catalog.py#L26-L26)

### particula.data.sources.earthdata_catalog.EarthdataAerosolProduct.short_name

*attribute* · *instance attribute*

```python
short_name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata_catalog.py#L18-L18)

### particula.data.sources.earthdata_catalog.EarthdataAerosolProduct.target

*attribute* · *instance attribute*

```python
target: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata_catalog.py#L23-L23)

### particula.data.sources.earthdata_catalog.EarthdataAerosolProduct.version

*attribute* · *instance attribute*

```python
version: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata_catalog.py#L19-L19)

### particula.data.sources.earthdata_catalog.EarthdataAerosolProduct.__init__

*method*

```python
def __init__(short_name: str, version: str, collection_id: str, instrument: str, geometry: str, target: str, research_use: str, sample_granule: str, sample_start: str, sample_asset: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata_catalog.py#L0-L0)

## particula.data.sources.earthdata_catalog.aerosol_products

*function* · *cached*

```python
def aerosol_products() -> tuple[EarthdataAerosolProduct, ...]
```

List the version-pinned aerosol collections bundled with Particula.

**Returns**

- (`EarthdataAerosolProduct`) — Cached tuple of catalog entries in file order. Each entry supplies
- (`...`) — a collection ID for discovery and a sample granule ID for download.
- (`tuple[EarthdataAerosolProduct, ...]`) — Reading the catalog requires no credentials or network connection.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata_catalog.py#L30-L43)
