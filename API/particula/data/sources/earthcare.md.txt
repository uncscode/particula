# particula.data.sources.earthcare

*module*

Pair validated EarthCARE ATLID observations in ESA MAAP's STAC catalog.

See https://catalog.maap.eo.esa.int/doc/examples/ESAMAAP_ecdataaccess.html
for public discovery and EO Sign In access to the original HDF5 assets.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L1-L1)

## particula.data.sources.earthcare._CATALOG

*attribute* · *module attribute*

```python
_CATALOG = 'https://catalog.maap.eo.esa.int'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L20-L20)

## particula.data.sources.earthcare._COLLECTION

*attribute* · *module attribute*

```python
_COLLECTION = 'EarthCAREL2Validated_MAAP'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L21-L21)

## particula.data.sources.earthcare._EBD

*attribute* · *module attribute*

```python
_EBD = 'ATL_EBD_2A'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L26-L26)

## particula.data.sources.earthcare._ID

*attribute* · *module attribute*

```python
_ID = re.compile('ECA_EX([A-Z]{2})_(ATL_EBD_2A|ATL_TC__2A)_(\\d{8}T\\d{6}Z)_\\d{8}T\\d{6}Z_(\\d{5})([A-H])', re.ASCII)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L28-L32)

## particula.data.sources.earthcare._TC

*attribute* · *module attribute*

```python
_TC = 'ATL_TC__2A'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L27-L27)

## particula.data.sources.earthcare._TERMS

*attribute* · *module attribute*

```python
_TERMS = 'https://earth.esa.int/eogateway/documents/20142/1564626/Terms-and-Conditions-for-the-use-of-ESA-Data.pdf'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L22-L25)

## particula.data.sources.earthcare.EarthcareAsset

*class* · *dataclass*

```python
class EarthcareAsset
```

One original HDF5 product identified by its full ESA processing ID.

**Attributes**

- `product_id` (`str`) — ESA identifier including baseline, sensing and processing timestamps, orbit and frame.
- `size_bytes` (`int | None`) — Advertised file length, if supplied.
- `doi` (`str`) — ESA product DOI for citation.
- `checksum` (`str | None`) — Optional STAC file checksum in hexadecimal multihash form.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L35-L79)

### particula.data.sources.earthcare.EarthcareAsset.checksum

*attribute* · *class attribute* · *instance attribute*

```python
checksum: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L50-L50)

### particula.data.sources.earthcare.EarthcareAsset.doi

*attribute* · *instance attribute*

```python
doi: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L49-L49)

### particula.data.sources.earthcare.EarthcareAsset.product_id

*attribute* · *instance attribute*

```python
product_id: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L47-L47)

### particula.data.sources.earthcare.EarthcareAsset.size_bytes

*attribute* · *instance attribute*

```python
size_bytes: int | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L48-L48)

### particula.data.sources.earthcare.EarthcareAsset.filename

*property*

```python
filename: str
```

Return the provider's original HDF5 basename.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L66-L68)

### particula.data.sources.earthcare.EarthcareAsset.url

*property*

```python
url: str
```

Reconstruct the verified ESA data URL from the product ID.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L71-L79)

### particula.data.sources.earthcare.EarthcareAsset.__init__

*method*

```python
def __init__(product_id: str, size_bytes: int | None, doi: str, checksum: str | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L0-L0)

### particula.data.sources.earthcare.EarthcareAsset.__post_init__

*method*

```python
def __post_init__() -> None
```

Reject unsafe filenames, invalid lengths and unsupported digests.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L52-L63)

## particula.data.sources.earthcare.EarthcarePair

*class* · *dataclass*

```python
class EarthcarePair
```

Two matched ATLID products and their shared observation metadata.

**Attributes**

- `extinction` (`EarthcareAsset`) — Extinction, backscatter and depolarization product.
- `classification` (`EarthcareAsset`) — Target classification product.
- `orbit` (`int`) — Absolute orbit number.
- `frame` (`str`) — One orbital segment, A through H.
- `baseline` (`str`) — Common two-letter ESA processing baseline.
- `start` (`str`) — Frame sensing start in ISO UTC.
- `end` (`str`) — Frame sensing end in ISO UTC.
- `bbox` (`tuple[float, float, float, float]`) — Requested west, south, east and north bounds in degrees.
- `terms` (`str`) — ESA terms for reuse of the two products.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L82-L137)

### particula.data.sources.earthcare.EarthcarePair.baseline

*attribute* · *instance attribute*

```python
baseline: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L102-L102)

### particula.data.sources.earthcare.EarthcarePair.bbox

*attribute* · *instance attribute*

```python
bbox: tuple[float, float, float, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L105-L105)

### particula.data.sources.earthcare.EarthcarePair.classification

*attribute* · *instance attribute*

```python
classification: EarthcareAsset
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L99-L99)

### particula.data.sources.earthcare.EarthcarePair.end

*attribute* · *instance attribute*

```python
end: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L104-L104)

### particula.data.sources.earthcare.EarthcarePair.extinction

*attribute* · *instance attribute*

```python
extinction: EarthcareAsset
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L98-L98)

### particula.data.sources.earthcare.EarthcarePair.frame

*attribute* · *instance attribute*

```python
frame: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L101-L101)

### particula.data.sources.earthcare.EarthcarePair.orbit

*attribute* · *instance attribute*

```python
orbit: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L100-L100)

### particula.data.sources.earthcare.EarthcarePair.start

*attribute* · *instance attribute*

```python
start: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L103-L103)

### particula.data.sources.earthcare.EarthcarePair.terms

*attribute* · *class attribute* · *instance attribute*

```python
terms: str = _TERMS
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L106-L106)

### particula.data.sources.earthcare.EarthcarePair.__init__

*method*

```python
def __init__(extinction: EarthcareAsset, classification: EarthcareAsset, orbit: int, frame: str, baseline: str, start: str, end: str, bbox: tuple[float, float, float, float], terms: str = _TERMS) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L0-L0)

### particula.data.sources.earthcare.EarthcarePair.__post_init__

*method*

```python
def __post_init__() -> None
```

Check both product IDs against the selection, including replay.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L108-L126)

### particula.data.sources.earthcare.EarthcarePair.from_dict

*method* · *classmethod*

```python
def from_dict(record: dict) -> EarthcarePair
```

Restore a saved search result without repeating the catalog query.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L128-L137)

## particula.data.sources.earthcare._check_identity

*function*

```python
def _check_identity(handle, asset, *, check_size)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L269-L284)

## particula.data.sources.earthcare._hdf5

*function*

```python
def _hdf5()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L259-L266)

## particula.data.sources.earthcare._items

*function*

```python
def _items(first, stop, bounds)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L140-L166)

## particula.data.sources.earthcare._sensing_time

*function*

```python
def _sensing_time(instant: datetime) -> str
```

Keep MAAP's millisecond format unless finer precision is needed.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L169-L172)

## particula.data.sources.earthcare.download_earthcare

*function*

```python
def download_earthcare(pair: EarthcarePair, directory: str | Path) -> tuple[Path, Path]
```

Retrieve the two ESA originals with an EO Sign In MAAP access token.

**Parameters**

- `pair` (`EarthcarePair`) — Selected catalog pair, optionally restored from saved JSON.
- `directory` (`str | Path`) — Destination for original filenames and SHA-256 receipts.

**Returns**

- (`Path`) — Extinction and classification paths, in that order. Each verified
- (`Path`) — original has its own receipt, even if the second transfer fails.
- (`tuple[Path, Path]`) — One access token covers both transfers. Retry the pair if it expires.

**Raises**

- `ValueError` — The optional HDF5 reader is missing.
- `CredentialError` — Missing MAAP access token.
- `DownloadError` — Archive access, content, size or digest check failed.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L287-L343)

## particula.data.sources.earthcare.search_earthcare

*function*

```python
def search_earthcare(start: str | datetime, end: str | datetime, *, bbox: Sequence[float]) -> list[EarthcarePair]
```

Discover validated ATLID pairs intersecting a region and time interval.

**Parameters**

- `start` (`str | datetime`) — Inclusive timezone-aware instant or ISO timestamp.
- `end` (`str | datetime`) — Exclusive timezone-aware instant or ISO timestamp.
- `bbox` (`Sequence[float]`) — West, south, east, north in degrees. Split at the dateline.

**Returns**

- (`list[EarthcarePair]`) — Complete pairs ordered by sensing time, orbit, frame and baseline.
- (`list[EarthcarePair]`) — A single product or a baseline mismatch cannot form a pair. Catalog
- (`list[EarthcarePair]`) — footprints select frames. The reader filters individual profiles.

**Raises**

- `ValueError` — Invalid interval, bounds or inconsistent product metadata.
- `DownloadError` — Incomplete response or ambiguous processing revisions.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L175-L256)
