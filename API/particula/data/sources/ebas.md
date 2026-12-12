# particula.data.sources.ebas

*module*

Discover and retrieve archived ACTRIS/EBAS mobility-size distributions.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L1-L1)

## particula.data.sources.ebas._API

*attribute* · *module attribute*

```python
_API = 'https://prod-actris-md.nilu.no/api/metadata/search'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L11-L11)

## particula.data.sources.ebas._COMPONENT_KEY

*attribute* · *module attribute*

```python
_COMPONENT_KEY = 'variables.extra_metadata.insitu.ebas_component_name'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L14-L14)

## particula.data.sources.ebas._FILES

*attribute* · *module attribute*

```python
_FILES = 'https://thredds.nilu.no/thredds/fileServer/ebas_doi'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L12-L12)

## particula.data.sources.ebas._PAGE_SIZE

*attribute* · *module attribute*

```python
_PAGE_SIZE = 50
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L13-L13)

## particula.data.sources.ebas.EbasRecord

*class* · *dataclass*

```python
class EbasRecord
```

A DOI-addressed original from the ACTRIS metadata catalog.

**Attributes**

- `doi` (`str`) — HTTPS DOI of a specific EBAS dataset.
- `facility` (`str`) — ACTRIS facility identifier.
- `instrument` (`str`) — Selected mobility instrument name.
- `start` (`str`) — Catalog coverage start in UTC, in ISO format.
- `end` (`str`) — Catalog coverage end in UTC, in ISO format.
- `revision` (`str`) — Catalog content revision timestamp.
- `size_bytes` (`int | None`) — Original NetCDF file size when advertised.
- `citation` (`str`) — Provider's suggested dataset attribution.
- `license` (`str`) — Catalog reuse license.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L17-L65)

### particula.data.sources.ebas.EbasRecord.citation

*attribute* · *instance attribute*

```python
citation: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L40-L40)

### particula.data.sources.ebas.EbasRecord.doi

*attribute* · *instance attribute*

```python
doi: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L33-L33)

### particula.data.sources.ebas.EbasRecord.end

*attribute* · *instance attribute*

```python
end: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L37-L37)

### particula.data.sources.ebas.EbasRecord.facility

*attribute* · *instance attribute*

```python
facility: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L34-L34)

### particula.data.sources.ebas.EbasRecord.instrument

*attribute* · *instance attribute*

```python
instrument: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L35-L35)

### particula.data.sources.ebas.EbasRecord.license

*attribute* · *instance attribute*

```python
license: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L41-L41)

### particula.data.sources.ebas.EbasRecord.revision

*attribute* · *instance attribute*

```python
revision: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L38-L38)

### particula.data.sources.ebas.EbasRecord.size_bytes

*attribute* · *instance attribute*

```python
size_bytes: int | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L39-L39)

### particula.data.sources.ebas.EbasRecord.start

*attribute* · *instance attribute*

```python
start: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L36-L36)

### particula.data.sources.ebas.EbasRecord.filename

*property*

```python
filename: str
```

Return the provider's original NetCDF filename.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L57-L59)

### particula.data.sources.ebas.EbasRecord.url

*property*

```python
url: str
```

Return the public NILU THREDDS file URL for this DOI.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L62-L65)

### particula.data.sources.ebas.EbasRecord.__init__

*method*

```python
def __init__(doi: str, facility: str, instrument: str, start: str, end: str, revision: str, size_bytes: int | None, citation: str, license: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L0-L0)

### particula.data.sources.ebas.EbasRecord.__post_init__

*method*

```python
def __post_init__() -> None
```

Validate archive identity before using a saved selection.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L43-L54)

## particula.data.sources.ebas._record

*function*

```python
def _record(item, facility, instrument, first, stop)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L68-L110)

## particula.data.sources.ebas.download_ebas

*function*

```python
def download_ebas(record: EbasRecord, directory: str | Path, *, expected_sha256: str | None = None) -> Path
```

Download the original NetCDF and check its DOI, Level 2 and instrument.

**Parameters**

- `record` (`EbasRecord`) — ACTRIS record returned by search_ebas or saved for replay.
- `directory` (`str | Path`) — Destination directory for the original EBAS filename.
- `expected_sha256` (`str | None`) (default: `None`) — Optional 64-character digest from a prior retrieval.

**Returns**

- (`Path`) — Verified local file with an adjacent provenance receipt containing
- (`Path`) — its catalog revision, attribution, native file version and SHA-256.

**Raises**

- `ValueError` — Invalid digest, reader unavailable or wrong science file.
- `DownloadError` — Transfer or checksum validation failed.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L188-L246)

## particula.data.sources.ebas.search_ebas

*function*

```python
def search_ebas(start: str | datetime, end: str | datetime, *, facility: str = '9cxe', instrument: str = 'NILU_DMPSmodel2_BIR') -> list[EbasRecord]
```

Discover archived mobility-size files overlapping a half-open interval.

**Parameters**

- `start` (`str | datetime`) — Inclusive timezone-aware start instant.
- `end` (`str | datetime`) — Exclusive timezone-aware end instant.
- `facility` (`str`) (default: `'9cxe'`) — ACTRIS facility code. The qualified pilot is Birkenes II.
- `instrument` (`str`) (default: `'NILU_DMPSmodel2_BIR'`) — Exact EBAS mobility instrument name at the chosen facility.

**Returns**

- (`list[EbasRecord]`) — DOI-sorted records with public original assets and overlapping
- (`list[EbasRecord]`) — instrument coverage. An empty list means no matching catalog records.
- (`list[EbasRecord]`) — The downloader verifies Level 2 and the instrument against the file.

**Raises**

- `ValueError` — Invalid interval, facility or instrument.
- `DownloadError` — Incomplete catalog response or pagination failure.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L113-L185)
