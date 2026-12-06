# particula.data.sources.pangaea

*module*

Retrieve PANGAEA tables and linked originals by explicit dataset DOI.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L1-L1)

## particula.data.sources.pangaea._DOI

*attribute* · *module attribute*

```python
_DOI = re.compile('(?:(?:https://(?:doi\\.org|doi\\.pangaea\\.de)/)|doi:)?10\\.1594/PANGAEA\\.([1-9][0-9]*)', re.IGNORECASE)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L14-L18)

## particula.data.sources.pangaea._ENDPOINT

*attribute* · *module attribute*

```python
_ENDPOINT = 'https://doi.pangaea.de/'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L19-L19)

## particula.data.sources.pangaea.PangaeaAsset

*class* · *dataclass*

```python
class PangaeaAsset
```

Identify an original table export or a file linked in a data matrix.

**Attributes**

- `filename` (`str`) — Provider filename including all extensions.
- `url` (`str`) — HTTPS address of the selected original.
- `size_bytes` (`int | None`) — Exact Content-Length for a named preview, when supplied.
- `md5` (`str | None`) — Hex digest from the provider's Content-MD5 header, if present.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L22-L36)

### particula.data.sources.pangaea.PangaeaAsset.filename

*attribute* · *instance attribute*

```python
filename: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L33-L33)

### particula.data.sources.pangaea.PangaeaAsset.md5

*attribute* · *class attribute* · *instance attribute*

```python
md5: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L36-L36)

### particula.data.sources.pangaea.PangaeaAsset.size_bytes

*attribute* · *class attribute* · *instance attribute*

```python
size_bytes: int | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L35-L35)

### particula.data.sources.pangaea.PangaeaAsset.url

*attribute* · *instance attribute*

```python
url: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L34-L34)

### particula.data.sources.pangaea.PangaeaAsset.__init__

*method*

```python
def __init__(filename: str, url: str, size_bytes: int | None = None, md5: str | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L0-L0)

## particula.data.sources.pangaea.PangaeaRecord

*class* · *dataclass*

```python
class PangaeaRecord
```

Describe one DOI without transferring its observations.

**Attributes**

- `doi` (`str`) — Canonical dataset DOI.
- `kind` (`str`) — One of series, table, file-inventory or unsupported.
- `citation` (`str`) — Dataset authors, year, title, publisher and persistent DOI.
- `license` (`str | None`) — License URI or provider label, when available.
- `access` (`str`) — Archive access condition, or unknown if omitted.
- `parent_doi` (`str | None`) — Publication series DOI when supplied by the child.
- `children` (`tuple[str, ...]`) — Dataset DOIs listed by a series, in archive order.
- `assets` (`tuple[PangaeaAsset, ...]`) — Table export and/or hosted originals available for selection.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L39-L61)

### particula.data.sources.pangaea.PangaeaRecord.access

*attribute* · *instance attribute*

```python
access: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L58-L58)

### particula.data.sources.pangaea.PangaeaRecord.assets

*attribute* · *instance attribute*

```python
assets: tuple[PangaeaAsset, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L61-L61)

### particula.data.sources.pangaea.PangaeaRecord.children

*attribute* · *instance attribute*

```python
children: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L60-L60)

### particula.data.sources.pangaea.PangaeaRecord.citation

*attribute* · *instance attribute*

```python
citation: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L56-L56)

### particula.data.sources.pangaea.PangaeaRecord.doi

*attribute* · *instance attribute*

```python
doi: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L54-L54)

### particula.data.sources.pangaea.PangaeaRecord.kind

*attribute* · *instance attribute*

```python
kind: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L55-L55)

### particula.data.sources.pangaea.PangaeaRecord.license

*attribute* · *instance attribute*

```python
license: str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L57-L57)

### particula.data.sources.pangaea.PangaeaRecord.parent_doi

*attribute* · *instance attribute*

```python
parent_doi: str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L59-L59)

### particula.data.sources.pangaea.PangaeaRecord.__init__

*method*

```python
def __init__(doi: str, kind: str, citation: str, license: str | None, access: str, parent_doi: str | None, children: tuple[str, ...], assets: tuple[PangaeaAsset, ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L0-L0)

## particula.data.sources.pangaea._MatrixLinks

*class*

```python
class _MatrixLinks(HTMLParser)
```

Bases: `HTMLParser`

Read only download anchors inside the published data matrix.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L81-L106)

### particula.data.sources.pangaea._MatrixLinks.assets

*attribute* · *instance attribute*

```python
assets: dict[str, PangaeaAsset] = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L87-L87)

### particula.data.sources.pangaea._MatrixLinks.in_matrix

*attribute* · *instance attribute*

```python
in_matrix = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L86-L86)

### particula.data.sources.pangaea._MatrixLinks.__init__

*method*

```python
def __init__() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L84-L87)

### particula.data.sources.pangaea._MatrixLinks.handle_endtag

*method*

```python
def handle_endtag(tag: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L104-L106)

### particula.data.sources.pangaea._MatrixLinks.handle_starttag

*method*

```python
def handle_starttag(tag: str, attrs: list[tuple[str, str | None]]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L89-L102)

## particula.data.sources.pangaea._assets

*function*

```python
def _assets(url: str, record: dict, kind: str) -> tuple[PangaeaAsset, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L150-L168)

## particula.data.sources.pangaea._citation

*function*

```python
def _citation(root: ET.Element, doi: str) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L123-L136)

## particula.data.sources.pangaea._doi

*function*

```python
def _doi(value: str) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L64-L68)

## particula.data.sources.pangaea._file_matrix

*function*

```python
def _file_matrix(root: ET.Element) -> bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L139-L147)

## particula.data.sources.pangaea._metadata

*function*

```python
def _metadata(url: str) -> ET.Element
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L109-L120)

## particula.data.sources.pangaea._name

*function*

```python
def _name(value: str) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L71-L78)

## particula.data.sources.pangaea._select

*function*

```python
def _select(assets: tuple[PangaeaAsset, ...], name: str | None) -> PangaeaAsset
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L171-L195)

## particula.data.sources.pangaea.download_pangaea

*function*

```python
def download_pangaea(doi: str, directory: str | Path, *, filename: str | None = None, expected_sha256: str | None = None) -> Path
```

Download one original and record its attribution and byte identity.

**Parameters**

- `doi` (`str`) — Explicit dataset or child DOI. Select a child before downloading data from a publication series.
- `directory` (`str | Path`) — Destination root. Each dataset uses its numeric ID as a subdirectory and retains the original filename.
- `filename` (`str | None`) (default: `None`) — Exact name from the preview. Optional for a plain table.
- `expected_sha256` (`str | None`) (default: `None`) — Optional SHA-256 from a trusted earlier download.

**Returns**

- (`Path`) — Path to the complete original with an adjacent verification receipt.

**Raises**

- `ValueError` — Invalid or ambiguous selection, DOI, metadata or digest.
- `DownloadError` — Access denied, transfer failure or digest mismatch.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L251-L311)

## particula.data.sources.pangaea.preview_pangaea

*function*

```python
def preview_pangaea(doi: str, *, filename: str | None = None) -> PangaeaRecord
```

Resolve a dataset DOI and list its children or downloadable originals.

**Parameters**

- `doi` (`str`) — PANGAEA DOI, optionally prefixed by doi: or a DOI resolver URL.
- `filename` (`str | None`) (default: `None`) — Optional exact original name. Request its headers to preview the advertised byte count and checksum without fetching the body.

**Returns**

- (`PangaeaRecord`) — Citation and access conditions plus exact selectable filenames.
- (`PangaeaRecord`) — A series lists child DOIs. A file inventory lists the table and
- (`PangaeaRecord`) — hosted download links published in its HTML data matrix.

**Raises**

- `ValueError` — Invalid DOI or inconsistent dataset metadata.
- `DownloadError` — The archive request failed or returned invalid XML.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L198-L248)
