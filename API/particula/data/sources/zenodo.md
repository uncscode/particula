# particula.data.sources.zenodo

*module*

Recover original study files from the public Zenodo records API.

Use a concept DOI to discover versions and a numeric version record ID to
replay a study. File sizes and MD5 checksums come from the archive. Particula
computes SHA-256 during transfer for later offline verification.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L1-L1)

## particula.data.sources.zenodo._API

*attribute* · *module attribute*

```python
_API = 'https://zenodo.org/api/records'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L20-L20)

## particula.data.sources.zenodo._IDENTIFIER

*attribute* · *module attribute*

```python
_IDENTIFIER = re.compile('(?:(?:https://doi\\.org/|doi:)?10\\.5281/zenodo\\.)?([1-9][0-9]*)', re.IGNORECASE)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L21-L24)

## particula.data.sources.zenodo.ZenodoFile

*class* · *dataclass*

```python
class ZenodoFile
```

Describe an original file available in a published version.

**Attributes**

- `filename` (`str`) — Exact archive filename, including its extension and spaces.
- `size_bytes` (`int`) — Advertised length in bytes. An empty file has size zero.
- `checksum` (`str`) — Provider checksum as `md5:` followed by 32 hex digits.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L27-L39)

### particula.data.sources.zenodo.ZenodoFile.checksum

*attribute* · *instance attribute*

```python
checksum: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L39-L39)

### particula.data.sources.zenodo.ZenodoFile.filename

*attribute* · *instance attribute*

```python
filename: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L37-L37)

### particula.data.sources.zenodo.ZenodoFile.size_bytes

*attribute* · *instance attribute*

```python
size_bytes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L38-L38)

### particula.data.sources.zenodo.ZenodoFile.__init__

*method*

```python
def __init__(filename: str, size_bytes: int, checksum: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L0-L0)

## particula.data.sources.zenodo.ZenodoRecord

*class* · *dataclass*

```python
class ZenodoRecord
```

Identify one published dataset version and its downloadable files.

**Attributes**

- `record_id` (`str`) — Numeric ID of this version as a string. Use it for replay.
- `doi` (`str`) — DOI assigned to the version, suitable for citing the input.
- `concept_doi` (`str`) — DOI shared by the dataset's versions.
- `title` (`str`) — Dataset title supplied by the depositor.
- `creators` (`tuple[str, ...]`) — Creator names in the order listed in the record.
- `license` (`str | None`) — Archive license identifier, or None when absent.
- `files` (`tuple[ZenodoFile, ...]`) — Available files in archive order. May be empty.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L42-L62)

### particula.data.sources.zenodo.ZenodoRecord.concept_doi

*attribute* · *instance attribute*

```python
concept_doi: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L58-L58)

### particula.data.sources.zenodo.ZenodoRecord.creators

*attribute* · *instance attribute*

```python
creators: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L60-L60)

### particula.data.sources.zenodo.ZenodoRecord.doi

*attribute* · *instance attribute*

```python
doi: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L57-L57)

### particula.data.sources.zenodo.ZenodoRecord.files

*attribute* · *instance attribute*

```python
files: tuple[ZenodoFile, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L62-L62)

### particula.data.sources.zenodo.ZenodoRecord.license

*attribute* · *instance attribute*

```python
license: str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L61-L61)

### particula.data.sources.zenodo.ZenodoRecord.record_id

*attribute* · *instance attribute*

```python
record_id: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L56-L56)

### particula.data.sources.zenodo.ZenodoRecord.title

*attribute* · *instance attribute*

```python
title: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L59-L59)

### particula.data.sources.zenodo.ZenodoRecord.__init__

*method*

```python
def __init__(record_id: str, doi: str, concept_doi: str, title: str, creators: tuple[str, ...], license: str | None, files: tuple[ZenodoFile, ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L0-L0)

## particula.data.sources.zenodo._check_destination_names

*function*

```python
def _check_destination_names(directory: Path, filenames: Sequence[str], record: ZenodoRecord) -> None
```

Check exact archive names against the destination's filesystem rules.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L133-L171)

## particula.data.sources.zenodo._file

*function*

```python
def _file(entry: dict) -> ZenodoFile
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L72-L88)

## particula.data.sources.zenodo._record_id

*function*

```python
def _record_id(identifier: str | int) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L65-L69)

## particula.data.sources.zenodo.download_zenodo_files

*function*

```python
def download_zenodo_files(identifier: str | int, filenames: Sequence[str], directory: str | Path) -> list[Path]
```

Retrieve named files from one pinned Zenodo version into directory/ID.

**Parameters**

- `identifier` (`str | int`) — Numeric version ID or Zenodo version DOI. Use the record_id from preview_zenodo after discovering a concept DOI.
- `filenames` (`Sequence[str]`) — Nonempty sequence of distinct, exact archive filenames.
- `directory` (`str | Path`) — Destination root. Files retain their original names in a subdirectory named for the numeric version ID.

**Returns**

- (`list[Path]`) — Paths in the requested order. Each file has a SHA-256 receipt in
- (`list[Path]`) — the adjacent `.particula-provenance/` directory for verify_download.

**Raises**

- `ValueError` — The record is invalid, the identifier selects a concept,
or a filename is missing, repeated, unavailable or aliases
another filename on the destination filesystem.
- `DownloadError` — A request failed or the bytes differ from the
advertised size or MD5. Earlier verified files remain on disk
if a later transfer fails. Retry using the same version ID.
- `OSError` — A local file or receipt could not be written.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L174-L239)

## particula.data.sources.zenodo.preview_zenodo

*function*

```python
def preview_zenodo(identifier: str | int) -> ZenodoRecord
```

Resolve a record ID or Zenodo DOI and list files without downloading.

**Parameters**

- `identifier` (`str | int`) — Positive numeric record ID or Zenodo DOI of the form `10.5281/zenodo.N`. A DOI may include a `doi:` prefix or a `https://doi.org/` prefix. A concept DOI selects the current published version at the time of the request.

**Returns**

- (`ZenodoRecord`) — A version-specific record with attribution, license and file metadata.
- (`ZenodoRecord`) — Save its record_id and selected filenames for repeatable retrieval.

**Raises**

- `ValueError` — The identifier is invalid or the provider returned
inconsistent or incomplete record metadata.
- `DownloadError` — The archive request failed or yielded invalid JSON.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L91-L130)
