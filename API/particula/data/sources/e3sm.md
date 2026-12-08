# particula.data.sources.e3sm

*module*

Stage and verify pinned E3SM atmosphere inputs before a model build.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/e3sm.py#L1-L1)

## particula.data.sources.e3sm._check_file

*function*

```python
def _check_file(target: Path, entry: dict) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/e3sm.py#L24-L27)

## particula.data.sources.e3sm.download_e3sm_inputs

*function*

```python
def download_e3sm_inputs(directory: str | Path) -> list[Path]
```

Retrieve missing originals from the public E3SM input archive.

**Parameters**

- `directory` (`str | Path`) — Destination inputdata root. Existing files must match the manifest. A retry reuses previously verified files.

**Returns**

- (`list[Path]`) — Paths of all 16 originals in manifest order. Newly downloaded files
- (`list[Path]`) — have adjacent Particula provenance receipts.

**Raises**

- `ValueError` — An existing file differs from the pinned content.
- `DownloadError` — A transfer failed or did not match its byte or hash pin.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/e3sm.py#L52-L96)

## particula.data.sources.e3sm.list_e3sm_inputs

*function*

```python
def list_e3sm_inputs() -> dict
```

Read the packaged CASS and SPA fixture manifest offline.

**Returns**

- (`dict`) — Collection metadata and the 16 original files in fixture order.
- (`dict`) — Each entry gives the inputdata-relative path, HTTPS source URL, role,
- (`dict`) — applicable configurations, byte count and SHA-256. The upstream
- (`dict`) — revision identifies the E3SM configuration that uses these inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/e3sm.py#L11-L21)

## particula.data.sources.e3sm.verify_e3sm_inputs

*function*

```python
def verify_e3sm_inputs(directory: str | Path) -> list[Path]
```

Rehash the complete cache against the packaged manifest offline.

**Parameters**

- `directory` (`str | Path`) — E3SM inputdata root containing the original atm/ tree. Caches staged by an existing model build can be checked directly.

**Returns**

- (`list[Path]`) — Paths of all verified originals in manifest order.

**Raises**

- `FileNotFoundError` — A required original is missing.
- `ValueError` — An original differs from the pinned SHA-256.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/e3sm.py#L30-L49)
