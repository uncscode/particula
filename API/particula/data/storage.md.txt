# particula.data.storage

*module*

Collect reader batches in memory or publish a complete Parquet dataset.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/storage.py#L1-L1)

## particula.data.storage._open_import

*function*

```python
def _open_import(root: Path, manifest: dict) -> Measurement
```

Validate and reopen the complete raw import at the given path.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/storage.py#L80-L110)

## particula.data.storage._sync

*function*

```python
def _sync(path: Path) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/storage.py#L113-L120)

## particula.data.storage.import_to_parquet

*function*

```python
def import_to_parquet(source: str | os.PathLike[str], destination: str | os.PathLike[str], *, profile: ProfileSource, reader_factory: Callable[..., BatchReader] = MeasurementReader, **limits: int) -> Measurement
```

Write bounded Parquet parts and atomically publish a completed import.

**Parameters**

- `source` (`str | os.PathLike[str]`) — Path to a delimited instrument export.
- `destination` (`str | os.PathLike[str]`) — Directory to publish after all parts have been written.
- `profile` (`ProfileSource`) — Built-in ID, mapping, or path to a JSON or YAML profile.
- `reader_factory` (`Callable[..., BatchReader]`) (default: `MeasurementReader`) — Trusted strategy constructing a new batch reader.
- `**limits` (`int`) (default: `{}`) — Optional MeasurementReader chunk, record and batch limits.

**Returns**

- (`Measurement`) — Disk-backed measurement with lazy scans and source diagnostics.
- (`Measurement`) — An existing raw import is reused when the source digest, profile
- (`Measurement`) — digest and parser version match.

**Raises**

- `FileExistsError` — The destination holds a saved snapshot, an incomplete
import or a different dataset.
- `ProfileError` — The profile or source violates the input rules.
- `ValueError` — A reader limit is invalid or the source changes during
import.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/storage.py#L123-L203)

## particula.data.storage.open_measurement

*function*

```python
def open_measurement(destination: str | os.PathLike[str]) -> Measurement
```

Open a completed Parquet measurement for lazy analysis.

**Parameters**

- `destination` (`str | os.PathLike[str]`) — Dataset directory created by import_to_parquet or save_measurement.

**Returns**

- (`Measurement`) — Measurement with lazy scans and diagnostics, validated profile units
- (`Measurement`) — and coordinates from the stored manifest.

**Raises**

- `OSError` — The manifest cannot be opened or read.
- `ValueError` — The format, profile or grid digests, part inventory, or
scan layout fails validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/storage.py#L55-L77)

## particula.data.storage.read_measurement

*function*

```python
def read_measurement(source: str | os.PathLike[str], *, profile: ProfileSource, reader_factory: Callable[..., BatchReader] = MeasurementReader, **limits: int) -> Measurement
```

Read a single instrument export into memory.

**Parameters**

- `source` (`str | os.PathLike[str]`) — Path to the delimited export.
- `profile` (`ProfileSource`) — Built-in ID, mapping, or path to a JSON or YAML profile.
- `reader_factory` (`Callable[..., BatchReader]`) (default: `MeasurementReader`) — Trusted strategy constructing a new batch reader.
- `**limits` (`int`) (default: `{}`) — Optional MeasurementReader chunk, record and batch limits.

**Returns**

- (`Measurement`) — Measurement selected from the profile's quantities and coordinate
- (`Measurement`) — basis. Scans use the declared output units and include UTC timestamps.

**Raises**

- `ProfileError` — The profile or source violates the input rules.
- `ValueError` — A reader limit is invalid or the source changes during
import.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/storage.py#L22-L52)
