# particula.data.snapshot

*module*

Stage portable Parquet snapshots of selected raw or derived measurements.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/snapshot.py#L1-L1)

## particula.data.snapshot.open_snapshot

*function*

```python
def open_snapshot(root: Path, envelope: dict) -> Measurement
```

Validate a snapshot envelope and restore its public measurement type.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/snapshot.py#L110-L143)

## particula.data.snapshot.publish_directory

*function*

```python
def publish_directory(destination: Path, write: Callable[[Path], None], reopen: Callable[[Path], object]) -> None
```

Publish a directory or verify a matching existing product on retry.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/snapshot.py#L17-L62)

## particula.data.snapshot.save_measurement

*function*

```python
def save_measurement(product: Measurement, destination: str | PathLike[str], *, batch_scans: int = 65536) -> Measurement
```

Save scans, diagnostics and provenance together and reopen them lazily.

**Parameters**

- `product` (`Measurement`) — Imported or derived product, including any scan selection.
- `destination` (`str | PathLike[str]`) — Portable directory to publish once both tables succeed.
- `batch_scans` (`int`) (default: `65536`) — Maximum Parquet row group size, in observations.

**Returns**

- (`Measurement`) — Reopened measurement retaining the selected product's type and ID.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/snapshot.py#L65-L107)
