# particula.data.sources.provenance

*module*

Offline receipts for original archive files, keyed by their SHA-256.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/provenance.py#L1-L1)

## particula.data.sources.provenance._arm_file_metadata

*function*

```python
def _arm_file_metadata(partial: Path) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/provenance.py#L23-L37)

## particula.data.sources.provenance._receipt_path

*function*

```python
def _receipt_path(target: Path, digest: str) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/provenance.py#L14-L20)

## particula.data.sources.provenance._record

*function*

```python
def _record(target: Path, partial: Path, digest: str, size: int, source: dict) -> None
```

Publish the receipt before its matching bytes become visible.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/provenance.py#L40-L70)

## particula.data.sources.provenance.verify_download

*function*

```python
def verify_download(target: str | Path) -> dict
```

Hash a local file and return its matching receipt, or raise ValueError.

Copy the adjacent .particula-provenance directory with the data when
moving a download. Verification requires neither credentials nor network.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/provenance.py#L73-L99)
