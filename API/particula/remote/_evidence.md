# particula.remote._evidence

*module*

Reconstruct expected evidence independently of manifest-provided paths.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L1-L1)

## particula.remote._evidence._ARCHIVE_ERRORS

*attribute* · *module attribute*

```python
_ARCHIVE_ERRORS: tuple[type[Exception], ...] = (zlib.error, NotImplementedError, AttributeError, IndexError, OverflowError, RecursionError)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L29-L36)

## particula.remote._evidence._ArchiveIOError

*class*

```python
class _ArchiveIOError(Exception)
```

Bases: `Exception`

Carry a file error past zipfile's OSError-to-bad-ZIP conversion.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L93-L97)

### particula.remote._evidence._ArchiveIOError.error

*attribute* · *instance attribute*

```python
error = error
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L97-L97)

### particula.remote._evidence._ArchiveIOError.__init__

*method*

```python
def __init__(error: OSError)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L96-L97)

## particula.remote._evidence._ArchiveReader

*class*

```python
class _ArchiveReader
```

Forward seekable reads without buffering the archive in memory.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L100-L126)

### particula.remote._evidence._ArchiveReader.seekable

*attribute* · *instance attribute*

```python
seekable = stream.seekable
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L105-L105)

### particula.remote._evidence._ArchiveReader.stream

*attribute* · *instance attribute*

```python
stream = stream
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L104-L104)

### particula.remote._evidence._ArchiveReader.__init__

*method*

```python
def __init__(stream)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L103-L105)

### particula.remote._evidence._ArchiveReader.read

*method*

```python
def read(size=-1)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L107-L111)

### particula.remote._evidence._ArchiveReader.seek

*method*

```python
def seek(offset, whence=0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L119-L126)

### particula.remote._evidence._ArchiveReader.tell

*method*

```python
def tell()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L113-L117)

## particula.remote._evidence._initial_record

*function*

```python
def _initial_record(run: dict, work: Path) -> Recorder
```

Reconstruct the first row from the approved staged bytes only.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L56-L66)

## particula.remote._evidence._metadata

*function*

```python
def _metadata(run: dict, initial: Recorder) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L69-L90)

## particula.remote._evidence._verify_histogram

*function*

```python
def _verify_histogram(run, attempt)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L300-L316)

## particula.remote._evidence._water_inventory

*function*

```python
def _water_inventory(run, arrays)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L197-L220)

## particula.remote._evidence.config_water

*function*

```python
def config_water(run: dict) -> bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L189-L194)

## particula.remote._evidence.copy_record

*function*

```python
def copy_record(run: dict, manifest_data: dict, *, fetched: bool) -> dict
```

Derive expected local locations from verified outputs and attempt IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L363-L378)

## particula.remote._evidence.descriptor

*function*

```python
def descriptor(run: dict, filename: str) -> dict
```

Derive trusted metadata from the declared output, never the wire.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L223-L245)

## particula.remote._evidence.identifiers

*function*

```python
def identifiers(run: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L49-L53)

## particula.remote._evidence.manifest

*function*

```python
def manifest(run: dict, work: Path) -> dict
```

Build from declared names, never from untrusted manifest entries.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L248-L263)

## particula.remote._evidence.receipt

*function*

```python
def receipt(run: dict, attempt: Path) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L266-L269)

## particula.remote._evidence.receipt_for_manifest

*function*

```python
def receipt_for_manifest(run: dict, manifest_sha256: str) -> dict
```

Build the exact receipt for a verified manifest before publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L272-L297)

## particula.remote._evidence.record_copies

*function*

```python
def record_copies(run: dict, path: Path, manifest_data: dict, *, fetched: bool) -> dict
```

Keep a complete snapshot of observed local locations by hash.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L381-L387)

## particula.remote._evidence.summary

*function*

```python
def summary(run: dict, work: Path) -> dict
```

Check native v2 provenance, sampling, initial values and air volume.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L129-L186)

## particula.remote._evidence.verify

*function*

```python
def verify(run: dict, attempt: Path) -> dict
```

Recheck the closed outputs and every required success field.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L333-L360)

## particula.remote._evidence.verify_science

*function*

```python
def verify_science(run: dict, attempt: Path) -> None
```

Check the history or derived product before certifying success.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L319-L330)
