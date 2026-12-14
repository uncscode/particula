# particula.remote._evidence

*module*

Reconstruct expected evidence independently of manifest-provided paths.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L1-L1)

## particula.remote._evidence._ARCHIVE_ERRORS

*attribute* · *module attribute*

```python
_ARCHIVE_ERRORS: tuple[type[Exception], ...] = (zlib.error, NotImplementedError, AttributeError, IndexError, OverflowError, RecursionError)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L28-L35)

## particula.remote._evidence._ArchiveIOError

*class*

```python
class _ArchiveIOError(Exception)
```

Bases: `Exception`

Carry a file error past zipfile's OSError-to-bad-ZIP conversion.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L92-L96)

### particula.remote._evidence._ArchiveIOError.error

*attribute* · *instance attribute*

```python
error = error
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L96-L96)

### particula.remote._evidence._ArchiveIOError.__init__

*method*

```python
def __init__(error: OSError)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L95-L96)

## particula.remote._evidence._ArchiveReader

*class*

```python
class _ArchiveReader
```

Forward seekable reads without buffering the archive in memory.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L99-L125)

### particula.remote._evidence._ArchiveReader.seekable

*attribute* · *instance attribute*

```python
seekable = stream.seekable
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L104-L104)

### particula.remote._evidence._ArchiveReader.stream

*attribute* · *instance attribute*

```python
stream = stream
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L103-L103)

### particula.remote._evidence._ArchiveReader.__init__

*method*

```python
def __init__(stream)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L102-L104)

### particula.remote._evidence._ArchiveReader.read

*method*

```python
def read(size=-1)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L106-L110)

### particula.remote._evidence._ArchiveReader.seek

*method*

```python
def seek(offset, whence=0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L118-L125)

### particula.remote._evidence._ArchiveReader.tell

*method*

```python
def tell()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L112-L116)

## particula.remote._evidence._initial_record

*function*

```python
def _initial_record(run: dict, work: Path) -> Recorder
```

Reconstruct the first row from the approved staged bytes only.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L55-L65)

## particula.remote._evidence._metadata

*function*

```python
def _metadata(run: dict, initial: Recorder) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L68-L89)

## particula.remote._evidence.copy_record

*function*

```python
def copy_record(run: dict, manifest_data: dict, *, fetched: bool) -> dict
```

Derive expected local locations from verified outputs and attempt IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L276-L291)

## particula.remote._evidence.descriptor

*function*

```python
def descriptor(run: dict, filename: str) -> dict
```

Derive trusted metadata from the declared output, never the wire.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L184-L204)

## particula.remote._evidence.identifiers

*function*

```python
def identifiers(run: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L48-L52)

## particula.remote._evidence.manifest

*function*

```python
def manifest(run: dict, work: Path) -> dict
```

Build from declared names, never from untrusted manifest entries.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L207-L222)

## particula.remote._evidence.receipt

*function*

```python
def receipt(run: dict, attempt: Path) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L225-L237)

## particula.remote._evidence.record_copies

*function*

```python
def record_copies(run: dict, path: Path, manifest_data: dict, *, fetched: bool) -> dict
```

Keep a complete snapshot of observed local locations by hash.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L294-L300)

## particula.remote._evidence.summary

*function*

```python
def summary(run: dict, work: Path) -> dict
```

Check native v2 provenance, sampling, initial values and air volume.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L128-L181)

## particula.remote._evidence.verify

*function*

```python
def verify(run: dict, attempt: Path) -> dict
```

Recheck the closed outputs and every required success field.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L240-L273)
