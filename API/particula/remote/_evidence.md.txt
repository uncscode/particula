# particula.remote._evidence

*module*

Reconstruct expected evidence independently of manifest-provided paths.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L1-L1)

## particula.remote._evidence._ARCHIVE_ERRORS

*attribute* · *module attribute*

```python
_ARCHIVE_ERRORS: tuple[type[Exception], ...] = (zlib.error, NotImplementedError, AttributeError, IndexError, OverflowError, RecursionError)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L27-L34)

## particula.remote._evidence._ArchiveIOError

*class*

```python
class _ArchiveIOError(Exception)
```

Bases: `Exception`

Carry a file error past zipfile's OSError-to-bad-ZIP conversion.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L91-L95)

### particula.remote._evidence._ArchiveIOError.error

*attribute* · *instance attribute*

```python
error = error
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L95-L95)

### particula.remote._evidence._ArchiveIOError.__init__

*method*

```python
def __init__(error: OSError)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L94-L95)

## particula.remote._evidence._ArchiveReader

*class*

```python
class _ArchiveReader
```

Forward seekable reads without buffering the archive in memory.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L98-L124)

### particula.remote._evidence._ArchiveReader.seekable

*attribute* · *instance attribute*

```python
seekable = stream.seekable
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L103-L103)

### particula.remote._evidence._ArchiveReader.stream

*attribute* · *instance attribute*

```python
stream = stream
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L102-L102)

### particula.remote._evidence._ArchiveReader.__init__

*method*

```python
def __init__(stream)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L101-L103)

### particula.remote._evidence._ArchiveReader.read

*method*

```python
def read(size=-1)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L105-L109)

### particula.remote._evidence._ArchiveReader.seek

*method*

```python
def seek(offset, whence=0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L117-L124)

### particula.remote._evidence._ArchiveReader.tell

*method*

```python
def tell()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L111-L115)

## particula.remote._evidence._initial_record

*function*

```python
def _initial_record(run: dict, work: Path) -> Recorder
```

Reconstruct the first row from the approved staged bytes only.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L54-L64)

## particula.remote._evidence._metadata

*function*

```python
def _metadata(run: dict, initial: Recorder) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L67-L88)

## particula.remote._evidence.copy_record

*function*

```python
def copy_record(run: dict, manifest_data: dict, *, fetched: bool) -> dict
```

Derive expected local locations from verified outputs and attempt IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L268-L283)

## particula.remote._evidence.identifiers

*function*

```python
def identifiers(run: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L47-L51)

## particula.remote._evidence.manifest

*function*

```python
def manifest(run: dict, work: Path) -> dict
```

Build from declared names, never from untrusted manifest entries.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L183-L214)

## particula.remote._evidence.receipt

*function*

```python
def receipt(run: dict, attempt: Path) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L217-L229)

## particula.remote._evidence.record_copies

*function*

```python
def record_copies(run: dict, path: Path, manifest_data: dict, *, fetched: bool) -> dict
```

Keep a complete snapshot of observed local locations by hash.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L286-L292)

## particula.remote._evidence.summary

*function*

```python
def summary(run: dict, work: Path) -> dict
```

Check native v2 provenance, sampling, initial values and air volume.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L127-L180)

## particula.remote._evidence.verify

*function*

```python
def verify(run: dict, attempt: Path) -> dict
```

Recheck the closed outputs and every required success field.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L232-L265)
