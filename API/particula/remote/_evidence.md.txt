# particula.remote._evidence

*module*

Reconstruct expected evidence independently of manifest-provided paths.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L1-L1)

## particula.remote._evidence._ARCHIVE_ERRORS

*attribute* · *module attribute*

```python
_ARCHIVE_ERRORS: tuple[type[Exception], ...] = (zlib.error, NotImplementedError, AttributeError, IndexError, OverflowError, RecursionError)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L26-L33)

## particula.remote._evidence._initial_record

*function*

```python
def _initial_record(run: dict, work: Path) -> Recorder
```

Reconstruct the first row from the approved staged bytes only.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L53-L63)

## particula.remote._evidence._metadata

*function*

```python
def _metadata(run: dict, initial: Recorder) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L66-L87)

## particula.remote._evidence.identifiers

*function*

```python
def identifiers(run: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L46-L50)

## particula.remote._evidence.manifest

*function*

```python
def manifest(run: dict, work: Path) -> dict
```

Build from declared names, never from untrusted manifest entries.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L138-L169)

## particula.remote._evidence.receipt

*function*

```python
def receipt(run: dict, attempt: Path) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L172-L184)

## particula.remote._evidence.record_copies

*function*

```python
def record_copies(run: dict, path: Path, manifest_data: dict, *, fetched: bool) -> dict
```

Keep a complete snapshot of observed local locations by hash.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L215-L234)

## particula.remote._evidence.summary

*function*

```python
def summary(run: dict, work: Path) -> dict
```

Check native v2 provenance, sampling, initial values and air volume.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L90-L135)

## particula.remote._evidence.verify

*function*

```python
def verify(run: dict, attempt: Path) -> dict
```

Recheck the closed outputs and every required success field.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_evidence.py#L187-L212)
