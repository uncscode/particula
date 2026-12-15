# particula.remote._records

*module*

Strict local JSON records, file identities and atomic publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L1-L1)

## particula.remote._records.FINALIZER_IO_EXIT

*attribute* · *module attribute*

```python
FINALIZER_IO_EXIT = 74
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L16-L16)

## particula.remote._records.VERSION

*attribute* · *module attribute*

```python
VERSION = '1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L14-L14)

## particula.remote._records.AdmissionError

*class*

```python
class AdmissionError(ComputeError)
```

Bases: `particula.remote._records.ComputeError`

Carry a committed reservation even when later publication fails.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L27-L47)

### particula.remote._records.AdmissionError.reference

*attribute* · *instance attribute*

```python
reference = {key: row[key] for key in ('submission_id', 'run_id', 'attempt', 'plan_sha256', 'request_sha256', 'sweep_id', 'case_id') if row[key] is not None}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L35-L47)

### particula.remote._records.AdmissionError.code

*attribute* · *instance attribute*

```python
code = code
```

Inherited from: `particula.remote._records.ComputeError`

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L24-L24)

### particula.remote._records.AdmissionError.__init__

*method*

```python
def __init__(code: str, row: dict)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L30-L47)

## particula.remote._records.ComputeError

*class*

```python
class ComputeError(ValueError)
```

Bases: `ValueError`

Carry a stable protocol code alongside an operator-facing message.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L19-L24)

### particula.remote._records.ComputeError.code

*attribute* · *instance attribute*

```python
code = code
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L24-L24)

### particula.remote._records.ComputeError.__init__

*method*

```python
def __init__(code: str, message: str)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L22-L24)

## particula.remote._records._probe

*function*

```python
def _probe(path: Path) -> os.stat_result | None
```

Keep dangling links visible and propagate access and I/O failures.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L100-L105)

## particula.remote._records.digest

*function*

```python
def digest(value: object) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L76-L77)

## particula.remote._records.directory

*function*

```python
def directory(path: Path, *, code: str = 'invalid') -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L88-L97)

## particula.remote._records.exact

*function*

```python
def exact(value: dict, *fields: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L55-L59)

## particula.remote._records.fingerprint

*function*

```python
def fingerprint(path: Path) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L135-L140)

## particula.remote._records.has_run_marker

*function*

```python
def has_run_marker(path: Path) -> bool
```

Include damaged reservations without traversing links or junctions.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L113-L125)

## particula.remote._records.name

*function*

```python
def name(value: str) -> str
```

Restrict local names to a single portable path component.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L62-L73)

## particula.remote._records.present

*function*

```python
def present(path: Path) -> bool
```

Test for a directory entry without following links or hiding errors.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L108-L110)

## particula.remote._records.read

*function*

```python
def read(path: Path) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L143-L153)

## particula.remote._records.regular

*function*

```python
def regular(path: Path) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L80-L85)

## particula.remote._records.require

*function*

```python
def require(condition: bool, message: str, code: str = 'invalid') -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L50-L52)

## particula.remote._records.run_entries

*function*

```python
def run_entries(root: Path) -> Iterator[Path]
```

Scan a store without glob's suppression of directory read errors.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L128-L132)

## particula.remote._records.write

*function*

```python
def write(path: Path, record: dict) -> None
```

Publish a complete record in the destination filesystem.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L156-L168)
