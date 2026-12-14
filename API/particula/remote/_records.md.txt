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

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L77-L82)

## particula.remote._records.digest

*function*

```python
def digest(value: object) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L53-L54)

## particula.remote._records.directory

*function*

```python
def directory(path: Path, *, code: str = 'invalid') -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L65-L74)

## particula.remote._records.exact

*function*

```python
def exact(value: dict, *fields: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L32-L36)

## particula.remote._records.fingerprint

*function*

```python
def fingerprint(path: Path) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L112-L117)

## particula.remote._records.has_run_marker

*function*

```python
def has_run_marker(path: Path) -> bool
```

Include damaged reservations without traversing links or junctions.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L90-L102)

## particula.remote._records.name

*function*

```python
def name(value: str) -> str
```

Restrict local names to a single portable path component.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L39-L50)

## particula.remote._records.present

*function*

```python
def present(path: Path) -> bool
```

Test for a directory entry without following links or hiding errors.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L85-L87)

## particula.remote._records.read

*function*

```python
def read(path: Path) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L120-L130)

## particula.remote._records.regular

*function*

```python
def regular(path: Path) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L57-L62)

## particula.remote._records.require

*function*

```python
def require(condition: bool, message: str, code: str = 'invalid') -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L27-L29)

## particula.remote._records.run_entries

*function*

```python
def run_entries(root: Path) -> Iterator[Path]
```

Scan a store without glob's suppression of directory read errors.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L105-L109)

## particula.remote._records.write

*function*

```python
def write(path: Path, record: dict) -> None
```

Publish a complete record in the destination filesystem.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L133-L145)
