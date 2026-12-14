# particula.remote._records

*module*

Strict local JSON records, file identities and atomic publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L1-L1)

## particula.remote._records.VERSION

*attribute* · *module attribute*

```python
VERSION = '1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L11-L11)

## particula.remote._records.ComputeError

*class*

```python
class ComputeError(ValueError)
```

Bases: `ValueError`

Carry a stable protocol code alongside an operator-facing message.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L14-L19)

### particula.remote._records.ComputeError.code

*attribute* · *instance attribute*

```python
code = code
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L19-L19)

### particula.remote._records.ComputeError.__init__

*method*

```python
def __init__(code: str, message: str)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L17-L19)

## particula.remote._records.digest

*function*

```python
def digest(value: object) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L48-L49)

## particula.remote._records.directory

*function*

```python
def directory(path: Path) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L57-L59)

## particula.remote._records.exact

*function*

```python
def exact(value: dict, *fields: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L27-L31)

## particula.remote._records.fingerprint

*function*

```python
def fingerprint(path: Path) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L62-L67)

## particula.remote._records.name

*function*

```python
def name(value: str) -> str
```

Restrict local names to a single portable path component.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L34-L45)

## particula.remote._records.read

*function*

```python
def read(path: Path) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L70-L80)

## particula.remote._records.regular

*function*

```python
def regular(path: Path) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L52-L54)

## particula.remote._records.require

*function*

```python
def require(condition: bool, message: str, code: str = 'invalid') -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L22-L24)

## particula.remote._records.write

*function*

```python
def write(path: Path, record: dict) -> None
```

Publish a complete record in the destination filesystem.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L83-L95)
