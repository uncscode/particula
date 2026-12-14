# particula.remote._plan

*module*

Resolve a closed, local-only v1 job before copying or launching it.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L1-L1)

## particula.remote._plan.BACKENDS

*attribute* · *module attribute*

```python
BACKENDS = {'numpy': 'cpu_native', 'cpu_native': 'cpu_native'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L34-L34)

## particula.remote._plan.PACKAGE

*attribute* · *module attribute*

```python
PACKAGE = Path(particula.__file__).resolve().parent
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L33-L33)

## particula.remote._plan._ALLOW_MISSING

*attribute* · *module attribute*

```python
_ALLOW_MISSING = getattr(os.path, 'ALLOW_MISSING', None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L32-L32)

## particula.remote._plan._SECRET

*attribute* · *module attribute*

```python
_SECRET = re.compile('(?i)private key-----|password|secret|api[_-]?key|token|credential|bearer |://|gh[pousr]_|AKIA[A-Z0-9]{16}')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L41-L44)

## particula.remote._plan._SUFFIXES

*attribute* · *module attribute*

```python
_SUFFIXES = {'simulation': ('.json'), 'aerosol': ('.aerosol'), 'python': ('.py'), 'text': ('.txt', '.csv', '.json')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L35-L40)

## particula.remote._plan._file

*function*

```python
def _file(files: Path, spec: dict, role: str) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L184-L204)

## particula.remote._plan._owner

*function*

```python
def _owner() -> str
```

Read the effective account without trusting environment variables.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L95-L119)

## particula.remote._plan._public

*function*

```python
def _public(text: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L175-L181)

## particula.remote._plan._recipe

*function*

```python
def _recipe(job: dict, files: Path) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L258-L283)

## particula.remote._plan._recipe_error

*function*

```python
def _recipe_error(error: ValueError) -> ComputeError
```

Translate known resolver fields without echoing submitted content.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L207-L255)

## particula.remote._plan._script

*function*

```python
def _script(job: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L286-L310)

## particula.remote._plan._validate

*function*

```python
def _validate(job: dict) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L313-L346)

## particula.remote._plan._wheel_hash

*function*

```python
def _wheel_hash() -> str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L141-L153)

## particula.remote._plan.bundle

*function*

```python
def bundle(job: dict, files: Path, root: Path) -> list[dict]
```

Check declared bytes independently of the current runtime.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L349-L374)

## particula.remote._plan.check_store

*function*

```python
def check_store(root: Path, files: Path | None = None) -> None
```

Recheck the bound endpoint before accessing a local reservation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L84-L92)

## particula.remote._plan.environment

*function*

```python
def environment() -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L156-L172)

## particula.remote._plan.identity

*function*

```python
def identity(root: Path) -> dict
```

Scope recovery to the same machine, OS user and resolved store.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L122-L129)

## particula.remote._plan.pins

*function*

```python
def pins() -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L132-L138)

## particula.remote._plan.plan

*function*

```python
def plan(job: dict, files: Path, root: Path) -> dict
```

Resolve only explicitly bound files. Never invoke the submitted code.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L377-L395)

## particula.remote._plan.resolve_store

*function*

```python
def resolve_store(root: str | Path) -> Path
```

Allow a new store without suppressing symlink loops or access errors.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L47-L81)
