# particula.remote._plan

*module*

Resolve a closed, local-only v1 job before copying or launching it.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L1-L1)

## particula.remote._plan.BACKENDS

*attribute* · *module attribute*

```python
BACKENDS = {'numpy': 'cpu_native', 'cpu_native': 'cpu_native'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L36-L36)

## particula.remote._plan.PACKAGE

*attribute* · *module attribute*

```python
PACKAGE = Path(particula.__file__).resolve().parent
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L35-L35)

## particula.remote._plan._ALLOW_MISSING

*attribute* · *module attribute*

```python
_ALLOW_MISSING = getattr(os.path, 'ALLOW_MISSING', None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L34-L34)

## particula.remote._plan._SECRET

*attribute* · *module attribute*

```python
_SECRET = re.compile('(?i)private key-----|password|secret|api[_-]?key|token|credential|bearer |://|gh[pousr]_|AKIA[A-Z0-9]{16}')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L44-L47)

## particula.remote._plan._SUFFIXES

*attribute* · *module attribute*

```python
_SUFFIXES = {'simulation': ('.json'), 'aerosol': ('.aerosol'), 'python': ('.py'), 'text': ('.txt', '.csv', '.json'), 'binary': ('.npz', '.png')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L37-L43)

## particula.remote._plan.AmbiguousStoreError

*class*

```python
class AmbiguousStoreError(OSError)
```

Bases: `OSError`

An older Windows resolver selected a different store with run data.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L81-L82)

## particula.remote._plan._bundle_path

*function*

```python
def _bundle_path(path: Path) -> Path | PureWindowsPath
```

Compare drive anchors for containment, independent of the suffix.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L163-L167)

## particula.remote._plan._canonical

*function*

```python
def _canonical(path: str | Path) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L85-L88)

## particula.remote._plan._check_previous_store

*function*

```python
def _check_previous_store(previous: Path, current: Path) -> None
```

Never bypass retained runs at a formerly selected lexical path.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L91-L108)

## particula.remote._plan._expand_store

*function*

```python
def _expand_store(path: Path) -> Path
```

Expand links before processing '..' so a loop cannot disappear.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L132-L160)

## particula.remote._plan._file

*function*

```python
def _file(files: Path, spec: dict, role: str) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L293-L313)

## particula.remote._plan._ordinary_drive

*function*

```python
def _ordinary_drive(path: Path) -> Path
```

Drop an extended prefix only for an unambiguous local drive.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L72-L78)

## particula.remote._plan._owner

*function*

```python
def _owner() -> str
```

Read the effective account without trusting environment variables.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L186-L210)

## particula.remote._plan._public

*function*

```python
def _public(text: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L284-L290)

## particula.remote._plan._recipe

*function*

```python
def _recipe(job: dict, files: Path) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L367-L392)

## particula.remote._plan._recipe_error

*function*

```python
def _recipe_error(error: ValueError) -> ComputeError
```

Translate known resolver fields without echoing submitted content.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L316-L364)

## particula.remote._plan._script

*function*

```python
def _script(job: dict, versions: dict | None = None) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L395-L426)

## particula.remote._plan._validate

*function*

```python
def _validate(job: dict) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L429-L462)

## particula.remote._plan._wheel_hash

*function*

```python
def _wheel_hash() -> str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L250-L262)

## particula.remote._plan._windows_drive_parts

*function*

```python
def _windows_drive_parts(path: str) -> tuple[str, ...]
```

Compare one optional extended prefix only on ordinary drive paths.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L50-L69)

## particula.remote._plan.bundle

*function*

```python
def bundle(job: dict, files: Path, root: Path) -> list[dict]
```

Check declared bytes independently of the current runtime.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L465-L490)

## particula.remote._plan.check_store

*function*

```python
def check_store(root: Path, files: Path | None = None) -> None
```

Recheck the bound endpoint before accessing a local reservation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L170-L183)

## particula.remote._plan.check_workspace

*function*

```python
def check_workspace(run: dict, work: Path) -> None
```

Check the actual launch or publication path against the reservation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L223-L238)

## particula.remote._plan.environment

*function*

```python
def environment() -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L265-L281)

## particula.remote._plan.identity

*function*

```python
def identity(root: Path) -> dict
```

Scope recovery to the same machine, OS user and resolved store.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L213-L220)

## particula.remote._plan.pins

*function*

```python
def pins() -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L241-L247)

## particula.remote._plan.plan

*function*

```python
def plan(job: dict, files: Path, root: Path) -> dict
```

Resolve only explicitly bound files. Never invoke the submitted code.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L493-L511)

## particula.remote._plan.resolve_store

*function*

```python
def resolve_store(root: str | Path) -> Path
```

Allow a new store without suppressing symlink loops or access errors.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L111-L129)
