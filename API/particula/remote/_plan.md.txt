# particula.remote._plan

*module*

Resolve a closed, local-only v1 job before copying or launching it.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L1-L1)

## particula.remote._plan.BACKENDS

*attribute* · *module attribute*

```python
BACKENDS = {'numpy': 'cpu_native', 'cpu_native': 'cpu_native'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L38-L38)

## particula.remote._plan.PACKAGE

*attribute* · *module attribute*

```python
PACKAGE = Path(particula.__file__).resolve().parent
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L36-L36)

## particula.remote._plan.RECIPE_OPERATION

*attribute* · *module attribute*

```python
RECIPE_OPERATION = 'coagulation.brownian'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L37-L37)

## particula.remote._plan._ALLOW_MISSING

*attribute* · *module attribute*

```python
_ALLOW_MISSING = getattr(os.path, 'ALLOW_MISSING', None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L35-L35)

## particula.remote._plan._SECRET

*attribute* · *module attribute*

```python
_SECRET = re.compile('(?i)private key-----|password|secret|api[_-]?key|token|credential|bearer |://|gh[pousr]_|AKIA[A-Z0-9]{16}')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L46-L49)

## particula.remote._plan._SUFFIXES

*attribute* · *module attribute*

```python
_SUFFIXES = {'simulation': ('.json'), 'aerosol': ('.aerosol'), 'python': ('.py'), 'text': ('.txt', '.csv', '.json'), 'binary': ('.npz', '.png')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L39-L45)

## particula.remote._plan.AmbiguousStoreError

*class*

```python
class AmbiguousStoreError(OSError)
```

Bases: `OSError`

An older Windows resolver selected a different store with run data.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L83-L84)

## particula.remote._plan._bundle_path

*function*

```python
def _bundle_path(path: Path) -> Path | PureWindowsPath
```

Compare drive anchors for containment, independent of the suffix.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L165-L169)

## particula.remote._plan._canonical

*function*

```python
def _canonical(path: str | Path) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L87-L90)

## particula.remote._plan._check_previous_store

*function*

```python
def _check_previous_store(previous: Path, current: Path) -> None
```

Never bypass retained runs at a formerly selected lexical path.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L93-L110)

## particula.remote._plan._expand_store

*function*

```python
def _expand_store(path: Path) -> Path
```

Expand links before processing '..' so a loop cannot disappear.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L134-L162)

## particula.remote._plan._file

*function*

```python
def _file(files: Path, spec: dict, role: str) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L316-L336)

## particula.remote._plan._ordinary_drive

*function*

```python
def _ordinary_drive(path: Path) -> Path
```

Drop an extended prefix only for an unambiguous local drive.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L74-L80)

## particula.remote._plan._owner

*function*

```python
def _owner() -> str
```

Read the effective account without trusting environment variables.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L188-L212)

## particula.remote._plan._public

*function*

```python
def _public(text: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L307-L313)

## particula.remote._plan._recipe

*function*

```python
def _recipe(job: dict, files: Path, *, operation: str | None = RECIPE_OPERATION) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L390-L421)

## particula.remote._plan._recipe_error

*function*

```python
def _recipe_error(error: ValueError) -> ComputeError
```

Translate known resolver fields without echoing submitted content.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L339-L387)

## particula.remote._plan._script

*function*

```python
def _script(job: dict, versions: dict | None = None) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L424-L455)

## particula.remote._plan._validate

*function*

```python
def _validate(job: dict) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L458-L491)

## particula.remote._plan._wheel_hash

*function*

```python
def _wheel_hash() -> str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L273-L285)

## particula.remote._plan._windows_drive_parts

*function*

```python
def _windows_drive_parts(path: str) -> tuple[str, ...]
```

Compare one optional extended prefix only on ordinary drive paths.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L52-L71)

## particula.remote._plan.bundle

*function*

```python
def bundle(job: dict, files: Path, root: Path) -> list[dict]
```

Check declared bytes independently of the current runtime.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L494-L519)

## particula.remote._plan.check_profile_versions

*function*

```python
def check_profile_versions(versions: dict, *, stored: bool = False) -> None
```

Validate all pins and require the live build outside offline reads.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L252-L270)

## particula.remote._plan.check_store

*function*

```python
def check_store(root: Path, files: Path | None = None) -> None
```

Recheck the bound endpoint before accessing a local reservation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L172-L185)

## particula.remote._plan.check_workspace

*function*

```python
def check_workspace(run: dict, work: Path) -> None
```

Check the actual launch or publication path against the reservation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L225-L240)

## particula.remote._plan.environment

*function*

```python
def environment() -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L288-L304)

## particula.remote._plan.identity

*function*

```python
def identity(root: Path) -> dict
```

Scope recovery to the same machine, OS user and resolved store.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L215-L222)

## particula.remote._plan.pins

*function*

```python
def pins() -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L243-L249)

## particula.remote._plan.plan

*function*

```python
def plan(job: dict, files: Path, root: Path, *, operation: str | None = RECIPE_OPERATION) -> dict
```

Resolve only explicitly bound files. Never invoke the submitted code.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L522-L550)

## particula.remote._plan.resolve_store

*function*

```python
def resolve_store(root: str | Path) -> Path
```

Allow a new store without suppressing symlink loops or access errors.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_plan.py#L113-L131)
