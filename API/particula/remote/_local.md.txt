# particula.remote._local

*module*

Durable local admission, foreground supervision and verified retrieval.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L1-L1)

## particula.remote._local._BOOTSTRAP

*attribute* · *module attribute*

```python
_BOOTSTRAP = '\nimport importlib.util, sys\nimport numpy, scipy, typing_extensions, yaml\nspec = importlib.util.spec_from_file_location("particula", sys.argv[1])\npackage = importlib.util.module_from_spec(spec)\nsys.modules["particula"] = package\nspec.loader.exec_module(package)\nfrom particula.remote._runner import finalize_script, main\n'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L412-L420)

## particula.remote._local._check_store_paths

*function*

```python
def _check_store_paths(path: Path, attempt: Path | None = None, folder: Path | None = None) -> None
```

Check the bound store and ordinary directories before local writes.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L660-L671)

## particula.remote._local._dos_device

*function*

```python
def _dos_device(drive: str) -> str | None
```

Read only the current target of a caller or bound drive letter.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L150-L158)

## particula.remote._local._existing

*function*

```python
def _existing(root: Path, run: dict, job: dict, parent: dict | None = None) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L610-L628)

## particula.remote._local._fetch

*function*

```python
def _fetch(run: dict, path: Path, attempt: Path, expected: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L674-L718)

## particula.remote._local._finalize_script

*function*

```python
def _finalize_script(run: dict, attempt: Path) -> None
```

Run the installed receipt writer after the timed script has exited.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L495-L509)

## particula.remote._local._initial

*function*

```python
def _initial(run: dict, started: str) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L279-L295)

## particula.remote._local._isolated

*function*

```python
def _isolated(run: dict, action: str, *args: str, **options) -> int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L423-L444)

## particula.remote._local._launch

*function*

```python
def _launch(run: dict, attempt: Path, trusted: bool) -> int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L481-L492)

## particula.remote._local._legacy_windows_store

*function*

```python
def _legacy_windows_store(recorded: dict, current: dict, alias: str | None = None) -> bool
```

Recognize legacy spellings of the bound Windows drive during recovery.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L192-L223)

## particula.remote._local._now

*function*

```python
def _now() -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L49-L50)

## particula.remote._local._preflight

*function*

```python
def _preflight(run: dict) -> None
```

Verify the isolated base runtime without importing submitted code.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L447-L478)

## particula.remote._local._reserve

*function*

```python
def _reserve(root: Path, run: dict, files: Path) -> bool
```

Publish a nonempty run directory once, even with concurrent clients.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L362-L407)

## particula.remote._local._same_directory

*function*

```python
def _same_directory(left: PureWindowsPath, right: PureWindowsPath) -> bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L118-L130)

## particula.remote._local._status

*function*

```python
def _status(run: dict, attempt: Path) -> dict
```

Accept only states the supervisor can publish for this reservation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L320-L359)

## particula.remote._local._submission

*function*

```python
def _submission(run: dict, status: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L631-L638)

## particula.remote._local._subst_store

*function*

```python
def _subst_store(alias: str, root: str) -> bool
```

Verify one direct SUBST to a plain directory on a local disk.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L161-L189)

## particula.remote._local._supervise

*function*

```python
def _supervise(run: dict, path: Path, trusted: bool) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L512-L551)

## particula.remote._local._timestamp

*function*

```python
def _timestamp(value: str) -> datetime
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L298-L304)

## particula.remote._local._valid_failure

*function*

```python
def _valid_failure(error: str, code: int | None, child: bool) -> bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L307-L317)

## particula.remote._local._verify_copy

*function*

```python
def _verify_copy(run: dict, folder: Path, expected: dict) -> None
```

Verify staged and published copies, preserving unrelated I/O errors.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L641-L657)

## particula.remote._local._windows_name_equal

*function*

```python
def _windows_name_equal(left: str, right: str) -> bool
```

Filter candidate names using Windows ordinal case equivalence.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L71-L89)

## particula.remote._local._windows_short_path

*function*

```python
def _windows_short_path(root: str) -> str | None
```

Ask Windows for the DOS spelling of the bound store only.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L59-L68)

## particula.remote._local._windows_store_spelling

*function*

```python
def _windows_store_spelling(root: str, names: tuple[str, ...], prior: tuple[str, ...]) -> bool
```

Match long and DOS components positionally, before probing any name.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L92-L115)

## particula.remote._local.configured_alias

*function*

```python
def configured_alias(configured: str | Path, root: Path) -> str | None
```

Keep only an explicitly selected absolute Windows drive alias.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L133-L147)

## particula.remote._local.inspect_attempt

*function*

```python
def inspect_attempt(root: Path, run: dict, attempt_id: str, operation: str, limit: int = 4096) -> dict
```

Never act on an implicit latest attempt or an unchecked manifest.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L721-L758)

## particula.remote._local.lookup

*function*

```python
def lookup(root: Path, key: str, alias: str | None = None) -> dict
```

Read an immutable reservation without creating a directory or index.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L226-L266)

## particula.remote._local.reference

*function*

```python
def reference(run: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L269-L276)

## particula.remote._local.run_id

*function*

```python
def run_id(submission_id: str) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L53-L56)

## particula.remote._local.submit

*function*

```python
def submit(root: Path, job_path: Path, approved: str, trusted: bool, alias: str | None = None, parent: dict | None = None) -> dict
```

Atomically reserve before launch and never retry uncertain work.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L554-L607)
