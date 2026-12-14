# particula.remote._local

*module*

Durable local admission, foreground supervision and verified retrieval.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L1-L1)

## particula.remote._local._BOOTSTRAP

*attribute* · *module attribute*

```python
_BOOTSTRAP = '\nimport importlib.util, sys\nimport numpy, scipy, typing_extensions, yaml\nspec = importlib.util.spec_from_file_location("particula", sys.argv[1])\npackage = importlib.util.module_from_spec(spec)\nsys.modules["particula"] = package\nspec.loader.exec_module(package)\nfrom particula.remote._runner import finalize_script, main\n'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L181-L189)

## particula.remote._local._existing

*function*

```python
def _existing(root: Path, run: dict, job: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L347-L355)

## particula.remote._local._fetch

*function*

```python
def _fetch(run: dict, path: Path, attempt: Path, expected: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L387-L405)

## particula.remote._local._finalize_script

*function*

```python
def _finalize_script(run: dict, attempt: Path) -> None
```

Run the installed receipt writer after the timed script has exited.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L262-L272)

## particula.remote._local._initial

*function*

```python
def _initial(run: dict, started: str) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L79-L95)

## particula.remote._local._isolated

*function*

```python
def _isolated(run: dict, action: str, *args: str, **options) -> int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L192-L213)

## particula.remote._local._launch

*function*

```python
def _launch(run: dict, attempt: Path, trusted: bool) -> int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L249-L259)

## particula.remote._local._now

*function*

```python
def _now() -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L33-L34)

## particula.remote._local._preflight

*function*

```python
def _preflight(run: dict) -> None
```

Verify the isolated base runtime without importing submitted code.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L216-L246)

## particula.remote._local._reserve

*function*

```python
def _reserve(root: Path, run: dict, files: Path) -> bool
```

Publish a nonempty run directory once, even with concurrent clients.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L149-L176)

## particula.remote._local._status

*function*

```python
def _status(run: dict, attempt: Path) -> dict
```

Accept only states the supervisor can publish for this reservation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L118-L146)

## particula.remote._local._submission

*function*

```python
def _submission(run: dict, status: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L358-L365)

## particula.remote._local._supervise

*function*

```python
def _supervise(run: dict, path: Path, trusted: bool) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L275-L305)

## particula.remote._local._timestamp

*function*

```python
def _timestamp(value: str) -> datetime
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L98-L104)

## particula.remote._local._valid_failure

*function*

```python
def _valid_failure(error: str, code: int | None) -> bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L107-L115)

## particula.remote._local._verify_copy

*function*

```python
def _verify_copy(run: dict, folder: Path, expected: dict) -> None
```

Verify staged and published copies, preserving unrelated I/O errors.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L368-L384)

## particula.remote._local.inspect_attempt

*function*

```python
def inspect_attempt(root: Path, run: dict, attempt_id: str, operation: str, limit: int = 4096) -> dict
```

Never act on an implicit latest attempt or an unchecked manifest.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L408-L434)

## particula.remote._local.lookup

*function*

```python
def lookup(root: Path, key: str) -> dict
```

Read an immutable reservation without creating a directory or index.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L43-L67)

## particula.remote._local.reference

*function*

```python
def reference(run: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L70-L76)

## particula.remote._local.run_id

*function*

```python
def run_id(submission_id: str) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L37-L40)

## particula.remote._local.submit

*function*

```python
def submit(root: Path, job_path: Path, approved: str, trusted: bool) -> dict
```

Atomically reserve before launch and never retry uncertain work.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_local.py#L308-L344)
