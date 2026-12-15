# particula.remote._worker_plan

*module*

Worker approval, content-addressed staging and immutable run records.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L1-L1)

## particula.remote._worker_plan._analysis_job

*function*

```python
def _analysis_job(job: dict, parent: dict, root: Path) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L114-L155)

## particula.remote._worker_plan._pinned

*function*

```python
def _pinned(path: Path, reader: Callable[[Path], dict]) -> dict
```

Classify missing or malformed evidence while preserving I/O faults.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L37-L49)

## particula.remote._worker_plan._plan_path

*function*

```python
def _plan_path(root: Path, sha: str) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L33-L34)

## particula.remote._worker_plan._sync

*function*

```python
def _sync(path: Path) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L224-L229)

## particula.remote._worker_plan._sync_file

*function*

```python
def _sync_file(path: Path) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L232-L234)

## particula.remote._worker_plan._verify_staged

*function*

```python
def _verify_staged(path: Path, spec: dict) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L305-L313)

## particula.remote._worker_plan._workload

*function*

```python
def _workload(job: dict, files: Path, root: Path, parent: dict | None) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L158-L180)

## particula.remote._worker_plan.capacity

*function*

```python
def capacity(resources: dict, profile: dict) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L101-L111)

## particula.remote._worker_plan.folder

*function*

```python
def folder(root: Path, row: dict) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L29-L30)

## particula.remote._worker_plan.immutable

*function*

```python
def immutable(path: Path, data: dict) -> None
```

Install a complete record once, or compare to a concurrent winner.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L255-L278)

## particula.remote._worker_plan.parent_binding

*function*

```python
def parent_binding(db, root: Path, run_id: str, attempt: str) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L87-L98)

## particula.remote._worker_plan.prepare

*function*

```python
def prepare(root: Path, row: dict, run: dict, profile: dict) -> Path
```

Recheck approval after copying and before invoking the interpreter.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L346-L370)

## particula.remote._worker_plan.publish_run

*function*

```python
def publish_run(root, plan, row)
```

Keep the case plan stable while attempts accumulate in the ledger.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L334-L343)

## particula.remote._worker_plan.resolve

*function*

```python
def resolve(job: dict, files: Path, root: Path, profile: dict, parent: dict | None = None, *, case: dict | None = None, environment: dict | None = None) -> dict
```

Resolve approved bytes and limits without starting or staging work.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L192-L221)

## particula.remote._worker_plan.specs

*function*

```python
def specs(job: dict) -> list[dict]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L183-L189)

## particula.remote._worker_plan.stage

*function*

```python
def stage(root: Path, files: Path, plan: dict) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L327-L331)

## particula.remote._worker_plan.stage_file

*function*

```python
def stage_file(root: Path, source: Path, spec: dict) -> Path
```

Reuse verified content while giving each child a private working copy.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L281-L302)

## particula.remote._worker_plan.stored

*function*

```python
def stored(root: Path, row: dict) -> dict
```

Authenticate all plan fields against the transactional reservation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L52-L70)

## particula.remote._worker_plan.sync_attempt

*function*

```python
def sync_attempt(path: Path) -> None
```

Persist the attempt entry and its ancestors through the worker root.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L249-L252)

## particula.remote._worker_plan.sync_work

*function*

```python
def sync_work(path: Path, run: dict) -> None
```

Flush child-written files and copied verification inputs bottom up.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L237-L246)

## particula.remote._worker_plan.verify

*function*

```python
def verify(root: Path, row: dict) -> dict
```

Verify outputs against a receipt independently pinned in the ledger.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L73-L84)

## particula.remote._worker_plan.verify_retry

*function*

```python
def verify_retry(db, root: Path, plan: dict) -> None
```

Recheck immutable inputs before consuming a new retry reservation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker_plan.py#L316-L324)
