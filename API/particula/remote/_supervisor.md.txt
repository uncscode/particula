# particula.remote._supervisor

*module*

Linux attempt supervisor and isolated workload entry point.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L1-L1)

## particula.remote._supervisor.WORKER_ERRORS

*attribute* · *module attribute*

```python
WORKER_ERRORS = frozenset({'capacity', 'conflict', 'environment', 'identity', 'input_changed', 'integrity', 'invalid', 'never_started', 'not_found', 'stale_plan', 'unavailable', 'unsupported', 'worker_io'})
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L33-L49)

## particula.remote._supervisor._attempt

*function*

```python
def _attempt(db, root, row, run, profile)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L425-L440)

## particula.remote._supervisor._bind_success

*function*

```python
def _bind_success(db, row, device, receipt_sha256, *, recovery=False)
```

Pin zero exit and the expected receipt while retaining all resources.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L210-L230)

## particula.remote._supervisor._cuda_uuid

*function*

```python
def _cuda_uuid(driver) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L132-L144)

## particula.remote._supervisor._device

*function*

```python
def _device(gpu: str) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L147-L155)

## particula.remote._supervisor._launch_write

*function*

```python
def _launch_write(db)
```

Bound writer acquisition without replaying a mutation or a grant.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L336-L358)

## particula.remote._supervisor._monitor

*function*

```python
def _monitor(db, row, path, pid)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L321-L333)

## particula.remote._supervisor._observed

*function*

```python
def _observed(path: Path, row: dict) -> str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L303-L318)

## particula.remote._supervisor._parent

*function*

```python
def _parent(db, root, run)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L418-L422)

## particula.remote._supervisor._publish_success

*function*

```python
def _publish_success(db, row, run, path, manifest, receipt)
```

Make the verified exit recoverable before publishing any receipt.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L257-L275)

## particula.remote._supervisor._pulse

*function*

```python
def _pulse(db, row: dict, device: str | None) -> bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L278-L300)

## particula.remote._supervisor._release_child

*function*

```python
def _release_child(db, row, child)
```

Commit the new process group before permitting any workload code.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L361-L380)

## particula.remote._supervisor._work

*function*

```python
def _work(db, row: dict, run: dict, work: Path) -> tuple[int, str | None]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L383-L415)

## particula.remote._supervisor.alive

*function*

```python
def alive(row: dict) -> bool
```

Match the session leader, boot, generation and launch token.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L63-L77)

## particula.remote._supervisor.command

*function*

```python
def command(action: str, *args: str) -> list[str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L103-L119)

## particula.remote._supervisor.empty

*function*

```python
def empty(session: int, *, exclude: int | None = None) -> bool
```

Check visible session members, supplementing the kernel group check.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L80-L100)

## particula.remote._supervisor.environment

*function*

```python
def environment(row: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L122-L129)

## particula.remote._supervisor.execute

*function*

```python
def execute(sha: str, gpu: str) -> None
```

Run only the pre-approved case inside a fresh process group.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L158-L194)

## particula.remote._supervisor.exit_record

*function*

```python
def exit_record(row, code, reason, device, receipt_sha256)
```

Bind a terminal record to one registered supervisor generation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L233-L245)

## particula.remote._supervisor.prepare_success

*function*

```python
def prepare_success(run: dict, path: Path) -> tuple[dict, dict]
```

Validate closed outputs and compute both canonical records in memory.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L197-L207)

## particula.remote._supervisor.process

*function*

```python
def process(pid: int) -> tuple[str, int, int] | None
```

Read state, session and kernel start ticks, even for unusual names.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L52-L60)

## particula.remote._supervisor.success_intent

*function*

```python
def success_intent(row, device, receipt_sha256)
```

Bind verified completion to this registration before waiting on WAL.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L248-L254)

## particula.remote._supervisor.supervise

*function*

```python
def supervise(base: str, run_id: str, attempt: str, token: str) -> None
```

Register under the inherited launch lock before spawning any work.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_supervisor.py#L443-L509)
