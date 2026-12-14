# particula.remote._colab

*module*

Private Colab lifecycle with workstation-owned reservations and cleanup.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L1-L1)

## particula.remote._colab.ATTEMPT

*attribute* · *module attribute*

```python
ATTEMPT = ('run_id', 'attempt')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L29-L29)

## particula.remote._colab.SUPPORTED

*attribute* · *module attribute*

```python
SUPPORTED = {'capabilities': (), 'operations': (), 'sessions': ('profile'), 'plan': ('job', 'profile'), 'estimate': ('job', 'profile'), 'validate': ('job', 'profile'), 'submit': ('job', 'profile', 'plan_sha256'), 'lookup': ('submission_id'), 'runs': (), 'status': ATTEMPT, 'outputs': ATTEMPT, 'reconcile': ATTEMPT, 'release': ATTEMPT}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L30-L44)

## particula.remote._colab._admit

*function*

```python
def _admit(root: Path, operation: str, args: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L663-L712)

## particula.remote._colab._allocate

*function*

```python
def _allocate(cli: Colab, status: dict, attempt: Path) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L322-L351)

## particula.remote._colab._attempt_release

*function*

```python
def _attempt_release(cli: Colab, status: dict) -> None
```

Record teardown errors separately from the study outcome.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L414-L426)

## particula.remote._colab._bind

*function*

```python
def _bind(attempt: Path, status: dict, endpoint: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L272-L275)

## particula.remote._colab._binding

*function*

```python
def _binding(status: dict, endpoint: str) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L264-L269)

## particula.remote._colab._check_deadline

*function*

```python
def _check_deadline(profile: dict) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L655-L660)

## particula.remote._colab._check_keep

*function*

```python
def _check_keep(cli: Colab | None, status: dict, attempt: Path, evidence_error: str | None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L198-L213)

## particula.remote._colab._cleanup

*function*

```python
def _cleanup(cli: Colab, run: dict, status: dict) -> None
```

Grant every keep against fresh terms after export or recovery.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L563-L599)

## particula.remote._colab._control

*function*

```python
def _control(root: Path, key: str, operation: str, args: dict) -> dict
```

Retain the reserved reference if a recovery update fails.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L813-L852)

## particula.remote._colab._exclusive

*function*

```python
def _exclusive(root: Path) -> Iterator[None]
```

Serialize mutations, releasing the lock automatically on client death.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L47-L62)

## particula.remote._colab._finish

*function*

```python
def _finish(cli: Colab, run: dict, status: dict, attempt: Path) -> None
```

Publish execution and export state before relinquishing the runtime.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L554-L560)

## particula.remote._colab._gone

*function*

```python
def _gone(status: dict, usage: dict) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L354-L362)

## particula.remote._colab._load

*function*

```python
def _load(root: Path, key: str) -> tuple[dict, dict, Path]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L84-L147)

## particula.remote._colab._operate

*function*

```python
def _operate(cli: Colab, run: dict, status: dict, attempt: Path, paths: tuple[Path, Path]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L602-L652)

## particula.remote._colab._read_release_marker

*function*

```python
def _read_release_marker(path: Path, binding: dict, status: dict) -> None
```

Keep marker faults separate from the validated runtime binding.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L69-L81)

## particula.remote._colab._recover

*function*

```python
def _recover(cli: Colab, run: dict, status: dict, attempt: Path, confirm_gone: bool) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L463-L517)

## particula.remote._colab._reference

*function*

```python
def _reference(root: Path, status: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L240-L261)

## particula.remote._colab._release

*function*

```python
def _release(cli: Colab, status: dict) -> None
```

Never use a friendly name as the stop selector.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L365-L411)

## particula.remote._colab._remote

*function*

```python
def _remote(run: dict) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L65-L66)

## particula.remote._colab._report

*function*

```python
def _report(root: Path, run: dict, status: dict, attempt: Path, *, outputs: bool = False, persist_recovery: bool = False, cli: Colab | None = None) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L150-L195)

## particula.remote._colab._request_release

*function*

```python
def _request_release(cli: Colab, status: dict, attempt: Path) -> bool
```

Attempt teardown and report whether the intent was saved first.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L782-L810)

## particula.remote._colab._reserve

*function*

```python
def _reserve(root: Path, proposal: dict, usage: dict) -> tuple[dict, dict, Path]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L278-L319)

## particula.remote._colab._resume_export

*function*

```python
def _resume_export(cli: Colab, run: dict, status: dict, attempt: Path) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L520-L542)

## particula.remote._colab._settle_owned

*function*

```python
def _settle_owned(cli: Colab, run: dict, status: dict, attempt: Path) -> None
```

Finish an interrupted export or check proof for a requested keep.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L429-L460)

## particula.remote._colab._status_failure

*function*

```python
def _status_failure(root: Path, status: dict) -> dict
```

Keep recovery instructions for an unconfirmed local update.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L216-L237)

## particula.remote._colab._uncertain

*function*

```python
def _uncertain(status: dict) -> bool
```

Do not infer death from a lost SSH command or a missing receipt.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L545-L551)

## particula.remote._colab.dispatch

*function*

```python
def dispatch(root: Path, operation: str, args: dict, operations: list[str]) -> dict
```

Serve offline operations and explicit provider actions separately.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L715-L779)
