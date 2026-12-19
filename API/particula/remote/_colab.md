# particula.remote._colab

*module*

Private Colab lifecycle with workstation-owned reservations and cleanup.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L1-L1)

## particula.remote._colab.ATTEMPT

*attribute* · *module attribute*

```python
ATTEMPT = ('run_id', 'attempt')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L36-L36)

## particula.remote._colab.SUPPORTED

*attribute* · *module attribute*

```python
SUPPORTED = {'capabilities': (), 'operations': (), 'sessions': ('profile'), 'plan': ('job', 'profile'), 'estimate': ('job', 'profile'), 'validate': ('job', 'profile'), 'submit': ('job', 'profile', 'plan_sha256'), 'lookup': ('submission_id'), 'runs': (), 'status': ATTEMPT, 'outputs': ATTEMPT, 'reconcile': ATTEMPT, 'release': ATTEMPT, 'analyze': ('job', 'profile', 'plan_sha256', *ATTEMPT), 'fetch': ATTEMPT, 'persist': (*ATTEMPT, 'to')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L37-L54)

## particula.remote._colab._admit

*function*

```python
def _admit(root: Path, operation: str, args: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L908-L966)

## particula.remote._colab._allocate

*function*

```python
def _allocate(cli: Colab, status: dict, attempt: Path) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L352-L381)

## particula.remote._colab._arguments

*function*

```python
def _arguments(operation: str, args: dict) -> set[str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L969-L992)

## particula.remote._colab._attempt_release

*function*

```python
def _attempt_release(cli: Colab, status: dict) -> None
```

Record teardown errors separately from the study outcome.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L458-L470)

## particula.remote._colab._bind

*function*

```python
def _bind(attempt: Path, status: dict, endpoint: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L301-L304)

## particula.remote._colab._binding

*function*

```python
def _binding(status: dict, endpoint: str) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L293-L298)

## particula.remote._colab._check_active

*function*

```python
def _check_active(root: Path, key: str, *, owner: dict | None = None) -> bool
```

Block unknown work. Only cleanup may independently confirm absence.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L872-L892)

## particula.remote._colab._check_deadline

*function*

```python
def _check_deadline(profile: dict) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L709-L714)

## particula.remote._colab._check_keep

*function*

```python
def _check_keep(cli: Colab | None, status: dict, attempt: Path, evidence_error: str | None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L222-L237)

## particula.remote._colab._cleanup

*function*

```python
def _cleanup(cli: Colab, run: dict, status: dict) -> None
```

Grant every keep against fresh terms after export or recovery.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L607-L643)

## particula.remote._colab._confirm_absence

*function*

```python
def _confirm_absence(cli: Colab, status: dict) -> None
```

Settle cleanup by discovery alone, never by attempting a stop.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L895-L905)

## particula.remote._colab._control

*function*

```python
def _control(root: Path, key: str, operation: str, args: dict) -> dict
```

Retain the reserved reference if a recovery update fails.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L1108-L1155)

## particula.remote._colab._exclusive

*function*

```python
def _exclusive(root: Path) -> Iterator[None]
```

Serialize mutations, releasing the lock automatically on client death.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L57-L72)

## particula.remote._colab._finish

*function*

```python
def _finish(cli: Colab, run: dict, status: dict, attempt: Path) -> None
```

Publish execution and export state before relinquishing the runtime.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L598-L604)

## particula.remote._colab._gone

*function*

```python
def _gone(status: dict, usage: dict) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L396-L406)

## particula.remote._colab._load

*function*

```python
def _load(root: Path, key: str) -> tuple[dict, dict, Path]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L94-L160)

## particula.remote._colab._operate

*function*

```python
def _operate(cli: Colab, run: dict, status: dict, attempt: Path, paths: tuple[Path, Path]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L646-L706)

## particula.remote._colab._proposal

*function*

```python
def _proposal(root: Path, paths: tuple[Path, Path], args: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L792-L853)

## particula.remote._colab._read_release_marker

*function*

```python
def _read_release_marker(path: Path, binding: dict, status: dict) -> None
```

Keep marker faults separate from the validated runtime binding.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L79-L91)

## particula.remote._colab._recover

*function*

```python
def _recover(cli: Colab, run: dict, status: dict, attempt: Path, confirm_gone: bool) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L507-L561)

## particula.remote._colab._reference

*function*

```python
def _reference(root: Path, status: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L264-L290)

## particula.remote._colab._release

*function*

```python
def _release(cli: Colab, status: dict) -> None
```

Never use a friendly name as the stop selector.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L409-L455)

## particula.remote._colab._remote

*function*

```python
def _remote(run: dict) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L75-L76)

## particula.remote._colab._report

*function*

```python
def _report(root: Path, run: dict, status: dict, attempt: Path, *, outputs: bool = False, persist_recovery: bool = False, cli: Colab | None = None) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L163-L212)

## particula.remote._colab._request_release

*function*

```python
def _request_release(cli: Colab, status: dict, attempt: Path) -> bool
```

Attempt teardown and report whether the intent was saved first.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L1077-L1105)

## particula.remote._colab._reserve

*function*

```python
def _reserve(root: Path, proposal: dict, usage: dict) -> tuple[dict, dict, Path]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L307-L349)

## particula.remote._colab._resume_export

*function*

```python
def _resume_export(cli: Colab, run: dict, status: dict, attempt: Path) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L564-L586)

## particula.remote._colab._retention

*function*

```python
def _retention(root: Path, run: dict, status: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L215-L219)

## particula.remote._colab._session

*function*

```python
def _session(root: Path, run: dict, status: dict) -> dict
```

Children borrow the original binding, never its release authority.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L717-L729)

## particula.remote._colab._settle_owned

*function*

```python
def _settle_owned(cli: Colab, run: dict, status: dict, attempt: Path) -> None
```

Finish an interrupted export or check proof for a requested keep.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L473-L504)

## particula.remote._colab._source

*function*

```python
def _source(root: Path, run: dict, status: dict) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L732-L743)

## particula.remote._colab._status_failure

*function*

```python
def _status_failure(root: Path, status: dict) -> dict
```

Keep recovery instructions for an unconfirmed local update.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L240-L261)

## particula.remote._colab._transfer

*function*

```python
def _transfer(root: Path, key: str, args: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L746-L789)

## particula.remote._colab._uncertain

*function*

```python
def _uncertain(status: dict) -> bool
```

Do not infer death from a lost SSH command or a missing receipt.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L589-L595)

## particula.remote._colab._usage_window

*function*

```python
def _usage_window(before: dict, reading: dict) -> dict
```

Describe a change in rounded account readings, never a job bill.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L384-L393)

## particula.remote._colab._window

*function*

```python
def _window(proposal: dict) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L856-L869)

## particula.remote._colab.dispatch

*function*

```python
def dispatch(root: Path, operation: str, args: dict, operations: list[str]) -> dict
```

Serve offline operations and explicit provider actions separately.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab.py#L995-L1074)
