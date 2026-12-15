# particula.remote._ssh

*module*

Direct, foreground SSH with an externally managed host and rsync.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L1-L1)

## particula.remote._ssh._COMMAND

*attribute* · *module attribute*

```python
_COMMAND = 'python3 -I -B -m particula.remote._ssh_worker'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L55-L55)

## particula.remote._ssh._IDS

*attribute* · *module attribute*

```python
_IDS = ('run_id', 'attempt')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L35-L35)

## particula.remote._ssh._JOB

*attribute* · *module attribute*

```python
_JOB = ('job', 'profile')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L36-L36)

## particula.remote._ssh._SSH

*attribute* · *module attribute*

```python
_SSH = ['ssh', '-oBatchMode=yes', '-oStrictHostKeyChecking=yes']
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L54-L54)

## particula.remote._ssh._SUPPORTED

*attribute* · *module attribute*

```python
_SUPPORTED = {'capabilities': (), 'operations': (), 'plan': _JOB, 'estimate': _JOB, 'validate': _JOB, 'submit': (*_JOB, 'plan_sha256'), 'analyze': (*_JOB, 'plan_sha256', *_IDS), 'lookup': ('submission_id'), 'runs': (), 'status': _IDS, 'logs': _IDS, 'outputs': _IDS, 'reconcile': _IDS, 'fetch': _IDS, 'persist': (*_IDS, 'to')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L37-L53)

## particula.remote._ssh._call

*function*

```python
def _call(argv: list[str], data: bytes = b'', timeout: int = 120) -> bytes
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L58-L68)

## particula.remote._ssh._complete

*function*

```python
def _complete(run: dict, status: dict, attempt: Path, records: dict) -> None
```

Commit only checked evidence, retaining the original completion.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L290-L333)

## particula.remote._ssh._control

*function*

```python
def _control(run: dict, action: str) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L87-L102)

## particula.remote._ssh._exchange

*function*

```python
def _exchange(alias: str, command: str, message: dict, timeout: int = 120) -> dict
```

Bind the installed SSH endpoint's reply to the exact request.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L105-L143)

## particula.remote._ssh._inspect

*function*

```python
def _inspect(root: Path, operation: str, args: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L506-L532)

## particula.remote._ssh._inventory

*function*

```python
def _inventory(run: dict, status: dict, attempt: Path) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L236-L247)

## particula.remote._ssh._load

*function*

```python
def _load(root: Path, key: str, *, target: str = 'ssh') -> tuple[dict, dict, Path]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L157-L208)

## particula.remote._ssh._logs

*function*

```python
def _logs(run: dict, status: dict, attempt: Path) -> dict
```

Read verified local logs without inspecting the original host.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L488-L503)

## particula.remote._ssh._products

*function*

```python
def _products(run, status, attempt, operation, args, control)
```

Retrieve only approved products after rechecking source evidence.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L535-L562)

## particula.remote._ssh._proposal

*function*

```python
def _proposal(root: Path, args: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L250-L287)

## particula.remote._ssh._remote

*function*

```python
def _remote(run: dict) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L146-L148)

## particula.remote._ssh._request

*function*

```python
def _request(run: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L71-L84)

## particula.remote._ssh._rsync

*function*

```python
def _rsync(run: dict, filename: str, local: Path, *, upload: bool) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L151-L154)

## particula.remote._ssh._save_diagnostics

*function*

```python
def _save_diagnostics(run: dict, status: dict, attempt: Path, records: dict | None = None) -> None
```

Save optional logs from a reply or retry on explicit reconciliation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L425-L485)

## particula.remote._ssh._settle_cached

*function*

```python
def _settle_cached(run: dict, status: dict, attempt: Path) -> None
```

Save the verified outcome before trying to recover missing logs.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L418-L422)

## particula.remote._ssh._submit

*function*

```python
def _submit(root: Path, args: dict, proposal: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L336-L415)

## particula.remote._ssh._terminal

*function*

```python
def _terminal(run: dict, status: dict, folder: Path) -> dict
```

Validate a live or cached worker reply without changing the store.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L211-L233)

## particula.remote._ssh.dispatch

*function*

```python
def dispatch(root: Path, operation: str, args: dict, operations: list[str]) -> dict
```

Select the private target without provisioning or stopping any VM.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L565-L619)
