# particula.remote._ssh

*module*

Direct, foreground SSH with an externally managed host and rsync.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L1-L1)

## particula.remote._ssh._AFTER_PREPARE

*attribute* · *module attribute*

```python
_AFTER_PREPARE = {'environment', 'observed', 'detail', 'started', 'started_at', 'finished_at', 'exit_status', 'completion_sha256', 'manifest_sha256'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L38-L48)

## particula.remote._ssh._COMMAND

*attribute* · *module attribute*

```python
_COMMAND = 'python3 -I -B -m particula.remote._ssh_worker'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L74-L74)

## particula.remote._ssh._COMPLETION_FILES

*attribute* · *module attribute*

```python
_COMPLETION_FILES = ('start.json', 'completion.json', 'outputs.json', 'receipt.json')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L49-L54)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L55-L55)

## particula.remote._ssh._LAUNCH_PHASES

*attribute* · *module attribute*

```python
_LAUNCH_PHASES = ('running', 'complete')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L37-L37)

## particula.remote._ssh._OFFLINE_READS

*attribute* · *module attribute*

```python
_OFFLINE_READS = {'runs', 'lookup', 'status', 'outputs', 'logs'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L36-L36)

## particula.remote._ssh._SSH

*attribute* · *module attribute*

```python
_SSH = ['ssh', '-oBatchMode=yes', '-oStrictHostKeyChecking=yes']
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L73-L73)

## particula.remote._ssh._SUPPORTED

*attribute* · *module attribute*

```python
_SUPPORTED = {'capabilities': (), 'operations': (), 'plan': _JOB, 'estimate': _JOB, 'validate': _JOB, 'submit': (*_JOB, 'plan_sha256'), 'analyze': (*_JOB, 'plan_sha256', *_IDS), 'lookup': ('submission_id'), 'runs': (), 'status': _IDS, 'logs': _IDS, 'outputs': _IDS, 'reconcile': _IDS, 'fetch': _IDS, 'persist': (*_IDS, 'to')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L56-L72)

## particula.remote._ssh._call

*function*

```python
def _call(argv: list[str], data: bytes = b'', timeout: int = 120) -> bytes
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L77-L87)

## particula.remote._ssh._check_stored_pins

*function*

```python
def _check_stored_pins(run: dict, status: dict, attempt: Path) -> None
```

Bind saved versions and code to the original reservation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L176-L211)

## particula.remote._ssh._complete

*function*

```python
def _complete(run: dict, status: dict, attempt: Path, records: dict) -> None
```

Commit only checked evidence, retaining the original completion.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L344-L382)

## particula.remote._ssh._control

*function*

```python
def _control(run: dict, action: str) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L106-L121)

## particula.remote._ssh._exchange

*function*

```python
def _exchange(alias: str, command: str, message: dict, timeout: int = 120) -> dict
```

Bind the installed SSH endpoint's reply to the exact request.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L124-L162)

## particula.remote._ssh._inspect

*function*

```python
def _inspect(root: Path, operation: str, args: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L562-L592)

## particula.remote._ssh._inventory

*function*

```python
def _inventory(run: dict, status: dict, attempt: Path) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L290-L301)

## particula.remote._ssh._listed_status

*function*

```python
def _listed_status(root: Path, key: str) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L555-L559)

## particula.remote._ssh._load

*function*

```python
def _load(root: Path, key: str, *, target: str = 'ssh', stored: bool = False) -> tuple[dict, dict, Path]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L214-L262)

## particula.remote._ssh._logs

*function*

```python
def _logs(run: dict, status: dict, attempt: Path) -> dict
```

Read verified local logs without inspecting the original host.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L537-L552)

## particula.remote._ssh._products

*function*

```python
def _products(run, status, attempt, operation, args, control)
```

Retrieve only approved products after rechecking source evidence.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L595-L622)

## particula.remote._ssh._proposal

*function*

```python
def _proposal(root: Path, args: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L304-L341)

## particula.remote._ssh._remote

*function*

```python
def _remote(run: dict) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L165-L167)

## particula.remote._ssh._request

*function*

```python
def _request(run: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L90-L103)

## particula.remote._ssh._rsync

*function*

```python
def _rsync(run: dict, filename: str, local: Path, *, upload: bool) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L170-L173)

## particula.remote._ssh._save_diagnostics

*function*

```python
def _save_diagnostics(run: dict, status: dict, attempt: Path, records: dict | None = None) -> None
```

Save optional logs from a reply or retry on explicit reconciliation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L474-L534)

## particula.remote._ssh._settle_cached

*function*

```python
def _settle_cached(run: dict, status: dict, attempt: Path) -> None
```

Save the verified outcome before trying to recover missing logs.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L467-L471)

## particula.remote._ssh._submit

*function*

```python
def _submit(root: Path, args: dict, proposal: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L385-L464)

## particula.remote._ssh._terminal

*function*

```python
def _terminal(run: dict, status: dict, folder: Path) -> dict
```

Validate a live or cached worker reply without changing the store.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L265-L287)

## particula.remote._ssh.dispatch

*function*

```python
def dispatch(root: Path, operation: str, args: dict, operations: list[str]) -> dict
```

Select the private target without provisioning or stopping any VM.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh.py#L625-L680)
