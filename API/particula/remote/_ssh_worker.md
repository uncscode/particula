# particula.remote._ssh_worker

*module*

Fixed stdin/stdout entry point installed on a private Linux host.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh_worker.py#L1-L1)

## particula.remote._ssh_worker._evidence

*function*

```python
def _evidence(attempt: Path, *, include_logs: bool = True) -> dict
```

Return mandatory outcome records even when logs are unavailable.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh_worker.py#L153-L187)

## particula.remote._ssh_worker._launch

*function*

```python
def _launch(attempt: Path, base: Path, message: dict) -> None
```

Claim admission once, separating refusal from ambiguous execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh_worker.py#L130-L150)

## particula.remote._ssh_worker._probe

*function*

```python
def _probe(profile: dict, base: Path, message: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh_worker.py#L78-L101)

## particula.remote._ssh_worker._unstarted

*function*

```python
def _unstarted(attempt: Path) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh_worker.py#L119-L127)

## particula.remote._ssh_worker.dispatch

*function*

```python
def dispatch(message: dict) -> dict
```

Prepare once, run once, or read receipts without re-launching.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh_worker.py#L190-L231)

## particula.remote._ssh_worker.main

*function*

```python
def main() -> None
```

Emit one bounded protocol reply without forwarding study streams.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh_worker.py#L234-L244)

## particula.remote._ssh_worker.profile_terms

*function*

```python
def profile_terms(profile: dict) -> dict
```

Accept an operator-configured alias and simple absolute POSIX path.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh_worker.py#L32-L75)

## particula.remote._ssh_worker.rejection

*function*

```python
def rejection(request: dict, code: str) -> dict
```

Bind a pre-start check failure to this exact reservation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh_worker.py#L104-L116)
