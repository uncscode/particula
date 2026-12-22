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

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh_worker.py#L144-L178)

## particula.remote._ssh_worker._launch

*function*

```python
def _launch(attempt: Path, base: Path, message: dict) -> None
```

Claim admission once, separating refusal from ambiguous execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh_worker.py#L121-L141)

## particula.remote._ssh_worker._probe

*function*

```python
def _probe(profile: dict, base: Path, message: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh_worker.py#L69-L92)

## particula.remote._ssh_worker._unstarted

*function*

```python
def _unstarted(attempt: Path) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh_worker.py#L110-L118)

## particula.remote._ssh_worker.dispatch

*function*

```python
def dispatch(message: dict) -> dict
```

Prepare once, run once, or read receipts without re-launching.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh_worker.py#L181-L222)

## particula.remote._ssh_worker.main

*function*

```python
def main() -> None
```

Emit one bounded protocol reply without forwarding study streams.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh_worker.py#L225-L235)

## particula.remote._ssh_worker.profile_terms

*function*

```python
def profile_terms(profile: dict, *, stored: bool = False) -> dict
```

Accept an operator-configured alias and simple absolute POSIX path.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh_worker.py#L32-L66)

## particula.remote._ssh_worker.rejection

*function*

```python
def rejection(request: dict, code: str) -> dict
```

Bind a pre-start check failure to this exact reservation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ssh_worker.py#L95-L107)
