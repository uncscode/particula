# particula.remote._worker

*module*

Public operation adapter for one private, explicitly selected worker.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker.py#L1-L1)

## particula.remote._worker._EXTRA

*attribute* · *module attribute*

```python
_EXTRA = {'plan': _IDS, 'estimate': _IDS, 'submit': {'trust_script'}, 'retry': {'trust_script'}, 'logs': {'limit'}, 'fetch': {'only', 'overwrite'}, 'persist': {'only', 'expires_unix'}}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker.py#L39-L47)

## particula.remote._worker._IDS

*attribute* · *module attribute*

```python
_IDS = {'run_id', 'attempt'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker.py#L11-L11)

## particula.remote._worker._REQUIRED

*attribute* · *module attribute*

```python
_REQUIRED = {: _SWEEPS, 'capabilities': set(), 'operations': set(), 'plan': {'job'}, 'estimate': {'job'}, 'submit': {'job', 'plan_sha256'}, 'analyze': _IDS | {'job', 'plan_sha256'}, 'lookup': {'submission_id'}, 'runs': set(), 'queue': set(), 'drain': set(), 'serve': set(), 'retry': _IDS | {'submission_id', 'plan_sha256'}, 'resolve': _IDS | {'reason'}, 'persist': _IDS | {'to'}, : {op: _IDS for op in ('status', 'reconcile', 'cancel', 'outputs', 'fetch', 'logs')}}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker.py#L18-L38)

## particula.remote._worker._SWEEPS

*attribute* · *module attribute*

```python
_SWEEPS = {'plan-sweep': {'job'}, 'pilot': {'job', 'plan_sha256'}, 'extend': {'sweep_id', 'attempt', 'plan_sha256'}, 'sweep': {'sweep_id'}}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker.py#L12-L17)

## particula.remote._worker._approval

*function*

```python
def _approval(plan, args)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker.py#L74-L84)

## particula.remote._worker._attempt

*function*

```python
def _attempt(db, root, op, args, profile)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker.py#L135-L163)

## particula.remote._worker._discovery

*function*

```python
def _discovery(root, op, args)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker.py#L166-L201)

## particula.remote._worker._inspect

*function*

```python
def _inspect(db, root, row, op, args)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker.py#L111-L132)

## particula.remote._worker._logs

*function*

```python
def _logs(path, limit)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker.py#L87-L108)

## particula.remote._worker._submit

*function*

```python
def _submit(root, op, args, profile)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker.py#L50-L71)

## particula.remote._worker.dispatch

*function*

```python
def dispatch(base: Path, op: str, args: dict) -> dict
```

Plan offline, enqueue once or act on one exact worker attempt.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_worker.py#L204-L247)
