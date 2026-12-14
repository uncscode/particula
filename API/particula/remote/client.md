# particula.remote.client

*module*

Shared Python and CLI operations for the private local and Colab targets.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L1-L1)

## particula.remote.client.DEFAULT_ROOT

*attribute* · *module attribute*

```python
DEFAULT_ROOT = '.artifacts/remote-compute'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L22-L22)

## particula.remote.client.RESERVED

*attribute* · *module attribute*

```python
RESERVED = ('validate', 'upload', 'queue', 'sessions', 'analyze', 'cancel', 'retry', 'reconcile', 'persist', 'release')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L36-L47)

## particula.remote.client.SUPPORTED

*attribute* · *module attribute*

```python
SUPPORTED = {'capabilities': (), 'operations': (), 'plan': ('job'), 'estimate': ('job'), 'submit': ('job', 'plan_sha256'), 'lookup': ('submission_id'), 'runs': (), 'status': ('run_id', 'attempt'), 'logs': ('run_id', 'attempt'), 'outputs': ('run_id', 'attempt'), 'fetch': ('run_id', 'attempt')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L23-L35)

## particula.remote.client.ComputeClient

*class*

```python
class ComputeClient
```

Plan, submit and inspect private jobs using versioned JSON responses.

A store belongs to one local OS account and machine. Keep the store
private and retain it for as long as submission recovery is needed.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L174-L271)

### particula.remote.client.ComputeClient._alias

*attribute* · *instance attribute*

```python
_alias = _local.configured_alias(root, self.root)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L192-L192)

### particula.remote.client.ComputeClient.root

*attribute* · *instance attribute*

```python
root = resolve_store(root)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L191-L191)

### particula.remote.client.ComputeClient.__init__

*method*

```python
def __init__(root: str | Path = DEFAULT_ROOT)
```

Select a run store without creating it.

**Parameters**

- `root` (`str | Path`) (default: `DEFAULT_ROOT`) — Local store path, resolved relative to the caller.

**Raises**

- `OSError` — The store path cannot be resolved, for example
because of a symlink loop or an ambiguous Windows store.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L181-L192)

### particula.remote.client.ComputeClient.request

*method*

```python
def request(operation: str, *, target: str = 'local', **options: object) -> dict
```

Perform one operation synchronously.

**Parameters**

- `operation` (`str`) — See the supported list returned by 'capabilities'.
- `target` (`str`) (default: `'local'`) — Use 'local' (default) or the opt-in 'colab' target.
- `**options` (`object`) (default: `{}`) — Pass job (JSON path) for plan, estimate or submit. Submit also requires plan_sha256 and, for a reviewed private script, trust_script=True. Lookup takes submission_id. Status, logs, outputs and fetch take run_id and attempt. Local logs accept limit in bytes (1 to 65536, default 4096). Colab job operations also take a profile path and optional keep_session. Validate and sessions contact the provider. Reconcile and release take run_id and attempt. Reconcile accepts confirm_gone after manual assignment inspection.

**Returns**

- (`dict`) — Version 1 envelope with ok, operation and result or structured
- (`dict`) — error. A failed attempt or final status write error includes
- (`dict`) — the reserved attempt reference.
- (`dict`) — A rejection before reservation creates no attempt.
- (`dict`) — Submit reports an error for an unknown attempt. Lookup and
- (`dict`) — status remain available to inspect the reservation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L194-L271)

## particula.remote.client._capabilities

*function*

```python
def _capabilities() -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L50-L66)

## particula.remote.client._colab_response

*function*

```python
def _colab_response(operation: str, result: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L124-L171)

## particula.remote.client._dispatch

*function*

```python
def _dispatch(root: Path, operation: str, args: dict, alias: str | None) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L69-L112)

## particula.remote.client._error

*function*

```python
def _error(operation: str, code: str, message: str) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L115-L121)
