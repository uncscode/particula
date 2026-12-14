# particula.remote.client

*module*

Shared Python and CLI operations for the private foreground targets.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L1-L1)

## particula.remote.client.DEFAULT_ROOT

*attribute* · *module attribute*

```python
DEFAULT_ROOT = '.artifacts/remote-compute'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L23-L23)

## particula.remote.client.RESERVED

*attribute* · *module attribute*

```python
RESERVED = ('validate', 'upload', 'queue', 'sessions', 'cancel', 'retry', 'reconcile', 'release')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L39-L48)

## particula.remote.client.SUPPORTED

*attribute* · *module attribute*

```python
SUPPORTED = {'capabilities': (), 'operations': (), 'plan': ('job'), 'estimate': ('job'), 'submit': ('job', 'plan_sha256'), 'lookup': ('submission_id'), 'runs': (), 'status': ('run_id', 'attempt'), 'logs': ('run_id', 'attempt'), 'outputs': ('run_id', 'attempt'), 'fetch': ('run_id', 'attempt'), 'analyze': ('job', 'run_id', 'attempt', 'plan_sha256'), 'persist': ('run_id', 'attempt', 'to')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L24-L38)

## particula.remote.client.ComputeClient

*class*

```python
class ComputeClient
```

Plan, submit and inspect private jobs using versioned JSON responses.

A store belongs to one local OS account and machine. Keep the store
private and retain it for as long as submission recovery is needed.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L251-L354)

### particula.remote.client.ComputeClient._alias

*attribute* · *instance attribute*

```python
_alias = _local.configured_alias(root, self.root)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L269-L269)

### particula.remote.client.ComputeClient.root

*attribute* · *instance attribute*

```python
root = resolve_store(root)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L268-L268)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L258-L269)

### particula.remote.client.ComputeClient.request

*method*

```python
def request(operation: str, *, target: str = 'local', **options: object) -> dict
```

Perform one operation synchronously.

**Parameters**

- `operation` (`str`) — See the supported list returned by 'capabilities'.
- `target` (`str`) (default: `'local'`) — Use 'local' (default), 'ssh' or experimental 'colab'.
- `**options` (`object`) (default: `{}`) — Pass job (JSON path) for plan, estimate or submit. Submit also requires plan_sha256 and, for a reviewed private script, trust_script=True. Lookup takes submission_id. Status, logs, outputs and fetch take run_id and attempt. Local logs accept limit in bytes (1 to 65536, default 4096). Plan a child script with the parent run_id and attempt, then use analyze with the same options, plan_sha256 and trust_script=True. Remote jobs also take a profile path. Fetch accepts only (list of names), overwrite (bool) and from_store (previously verified absolute directory). A stored fetch verifies the archived product and writes a download without repairing the original work files. Persist requires to (a separate, operator-managed directory) and accepts only and optional expires_unix (UTC seconds). Colab job operations accept selective (bool) and optional keep_session. Validate and sessions contact the provider. Reconcile and release take run_id and attempt. Reconcile accepts confirm_gone after manual assignment inspection.

**Returns**

- (`dict`) — Version 1 envelope with ok, operation and result or structured
- (`dict`) — error. A failed attempt or final status write error includes
- (`dict`) — the reserved attempt reference.
- (`dict`) — A rejection before reservation creates no attempt.
- (`dict`) — Submit reports an error for an unknown attempt. Lookup and
- (`dict`) — status remain available to inspect the reservation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L271-L354)

## particula.remote.client._capabilities

*function*

```python
def _capabilities() -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L51-L67)

## particula.remote.client._colab_response

*function*

```python
def _colab_response(operation: str, result: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L169-L216)

## particula.remote.client._dispatch

*function*

```python
def _dispatch(root: Path, operation: str, args: dict, alias: str | None) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L70-L121)

## particula.remote.client._error

*function*

```python
def _error(operation: str, code: str, message: str) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L160-L166)

## particula.remote.client._inspect

*function*

```python
def _inspect(root: Path, operation: str, args: dict, alias: str | None) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L124-L157)

## particula.remote.client._response

*function*

```python
def _response(operation: str, result: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L219-L248)
