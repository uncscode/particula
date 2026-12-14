# particula.remote

*module*

Private Compute client for Particula jobs.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/__init__.py#L1-L1)

## particula.remote.ComputeClient

*class*

```python
class ComputeClient
```

Re-exported from: `particula.remote.client`

Plan, submit and inspect private jobs using versioned JSON responses.

A store belongs to one local OS account and machine. Keep the store
private and retain it for as long as submission recovery is needed.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L174-L271)

### particula.remote.ComputeClient._alias

*attribute* · *instance attribute*

```python
_alias = _local.configured_alias(root, self.root)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L192-L192)

### particula.remote.ComputeClient.root

*attribute* · *instance attribute*

```python
root = resolve_store(root)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L191-L191)

### particula.remote.ComputeClient.__init__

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

### particula.remote.ComputeClient.request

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

**Modules**

- `particula.remote.__main__`
- `particula.remote._colab`
- `particula.remote._colab_bootstrap`
- `particula.remote._colab_cli`
- `particula.remote._colab_plan`
- `particula.remote._colab_transfer`
- `particula.remote._colab_worker`
- `particula.remote._evidence`
- `particula.remote._local`
- `particula.remote._plan`
- `particula.remote._records`
- `particula.remote._runner`
- `particula.remote.client`
