# particula.remote.client

*module*

Shared Python and CLI operations for the private Compute targets.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L1-L1)

## particula.remote.client.DEFAULT_ROOT

*attribute* · *module attribute*

```python
DEFAULT_ROOT = '.artifacts/remote-compute'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L25-L25)

## particula.remote.client.RESERVED

*attribute* · *module attribute*

```python
RESERVED = ('validate', 'upload', 'queue', 'sessions', 'cancel', 'retry', 'reconcile', 'release')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L41-L50)

## particula.remote.client.SUPPORTED

*attribute* · *module attribute*

```python
SUPPORTED = {'capabilities': (), 'operations': (), 'plan': ('job'), 'estimate': ('job'), 'submit': ('job', 'plan_sha256'), 'lookup': ('submission_id'), 'runs': (), 'status': ('run_id', 'attempt'), 'logs': ('run_id', 'attempt'), 'outputs': ('run_id', 'attempt'), 'fetch': ('run_id', 'attempt'), 'analyze': ('job', 'run_id', 'attempt', 'plan_sha256'), 'persist': ('run_id', 'attempt', 'to')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L26-L40)

## particula.remote.client.ComputeClient

*class*

```python
class ComputeClient
```

Plan, submit and inspect private jobs using versioned JSON responses.

A store belongs to one local OS account and machine. Keep the store
private and retain it for as long as submission recovery is needed.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L321-L472)

### particula.remote.client.ComputeClient._alias

*attribute* · *instance attribute*

```python
_alias = _local.configured_alias(root, self.root)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L339-L339)

### particula.remote.client.ComputeClient.root

*attribute* · *instance attribute*

```python
root = resolve_store(root)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L338-L338)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L328-L339)

### particula.remote.client.ComputeClient.request

*method*

```python
def request(operation: str, *, target: str = 'local', **options: object) -> dict
```

Perform one operation synchronously.

**Parameters**

- `operation` (`str`) — See the supported list returned by 'capabilities'.
- `target` (`str`) (default: `'local'`) — Use 'local' (default), 'ssh', 'slurm', 'worker' (Linux) or experimental 'colab'. On Linux 'shared-test' exercises only the offline restricted-command double. No profile, account, script or execution is supported.
- `**options` (`object`) (default: `{}`) — Pass job (JSON path) for plan, estimate or submit. Submit also requires plan_sha256 and, for a reviewed private script, trust_script=True. Lookup takes submission_id. Status, logs, outputs and fetch take run_id and attempt. Local logs accept limit in bytes (1 to 65536, default 4096). Plan a child script with the parent run_id and attempt, then use analyze with the same options, plan_sha256 and trust_script=True. Remote jobs also take a profile path. Fetch accepts only (list of names) and overwrite (bool). Foreground targets also accept from_store (previously verified absolute directory). Worker persist saves a verified copy, but worker fetch reads the original workspace and does not accept from_store. A stored fetch verifies the archived product and writes a download without repairing the original work files. Persist requires to (a separate, operator-managed directory) and accepts only and optional expires_unix (UTC seconds). Colab job operations accept selective (bool) and optional keep_session. Validate and sessions contact the provider. Reconcile and release take run_id and attempt. Reconcile accepts confirm_gone after manual assignment inspection. Worker operations use a pinned profile. Submit enqueues approved work. Run serve in a persistent foreground process or drain until idle. Use queue or runs to inspect reservations. Cancel, reconcile and resolve (with reason) require exact IDs. Retry requires the failed IDs, original approval, fresh submission_id and renewed script trust. For a worker matrix pass job to plan-sweep, then job and plan_sha256 to pilot. Inspect sweep by sweep_id. Extend with sweep_id, approved plan_sha256 and the reviewed successful pilot attempt. Slurm uses an approved profile for all operations except discovery. Submit once, then reconcile with run_id and attempt. Cancel also requires the exact job_id string (including the array index for a task). Slurm accepts the same plan-sweep, pilot, sweep and extend arguments as the worker. Set max_retries to zero. Extend submits one uniform recipe array. Runs lists only reservations matching the selected Slurm profile. For shared-test pass job to plan and validate. Use job and plan_sha256 for upload, then submit or analyze. Pin the parent inside an analysis job. Fetch requires only (a list of names) and returns synthetic JSON markers.

**Returns**

- (`dict`) — Version 1 envelope with ok, operation and result or structured
- (`dict`) — error. A failed attempt or final status write error includes
- (`dict`) — the reserved attempt reference.
- (`dict`) — A rejection before reservation creates no attempt.
- (`dict`) — Foreground submit reports an error for unknown attempts.
- (`dict`) — Slurm status write errors preserve the attempt and any known
- (`dict`) — scheduler ID. Check status_error and reconcile before proceeding.
- (`dict`) — Failed or uncertain Slurm pilot and extend submissions return
- (`dict`) — the full case report with their error. Read sweep offline.
- (`dict`) — Worker acceptance confirms queue admission only. On a worker
- (`dict`) — publication error, result identifies the last confirmed
- (`dict`) — reservation. Inspect lookup and sweep before resuming.
- (`dict`) — Status remains available to inspect the reservation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L341-L472)

## particula.remote.client._capabilities

*function*

```python
def _capabilities() -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L53-L69)

## particula.remote.client._colab_response

*function*

```python
def _colab_response(operation: str, result: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L171-L218)

## particula.remote.client._dispatch

*function*

```python
def _dispatch(root: Path, operation: str, args: dict, alias: str | None) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L72-L123)

## particula.remote.client._error

*function*

```python
def _error(operation: str, code: str, message: str) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L162-L168)

## particula.remote.client._inspect

*function*

```python
def _inspect(root: Path, operation: str, args: dict, alias: str | None) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L126-L159)

## particula.remote.client._linux_target

*function*

```python
def _linux_target(root: Path, target: str, operation: str, options: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L306-L318)

## particula.remote.client._response

*function*

```python
def _response(operation: str, result: dict) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L274-L303)

## particula.remote.client._slurm_response

*function*

```python
def _slurm_response(operation: str, result: dict) -> dict
```

Report the requested submission outcome alongside the whole sweep.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/client.py#L221-L271)
