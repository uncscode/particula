# particula.remote._slurm

*module*

Private Slurm jobs over SSH, with offline recovery by submission ID.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L1-L1)

## particula.remote._slurm._COMMAND

*attribute* · *module attribute*

```python
_COMMAND = 'python3 -I -B -m particula.remote._slurm_site'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L39-L39)

## particula.remote._slurm._IDS

*attribute* · *module attribute*

```python
_IDS = {'run_id', 'attempt'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L40-L40)

## particula.remote._slurm._REQUIRED

*attribute* · *module attribute*

```python
_REQUIRED = {: _SWEEPS, : {op: set(fields) - {'profile'} for (op, fields) in _ssh._SUPPORTED.items()}, 'cancel': _IDS | {'job_id'}}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L47-L51)

## particula.remote._slurm._SWEEPS

*attribute* · *module attribute*

```python
_SWEEPS = {'plan-sweep': {'job'}, 'pilot': {'job', 'plan_sha256'}, 'extend': {'sweep_id', 'attempt', 'plan_sha256'}, 'sweep': {'sweep_id'}}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L41-L46)

## particula.remote._slurm._TERMINAL

*attribute* · *module attribute*

```python
_TERMINAL = {'succeeded', 'failed', 'cancelled'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L52-L52)

## particula.remote._slurm._batch

*function*

```python
def _batch(root, plans, keys, pending, approval, journal)
```

Pin all attempts before publishing even the first array child.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L267-L314)

## particula.remote._slurm._bind

*function*

```python
def _bind(status, job)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L253-L264)

## particula.remote._slurm._cached

*function*

```python
def _cached(run, status, path)
```

Recover only a pinned terminal reply, without writing or polling.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L506-L532)

## particula.remote._slurm._check_available

*function*

```python
def _check_available(run, status, path, hashes)
```

Partial evidence can contradict a pin, never establish a new one.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L674-L711)

## particula.remote._slurm._contact

*function*

```python
def _contact(run, status, action, cancel=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L420-L431)

## particula.remote._slurm._execution

*function*

```python
def _execution(run, status, execution, *, rejected=False)
```

Validate the actual allocation, including when reopening local proof.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L434-L489)

## particula.remote._slurm._finish

*function*

```python
def _finish(run, status, path, reply)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L564-L636)

## particula.remote._slurm._initial

*function*

```python
def _initial(batch, index, run)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L182-L201)

## particula.remote._slurm._inspect

*function*

```python
def _inspect(root, profile, op, args)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L862-L899)

## particula.remote._slurm._job

*function*

```python
def _job(root, profile, op, args)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L902-L935)

## particula.remote._slurm._load

*function*

```python
def _load(root, profile, key, attempt=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L120-L179)

## particula.remote._slurm._local_start_digest

*function*

```python
def _local_start_digest(run, path, checksum)
```

Compare pre-release starts without publishing a speculative hash.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L657-L671)

## particula.remote._slurm._observe

*function*

```python
def _observe(run, status, path, reply)
```

Ignore expired history for pinned records, but honor fresh conflicts.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L714-L749)

## particula.remote._slurm._outcome

*function*

```python
def _outcome(status, succeeded)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L492-L503)

## particula.remote._slurm._pending

*function*

```python
def _pending(root, run)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L220-L221)

## particula.remote._slurm._plan_job

*function*

```python
def _plan_job(root, profile, job, files, code, **fields)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L61-L97)

## particula.remote._slurm._progress

*function*

```python
def _progress(run, status, reply)
```

Save non-execution outcomes without claiming a cancellation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L752-L790)

## particula.remote._slurm._proposal

*function*

```python
def _proposal(root, profile, args)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L100-L117)

## particula.remote._slurm._publish

*function*

```python
def _publish(status, path)
```

Retry only the local status write. Keep the authoritative reply.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L408-L417)

## particula.remote._slurm._refresh

*function*

```python
def _refresh(run, status, path, op, args)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L810-L859)

## particula.remote._slurm._request_cancel

*function*

```python
def _request_cancel(status, path, job_id)
```

Refuse stale caller IDs and locally known completions before contact.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L793-L807)

## particula.remote._slurm._reserve

*function*

```python
def _reserve(root, batch, index, run, files)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L204-L217)

## particula.remote._slurm._send

*function*

```python
def _send(profile, action, **fields)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L55-L58)

## particula.remote._slurm._settle

*function*

```python
def _settle(run, status, path)
```

Persist a recovered outcome before any optional log refresh.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L639-L650)

## particula.remote._slurm._stage

*function*

```python
def _stage(root, batch, requests, reservations, runs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L224-L250)

## particula.remote._slurm._start_digest

*function*

```python
def _start_digest(run, completion)
```

Derive the canonical start, including the timestamp's JSON encoding.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L535-L548)

## particula.remote._slurm._submission_code

*function*

```python
def _submission_code(error)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L402-L405)

## particula.remote._slurm._submit

*function*

```python
def _submit(root, plans, sources, recheck, *, approval=None)
```

Reserve every task under the store lock before any remote contact.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L317-L399)

## particula.remote._slurm._valid_hash

*function*

```python
def _valid_hash(value)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L653-L654)

## particula.remote._slurm._verified_start

*function*

```python
def _verified_start(run, status, start, completion)
```

Match the complete start to both the worker outcome and any prior pin.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L551-L561)

## particula.remote._slurm.dispatch

*function*

```python
def dispatch(base: Path, operation: str, args: dict) -> dict
```

Run one Slurm operation with a private, persistent client store.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm.py#L938-L1018)
