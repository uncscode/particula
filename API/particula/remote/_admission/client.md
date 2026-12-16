# particula.remote._admission.client

*module*

Local loopback client for the restricted SSH command, with no SSH access.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/client.py#L1-L1)

## particula.remote._admission.client._OPTIONS

*attribute* · *module attribute*

```python
_OPTIONS = {'capabilities': (), 'operations': (), 'plan': ('job'), 'estimate': ('job'), 'validate': ('job'), 'upload': APPROVAL, 'submit': APPROVAL, 'analyze': APPROVAL, 'runs': (), 'artifacts': (), 'lookup': ('submission_id'), 'cancel': ATTEMPT, 'status': ATTEMPT, 'logs': (*ATTEMPT, 'limit'), 'outputs': ATTEMPT, 'fetch': (*ATTEMPT, 'only')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/client.py#L36-L53)

## particula.remote._admission.client._OWNER

*attribute* · *module attribute*

```python
_OWNER = 'fixture'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/client.py#L35-L35)

## particula.remote._admission.client._bundle

*function*

```python
def _bundle(root, endpoint, path)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/client.py#L84-L108)

## particula.remote._admission.client._check_runs

*function*

```python
def _check_runs(result, approved, saved)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/client.py#L246-L259)

## particula.remote._admission.client._download

*function*

```python
def _download(command, ref, item, scientific)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/client.py#L262-L296)

## particula.remote._admission.client._fetch

*function*

```python
def _fetch(command, run_id, attempt, only)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/client.py#L299-L324)

## particula.remote._admission.client._job

*function*

```python
def _job(command, path, op, approved, content, args)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/client.py#L212-L243)

## particula.remote._admission.client._key

*function*

```python
def _key(approved)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/client.py#L134-L139)

## particula.remote._admission.client._lookup

*function*

```python
def _lookup(path, endpoint, submission, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/client.py#L202-L209)

## particula.remote._admission.client._read

*function*

```python
def _read(path, limit)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/client.py#L77-L81)

## particula.remote._admission.client._record

*function*

```python
def _record(db, key)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/client.py#L142-L148)

## particula.remote._admission.client._request

*function*

```python
def _request(command, op, **args)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/client.py#L56-L74)

## particula.remote._admission.client._request_record

*function*

```python
def _request_record(path, approved, bindings=None)
```

Finalize only a matching pending plan, or read a completed request.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/client.py#L174-L199)

## particula.remote._admission.client._require_complete

*function*

```python
def _require_complete(saved)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/client.py#L166-L171)

## particula.remote._admission.client._reserve

*function*

```python
def _reserve(path, approved)
```

Commit the plan and release the write lock before the first frame.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/client.py#L151-L163)

## particula.remote._admission.client._upload

*function*

```python
def _upload(command, approval, role, data)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/client.py#L111-L131)

## particula.remote._admission.client.dispatch

*function*

```python
def dispatch(root: Path, op: str, args: dict)
```

Use a single synthetic identity and local store, never a host profile.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/client.py#L327-L382)
