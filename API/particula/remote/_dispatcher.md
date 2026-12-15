# particula.remote._dispatcher

*module*

Lease one dispatcher, fence launches and reconcile confirmed exits.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L1-L1)

## particula.remote._dispatcher._active

*function*

```python
def _active(db)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L449-L452)

## particula.remote._dispatcher._blocked

*function*

```python
def _blocked(root, row)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L464-L480)

## particula.remote._dispatcher._check_intent

*function*

```python
def _check_intent(path, row, device, receipt_sha256)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L147-L155)

## particula.remote._dispatcher._clean_claim

*function*

```python
def _clean_claim(row, path)
```

Registration must precede preparation, launch and every outcome.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L275-L299)

## particula.remote._dispatcher._finish

*function*

```python
def _finish(db, row, *, failure=None, code=None, device=None, receipt=None, audit=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L73-L110)

## particula.remote._dispatcher._grant_consistent

*function*

```python
def _grant_consistent(row, path)
```

Only a child released after group registration can observe a device.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L113-L117)

## particula.remote._dispatcher._interrupted_success

*function*

```python
def _interrupted_success(root, row, path)
```

Resume publication only from an independent, matching WAL binding.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L343-L374)

## particula.remote._dispatcher._launch

*function*

```python
def _launch(root, profile, row, fd)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L43-L62)

## particula.remote._dispatcher._lock

*function*

```python
def _lock(path: Path)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L25-L40)

## particula.remote._dispatcher._proof

*function*

```python
def _proof(root, row, *, recover_success=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L158-L251)

## particula.remote._dispatcher._reap

*function*

```python
def _reap(children)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L455-L461)

## particula.remote._dispatcher._recover

*function*

```python
def _recover(db, root, row, *, audit=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L438-L446)

## particula.remote._dispatcher._resolve

*function*

```python
def _resolve(db, root, profile, row, reason)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L377-L408)

## particula.remote._dispatcher._restore_binding

*function*

```python
def _restore_binding(db, root, row)
```

Restore a missing WAL pin from the supervisor's pre-commit proof.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L411-L435)

## particula.remote._dispatcher._resume_claim

*function*

```python
def _resume_claim(db, root, profile, row, fd, start, retire)
```

Retire or reuse an unregistered claim under its exclusive lease.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L302-L310)

## particula.remote._dispatcher._step

*function*

```python
def _step(db, root, profile, children, launched)
```

Reconcile current leases, then claim as much eligible work as fits.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L483-L505)

## particula.remote._dispatcher._unknown

*function*

```python
def _unknown(db, row)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L65-L70)

## particula.remote._dispatcher._vacant

*function*

```python
def _vacant(row)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L254-L272)

## particula.remote._dispatcher._valid_failure

*function*

```python
def _valid_failure(row, reason, code, device)
```

Match the combinations the supervisor can actually publish.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L120-L144)

## particula.remote._dispatcher.dispatch

*function*

```python
def dispatch(db, root, profile, *, serve=False)
```

Dispatch in the foreground until interrupted or blocked.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L508-L539)

## particula.remote._dispatcher.reconcile

*function*

```python
def reconcile(db, root, profile, row, *, start=False, retire=False, reason=None)
```

Only an exclusive launch owner can retire a claim or confirm exit.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_dispatcher.py#L313-L340)
