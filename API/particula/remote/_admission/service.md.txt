# particula.remote._admission.service

*module*

Restricted SSH original-command handler. No listener or SSH client.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/service.py#L1-L1)

## particula.remote._admission.service.RestrictedCommand

*class*

```python
class RestrictedCommand
```

Serve one framed request from an already authenticated SSH channel.

Only the trusted transport supplies the principal, mapping and original
command. Use a private database per endpoint and synthetic mappings only.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/service.py#L182-L284)

### particula.remote._admission.service.RestrictedCommand.database

*attribute* · *instance attribute*

```python
database = database
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/service.py#L192-L192)

### particula.remote._admission.service.RestrictedCommand.endpoint

*attribute* · *instance attribute*

```python
endpoint = name(endpoint)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/service.py#L193-L193)

### particula.remote._admission.service.RestrictedCommand.principals

*attribute* · *instance attribute*

```python
principals = principals
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/service.py#L194-L194)

### particula.remote._admission.service.RestrictedCommand.__init__

*method*

```python
def __init__(database: Path, endpoint: str, principals: dict[str, Scope])
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/service.py#L189-L194)

### particula.remote._admission.service.RestrictedCommand._transaction

*method*

```python
def _transaction(db, principal, scope, op, args)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/service.py#L250-L284)

### particula.remote._admission.service.RestrictedCommand.serve

*method*

```python
def serve(principal: str, original_command: str, stdin: BinaryIO, stdout: BinaryIO) -> None
```

Require the exact forced command and one UTF-8 JSON line plus EOF.

**Parameters**

- `principal` (`str`) — Verified channel identity from outside the frame.
- `original_command` (`str`) — Unmodified requested SSH command.
- `stdin` (`BinaryIO`) — Bounded by the protocol frame limit.
- `stdout` (`BinaryIO`) — Receives one v1 envelope after commit.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/service.py#L196-L248)

## particula.remote._admission.service._admit

*function*

```python
def _admit(db, scope, endpoint, op, args, current_scope)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/service.py#L45-L102)

## particula.remote._admission.service._audit

*function*

```python
def _audit(db, scope, op, outcome)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/service.py#L287-L292)

## particula.remote._admission.service._dispatch

*function*

```python
def _dispatch(db, scope, endpoint, op, args, current_scope)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/service.py#L144-L165)

## particula.remote._admission.service._frame

*function*

```python
def _frame(stream)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/service.py#L168-L179)

## particula.remote._admission.service._inspect

*function*

```python
def _inspect(db, scope, op, args)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/service.py#L105-L141)

## particula.remote._admission.service._parent

*function*

```python
def _parent(db, scope, job, *, replay=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/service.py#L27-L42)
