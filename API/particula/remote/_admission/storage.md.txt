# particula.remote._admission.storage

*module*

Transactional upload and attempt records for the offline command.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/storage.py#L1-L1)

## particula.remote._admission.storage.Scope

*class* · *dataclass*

```python
class Scope
```

Trusted principal mapping, never synthesized from wire fields.

Grants are (operation, object ID) pairs. Each also requires operation
scope. Only 'bind' and 'parent' grant use as input, independently of
reading logs or products. Neither grants mutation of a foreign upload.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/storage.py#L25-L43)

### particula.remote._admission.storage.Scope.grants

*attribute* · *class attribute* · *instance attribute*

```python
grants: frozenset[tuple[str, str]] = frozenset()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/storage.py#L36-L36)

### particula.remote._admission.storage.Scope.operations

*attribute* · *class attribute* · *instance attribute*

```python
operations: frozenset[str] = frozenset(FIELDS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/storage.py#L35-L35)

### particula.remote._admission.storage.Scope.owner

*attribute* · *instance attribute*

```python
owner: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/storage.py#L34-L34)

### particula.remote._admission.storage.Scope.__init__

*method*

```python
def __init__(owner: str, operations: frozenset[str] = frozenset(FIELDS), grants: frozenset[tuple[str, str]] = frozenset()) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/storage.py#L0-L0)

### particula.remote._admission.storage.Scope.authorize

*method*

```python
def authorize(operation, object_id, owner)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/storage.py#L38-L43)

## particula.remote._admission.storage.attempt

*function*

```python
def attempt(db, scope, op, args)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/storage.py#L198-L207)

## particula.remote._admission.storage.begin

*function*

```python
def begin(db, owner, approved, role, saved)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/storage.py#L91-L126)

## particula.remote._admission.storage.connect

*function*

```python
def connect(path: Path)
```

Open a private fixture store. Its identity outlives each SSH command.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/storage.py#L46-L70)

## particula.remote._admission.storage.discover

*function*

```python
def discover(db, owner, op)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/storage.py#L223-L237)

## particula.remote._admission.storage.lookup

*function*

```python
def lookup(db, owner, submission)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/storage.py#L210-L220)

## particula.remote._admission.storage.manifest

*function*

```python
def manifest(run)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/storage.py#L254-L269)

## particula.remote._admission.storage.product

*function*

```python
def product(run, name)
```

Generate a synthetic marker without any scientific output.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/storage.py#L240-L251)

## particula.remote._admission.storage.quota

*function*

```python
def quota(db, owner, specs, cases)
```

Charge declared sizes, including partial uploads, and every case.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/storage.py#L73-L88)

## particula.remote._admission.storage.record_double

*function*

```python
def record_double(db, approved, request, bindings, cases)
```

Reserve one attempt per case atomically, with synthetic products only.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/storage.py#L272-L320)

## particula.remote._admission.storage.snapshot

*function*

```python
def snapshot(db, scope, job, bindings)
```

Check exact roles, ACLs, metadata and hashes on the bytes handed off.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/storage.py#L169-L195)

## particula.remote._admission.storage.transfer

*function*

```python
def transfer(db, owner, args)
```

Append one ordered frame or publish a fully verified artifact.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_admission/storage.py#L129-L166)
