# particula._cpu_batch

*module*

Private CPU batch staging shared by native runnable implementations.

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L1-L1)

## particula._cpu_batch._bulk_storage

*function*

```python
def _bulk_storage(state)
```

List containers and arrays that must stay bound to the same storage.

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L225-L233)

## particula._cpu_batch._check_bulk_publication

*function*

```python
def _check_bulk_publication(aerosol, candidate, writers, original, staged)
```

Validate the entire result and exclude undeclared partial updates.

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L274-L292)

## particula._cpu_batch._validate_bulk

*function*

```python
def _validate_bulk(aerosol, fields, writers)
```

Check ordered gas lanes and writable targets before copying a batch.

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L108-L129)

## particula._cpu_batch.arrays

*function*

```python
def arrays(aerosol)
```

List stored numeric arrays in a stable ownership order.

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L58-L91)

## particula._cpu_batch.box_view

*function*

```python
def box_view(aerosol, box)
```

Expose one staged box through existing native container types.

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L190-L222)

## particula._cpu_batch.bulk_bindings

*function*

```python
def bulk_bindings(state)
```

Retain storage identities and the ordered gas schema before a hook.

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L236-L248)

## particula._cpu_batch.check_bulk_bindings

*function*

```python
def check_bulk_bindings(state, retained)
```

Reject disconnected writes and changes in the meaning of a gas lane.

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L251-L271)

## particula._cpu_batch.detached

*function*

```python
def detached(aerosol)
```

Stage independent containers preserving population metadata.

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L180-L187)

## particula._cpu_batch.duration

*function*

```python
def duration(time_step, sub_steps)
```

Validate scalar controls before allocating or evaluating state.

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L18-L42)

## particula._cpu_batch.publish

*function*

```python
def publish(aerosol, candidate, writers)
```

Publish selected fields by identity with rollback on write failure.

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L295-L309)

## particula._cpu_batch.require_layout

*function*

```python
def require_layout(aerosol, bulk_layout=None)
```

Keep bulk storage opt-in, including for consumers of validate().

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L94-L105)

## particula._cpu_batch.require_no_gas_budget

*function*

```python
def require_no_gas_budget(aerosol, *, prepared=False)
```

Exclude schedulers that cannot advance a registered chemistry clock.

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L45-L55)

## particula._cpu_batch.validate

*function*

```python
def validate(aerosol: Aerosol[Any], writers: Collection[str] = (), *, bulk_layout: BulkLayout | None = None) -> None
```

Validate CPU batch storage before staging a process update.

**Parameters**

- `aerosol` (`Aerosol[Any]`) — Native CPU aerosol whose owned arrays may receive updates.
- `writers` (`Collection[str]`) (default: `()`) — Names of destination arrays that must be writable and independent.
- `bulk_layout` (`BulkLayout | None`) (default: `None`) — Exact layout accepted by a direct bulk process. Other callers remain restricted to ordinary particle arrays.

**Raises**

- `TypeError` — The aggregate is not a native Aerosol.
- `ValueError` — A population, environment, extension layout or write target
is invalid.
- `NotImplementedError` — The batch driver lacks a compatible adapter.

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L132-L177)
