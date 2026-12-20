# particula._cpu_batch

*module*

Private CPU batch staging shared by native runnable implementations.

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L1-L1)

## particula._cpu_batch.arrays

*function*

```python
def arrays(aerosol)
```

List stored numeric arrays in a stable ownership order.

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L55-L75)

## particula._cpu_batch.box_view

*function*

```python
def box_view(aerosol, box)
```

Expose one staged box through existing native container types.

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L125-L153)

## particula._cpu_batch.detached

*function*

```python
def detached(aerosol)
```

Stage independent containers preserving population metadata.

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L115-L122)

## particula._cpu_batch.duration

*function*

```python
def duration(time_step, sub_steps)
```

Validate scalar controls before allocating or evaluating state.

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L15-L39)

## particula._cpu_batch.publish

*function*

```python
def publish(aerosol, candidate, writers)
```

Publish selected fields by identity with rollback on write failure.

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L156-L168)

## particula._cpu_batch.require_no_gas_budget

*function*

```python
def require_no_gas_budget(aerosol, *, prepared=False)
```

Exclude schedulers that cannot advance a registered chemistry clock.

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L42-L52)

## particula._cpu_batch.validate

*function*

```python
def validate(aerosol, writers=())
```

Validate CPU batch storage before staging a process update.

**Parameters**

- `aerosol` — Native CPU aerosol whose owned arrays may receive updates.
- `writers` (default: `()`) — Names of destination arrays that must be writable and independent.

**Raises**

- `TypeError` — The aggregate is not a native Aerosol.
- `ValueError` — A population, environment, extension layout or write target
is invalid.
- `NotImplementedError` — Statistical storage has no CPU batch dynamics
implementation.

[View source](https://github.com/uncscode/particula/blob/main/particula/_cpu_batch.py#L78-L112)
