# particula.particles.statistical_transport_archive

*module*

Versioned checkpoints for statistical subgroup transport and continuation.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport_archive.py#L1-L1)

## particula.particles.statistical_transport_archive._validate_restored_rows

*function*

```python
def _validate_restored_rows(transport)
```

Check capacity and physical compatibility after restoring boundaries.

**Parameters**

- `transport` — Restored CPU session with validated source-weight ledgers.

**Raises**

- `ValueError` — A row violates a storage or physical mapping constraint.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport_archive.py#L141-L164)

## particula.particles.statistical_transport_archive.load_statistical_transport

*function*

```python
def load_statistical_transport(path)
```

Restore the immutable source fits and each parcel's current layout.

**Parameters**

- `path` — CPU transport checkpoint made by save_statistical_transport.

**Returns**

- Detached single- or two-parcel transport session suitable for CPU or
- Warp continuation.

**Raises**

- `ValueError` — The checkpoint schema, layout or ledger is invalid.
- `KeyError` — The archive is missing a required field.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport_archive.py#L62-L138)

## particula.particles.statistical_transport_archive.save_statistical_transport

*function*

```python
def save_statistical_transport(path, transport)
```

Save fitted source calibrations and the current direct transport state.

**Parameters**

- `path` — Destination NPZ checkpoint.
- `transport` — Native CPU transport session, including current boundaries.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_transport_archive.py#L20-L59)
