# particula.particles.statistical_archive

*module*

Versioned statistical particle observations and CPU continuation files.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_archive.py#L1-L1)

## particula.particles.statistical_archive.pack

*attribute* · *module attribute*

```python
pack = _pack_statistical_state
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_archive.py#L105-L105)

## particula.particles.statistical_archive.unpack

*attribute* · *module attribute*

```python
unpack = _unpack_statistical_state
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_archive.py#L106-L106)

## particula.particles.statistical_archive._pack_statistical_state

*function*

```python
def _pack_statistical_state(data)
```

Flatten a validated population for disk storage or device transfer.

**Parameters**

- `data` — Native statistical population on CPU.

**Returns**

- Schema header and named numeric arrays, including buffer and RNG state.
- Array entries may share storage with the input.

**Raises**

- `ValueError` — The statistical population fails validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_archive.py#L17-L48)

## particula.particles.statistical_archive._unpack_statistical_state

*function*

```python
def _unpack_statistical_state(header, arrays)
```

Rebuild a validated CPU population from the versioned array layout.

**Parameters**

- `header` — Archive metadata with version, ordered dry species, box IDs and capacities.
- `arrays` — Named numeric fields produced by packing the population.

**Returns**

- Statistical particle population with detached packet and continuation
- arrays.

**Raises**

- `KeyError` — A required header field or numeric array is missing.
- `ValueError` — The schema version, dimensions, array names or restored
state are invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_archive.py#L51-L101)

## particula.particles.statistical_archive._write_statistical_archive

*function*

```python
def _write_statistical_archive(path, header, arrays)
```

Write numeric fields and JSON metadata by atomic destination replacement.

**Parameters**

- `path` — Destination on the same filesystem as the temporary archive.
- `header` — JSON-serializable schema and physical metadata.
- `arrays` — Named numeric arrays for the archive.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_archive.py#L128-L150)

## particula.particles.statistical_archive.load_statistical_particles

*function*

```python
def load_statistical_particles(path, *, checkpoint=True)
```

Read statistical particles from an analysis snapshot or CPU checkpoint.

**Parameters**

- `path` — Filesystem path to the statistical NPZ archive.
- `checkpoint` (default: `True`) — True requires a resumable checkpoint. False accepts either archive kind.

**Returns**

- Owned CPU population with box and row identities restored.

**Raises**

- `ValueError` — The schema or data are invalid, or continuation was
requested from an analysis snapshot.
- `KeyError` — A required archive field is missing.
- `OSError` — The archive cannot be opened.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_archive.py#L153-L185)

## particula.particles.statistical_archive.save_statistical_particles

*function*

```python
def save_statistical_particles(path, data, *, checkpoint=True)
```

Atomically replace a file with a statistical population archive.

**Parameters**

- `path` — Filesystem path to the statistical NPZ archive.
- `data` — Native statistical population to serialize.
- `checkpoint` (default: `True`) — True for a resumable CPU checkpoint, False for an analysis snapshot.

**Raises**

- `ValueError` — The CPU population fails storage validation.
- `OSError` — The temporary file cannot be written or the destination
replaced.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/statistical_archive.py#L109-L125)
