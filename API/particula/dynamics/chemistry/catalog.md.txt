# particula.dynamics.chemistry.catalog

*module*

Local, versioned catalog of atmospheric model chemistry.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/__init__.py#L1-L1)

## particula.dynamics.chemistry.catalog.ChemistryCatalog

*class*

```python
class ChemistryCatalog
```

Re-exported from: `particula.dynamics.chemistry.catalog.store`

Import local files once and query the resulting persistent records.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L152-L602)

### particula.dynamics.chemistry.catalog.ChemistryCatalog._read_only

*attribute* · *instance attribute*

```python
_read_only = read_only
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L165-L165)

### particula.dynamics.chemistry.catalog.ChemistryCatalog.path

*attribute* · *instance attribute*

```python
path = Path(path or os.environ.get('PARTICULA_CHEM_CATALOG', default))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L162-L164)

### particula.dynamics.chemistry.catalog.ChemistryCatalog.__init__

*method*

```python
def __init__(path=None, *, read_only=False)
```

Use read_only=True to skip creation and open SQLite read-only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L155-L185)

### particula.dynamics.chemistry.catalog.ChemistryCatalog._db

*method*

```python
def _db()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L187-L207)

### particula.dynamics.chemistry.catalog.ChemistryCatalog._inspect

*method*

```python
def _inspect(identifiers, lock_path, close_oxygen)
```

Inspect and retain the same selection for offline binding.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L514-L532)

### particula.dynamics.chemistry.catalog.ChemistryCatalog._selection

*method*

```python
def _selection(identifiers, lock_path, close_oxygen)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L462-L485)

### particula.dynamics.chemistry.catalog.ChemistryCatalog.export

*method*

```python
def export(identifiers, output, *, target='native', lock_path=None, close_oxygen=False)
```

Write a study selection lock or an executable native mechanism.

**Parameters**

- `identifiers` — Reaction or snapshot IDs to select. Pass an empty sequence when replaying a lock.
- `output` — Destination for the JSON lock or native JSON/YAML file. A successful export atomically replaces this file.
- `target` (default: `'native'`) — Use ``"lock"`` to preserve the source records and oxygen assumption, or ``"native"`` to assemble the native channels.
- `lock_path` (default: `None`) — Path to a saved selection lock. Replay uses the oxygen treatment recorded at lock creation.
- `close_oxygen` (default: `False`) — For NO + O₃ → NO₂ + O₂, include O₂ as an evolving product when the source omits or prescribes it. Bind the resulting mechanism to a gas inventory with an O₂ column. Defaults to False. To change a saved assumption, create a new lock from the source IDs.

**Raises**

- `ValueError` — If the selection, lock, or target is invalid, or a
selected channel cannot be represented by the native solver.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L534-L602)

### particula.dynamics.chemistry.catalog.ChemistryCatalog.fetch

*method*

```python
def fetch(recipe=None, *, catalog_version=None)
```

Fetch catalog records for offline search and export.

**Parameters**

- `recipe` (default: `None`) — Optional source key such as `waccm`. Omitting the key downloads the latest stable chemistry catalog release.
- `catalog_version` (default: `None`) — Exact catalog data version, such as ``1.0.0``, when fetching the prebuilt artifact.

**Returns**

- The release manifest for a prebuilt catalog, or the immutable
- snapshot ID for a named source import.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L217-L241)

### particula.dynamics.chemistry.catalog.ChemistryCatalog.import_file

*method*

```python
def import_file(source, path, *, release, mechanism, companions=(), aerosol=None, origins=())
```

Pin a source and optional companion files; return its snapshot ID.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L243-L336)

### particula.dynamics.chemistry.catalog.ChemistryCatalog.requirements

*method*

```python
def requirements(identifiers=(), *, lock_path=None, close_oxygen=False) -> dict
```

Describe box inputs and unresolved science before native export.

**Parameters**

- `identifiers` (default: `()`) — Reaction and/or snapshot IDs. Repetitions select the same record once, as in export.
- `lock_path` (default: `None`) — Replay a saved selection instead of selecting IDs. No database is needed with read_only=True.
- `close_oxygen` (default: `False`) — Request the explicit evolving O2 convention for eligible titrations. Cannot change a saved assumption.

**Returns**

- (`dict`) — A detached, versioned JSON-compatible mapping of source evidence,
- (`dict`) — input specifications, affected channels, pathway conflicts and
- (`dict`) — source_conflicts (local identities, repeated laws, revisions,
- (`dict`) — pools and schemes).
- (`dict`) — No binding, integration or scientific validation is performed.

**Raises**

- `ValueError` — For invalid IDs, lock contents or oxygen policy.
- `FileNotFoundError` — If the requested lock or read-only catalog
does not exist.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L487-L512)

### particula.dynamics.chemistry.catalog.ChemistryCatalog.search

*method*

```python
def search(species=None, source=None, role=None, snapshot=None)
```

Search exact source species and roles across imported snapshots.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L338-L390)

### particula.dynamics.chemistry.catalog.ChemistryCatalog.selection

*method*

```python
def selection(identifiers, *, close_oxygen=False)
```

Pin source records once per ID, including unsupported channels.

Use requirements to review joint constraints before native export.
The lock fingerprint covers source revisions and the oxygen policy.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L421-L460)

### particula.dynamics.chemistry.catalog.ChemistryCatalog.show

*method*

```python
def show(identifier)
```

Inspect source parameters, provenance and export diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L392-L419)

### particula.dynamics.chemistry.catalog.ChemistryCatalog.source_bytes

*method*

```python
def source_bytes(digest)
```

Read a cached upstream file by its SHA-256 digest.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L209-L215)

**Modules**

- `particula.dynamics.chemistry.catalog.bundle`
- `particula.dynamics.chemistry.catalog.camx`
- `particula.dynamics.chemistry.catalog.cli`
- `particula.dynamics.chemistry.catalog.closed_box`
- `particula.dynamics.chemistry.catalog.cmc`
- `particula.dynamics.chemistry.catalog.e3sm`
- `particula.dynamics.chemistry.catalog.evidence`
- `particula.dynamics.chemistry.catalog.gas_box`
- `particula.dynamics.chemistry.catalog.gas_forcing`
- `particula.dynamics.chemistry.catalog.inputs`
- `particula.dynamics.chemistry.catalog.native`
- `particula.dynamics.chemistry.catalog.operators`
- `particula.dynamics.chemistry.catalog.photolysis`
- `particula.dynamics.chemistry.catalog.readers`
- `particula.dynamics.chemistry.catalog.requirements`
- `particula.dynamics.chemistry.catalog.ro2`
- `particula.dynamics.chemistry.catalog.soap`
- `particula.dynamics.chemistry.catalog.sources`
- `particula.dynamics.chemistry.catalog.spectral_photolysis`
- `particula.dynamics.chemistry.catalog.store`
