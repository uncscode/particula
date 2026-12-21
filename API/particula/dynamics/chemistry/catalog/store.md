# particula.dynamics.chemistry.catalog.store

*module*

Cache source bytes, reviewed chemistry records, and immutable selections.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L1-L1)

## particula.dynamics.chemistry.catalog.store.IMPORT_VERSION

*attribute* · *module attribute*

```python
IMPORT_VERSION = 5
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L26-L26)

## particula.dynamics.chemistry.catalog.store.LOCAL_DECK_VERSION

*attribute* · *module attribute*

```python
LOCAL_DECK_VERSION = IMPORT_VERSION + 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L30-L30)

## particula.dynamics.chemistry.catalog.store.LOCK_FORMAT

*attribute* · *module attribute*

```python
LOCK_FORMAT = 'particula.chemical-selection/1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L31-L31)

## particula.dynamics.chemistry.catalog.store.NATIVE_LOCK_FORMAT

*attribute* · *module attribute*

```python
NATIVE_LOCK_FORMAT = 'particula.chemical-selection/2'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L32-L32)

## particula.dynamics.chemistry.catalog.store.ChemistryCatalog

*class*

```python
class ChemistryCatalog
```

Import local files once and query the resulting persistent records.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L152-L602)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog._read_only

*attribute* · *instance attribute*

```python
_read_only = read_only
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L165-L165)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog.path

*attribute* · *instance attribute*

```python
path = Path(path or os.environ.get('PARTICULA_CHEM_CATALOG', default))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L162-L164)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog.__init__

*method*

```python
def __init__(path=None, *, read_only=False)
```

Use read_only=True to skip creation and open SQLite read-only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L155-L185)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog._db

*method*

```python
def _db()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L187-L207)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog._inspect

*method*

```python
def _inspect(identifiers, lock_path, close_oxygen)
```

Inspect and retain the same selection for offline binding.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L514-L532)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog._selection

*method*

```python
def _selection(identifiers, lock_path, close_oxygen)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L462-L485)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog.export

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

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog.fetch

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

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog.import_file

*method*

```python
def import_file(source, path, *, release, mechanism, companions=(), aerosol=None, origins=())
```

Pin a source and optional companion files; return its snapshot ID.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L243-L336)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog.requirements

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

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog.search

*method*

```python
def search(species=None, source=None, role=None, snapshot=None)
```

Search exact source species and roles across imported snapshots.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L338-L390)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog.selection

*method*

```python
def selection(identifiers, *, close_oxygen=False)
```

Pin source records once per ID, including unsupported channels.

Use requirements to review joint constraints before native export.
The lock fingerprint covers source revisions and the oxygen policy.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L421-L460)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog.show

*method*

```python
def show(identifier)
```

Inspect source parameters, provenance and export diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L392-L419)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog.source_bytes

*method*

```python
def source_bytes(digest)
```

Read a cached upstream file by its SHA-256 digest.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L209-L215)

## particula.dynamics.chemistry.catalog.store._digest

*function*

```python
def _digest(data)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L41-L42)

## particula.dynamics.chemistry.catalog.store._fingerprint

*function*

```python
def _fingerprint(data)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L45-L46)

## particula.dynamics.chemistry.catalog.store._inputs

*function*

```python
def _inputs(path, companions, origins)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L114-L134)

## particula.dynamics.chemistry.catalog.store._json

*function*

```python
def _json(data)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L35-L38)

## particula.dynamics.chemistry.catalog.store._read_entries

*function*

```python
def _read_entries(source, text, digest, companions, *, local_deck)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L60-L84)

## particula.dynamics.chemistry.catalog.store._recipe_files

*function*

```python
def _recipe_files(source)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L55-L57)

## particula.dynamics.chemistry.catalog.store._revision

*function*

```python
def _revision(entry, record, files, manifest)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L87-L111)

## particula.dynamics.chemistry.catalog.store._selection_ids

*function*

```python
def _selection_ids(identifiers, close_oxygen)
```

Validate the policy and canonicalize IDs before any database read.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L137-L149)

## particula.dynamics.chemistry.catalog.store._soap_source

*function*

```python
def _soap_source(source, text)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L49-L52)
