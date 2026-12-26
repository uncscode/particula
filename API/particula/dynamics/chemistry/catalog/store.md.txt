# particula.dynamics.chemistry.catalog.store

*module*

Cache source bytes, reviewed chemistry records, and immutable selections.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L1-L1)

## particula.dynamics.chemistry.catalog.store.IMPORT_VERSION

*attribute* · *module attribute*

```python
IMPORT_VERSION = 5
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L32-L32)

## particula.dynamics.chemistry.catalog.store.LOCAL_DECK_VERSION

*attribute* · *module attribute*

```python
LOCAL_DECK_VERSION = IMPORT_VERSION + 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L36-L36)

## particula.dynamics.chemistry.catalog.store.LOCK_FORMAT

*attribute* · *module attribute*

```python
LOCK_FORMAT = 'particula.chemical-selection/1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L37-L37)

## particula.dynamics.chemistry.catalog.store.NATIVE_LOCK_FORMAT

*attribute* · *module attribute*

```python
NATIVE_LOCK_FORMAT = 'particula.chemical-selection/2'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L38-L38)

## particula.dynamics.chemistry.catalog.store.ChemistryCatalog

*class*

```python
class ChemistryCatalog
```

Import local files once and query the resulting persistent records.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L158-L741)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog._read_only

*attribute* · *instance attribute*

```python
_read_only = read_only
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L171-L171)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog.path

*attribute* · *instance attribute*

```python
path = Path(path or os.environ.get('PARTICULA_CHEM_CATALOG', default))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L168-L170)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog.__init__

*method*

```python
def __init__(path=None, *, read_only=False)
```

Use read_only=True to skip creation and open SQLite read-only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L161-L195)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog._db

*method*

```python
def _db()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L197-L217)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog._inspect

*method*

```python
def _inspect(identifiers, lock_path, close_oxygen, reservoir=None, correction=None)
```

Inspect and retain the same selection for offline binding.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L632-L659)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog._selection

*method*

```python
def _selection(identifiers, lock_path, close_oxygen, reservoir=None, correction=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L547-L590)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog.corrections

*method*

```python
def corrections(snapshot=None, product=None)
```

List proposed MCM edits, including advisory matches.

Filter by snapshot ID or proposed product name. Species changes
also match the original product name. Diagnostic losses appear only
when no product filter is supplied.
The result pairs each source ID with its correction_option. An empty
issue permits isolated selection by the option's id.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L451-L485)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog.export

*method*

```python
def export(identifiers, output, *, target='native', lock_path=None, close_oxygen=False, reservoir=None, correction=None)
```

Write a study selection lock or an executable native mechanism.

**Parameters**

- `identifiers` — Reaction or snapshot IDs to select. Pass an empty sequence when replaying a lock.
- `output` — Destination for the JSON lock or native JSON/YAML file. A successful export atomically replaces this file.
- `target` (default: `'native'`) — Use ``"lock"`` to preserve the source records and oxygen assumption, or ``"native"`` to assemble the native channels.
- `lock_path` (default: `None`) — Path to a saved selection lock. Replay uses the oxygen treatment recorded at lock creation.
- `close_oxygen` (default: `False`) — For NO + O₃ → NO₂ + O₂, include O₂ as an evolving product when the source omits or prescribes it. Bind the resulting mechanism to a gas inventory with an O₂ column. Defaults to False. To change a saved assumption, create a new lock from the source IDs.
- `correction` (default: `None`) — Proposed correction ID from corrections(). Select one channel without other policies when creating a lock. Species edits require a lock and bind_closed_box.
- `reservoir` (default: `None`) — Select an isolated reviewed omitted gas by exact name. The lock records the term and its evidence. Choose evolving or prescribed ownership separately in GasChemistry. Oxygen uptake requires target="lock" and explicit acceptance of excess O2 when binding the box.

**Raises**

- `ValueError` — If the selection, lock, or target is invalid, or a
selected channel cannot be represented by the native solver.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L661-L741)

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
- snapshot ID for a named source import. For MCM, inspect
- proposals with `corrections(snapshot=snapshot_id)`.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L227-L252)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog.import_file

*method*

```python
def import_file(source, path, *, release, mechanism, companions=(), aerosol=None, origins=())
```

Pin a source and optional companion files and return a snapshot ID.

For MCM, use `corrections(snapshot=snapshot_id)` to inspect proposed
product and species changes. Import never applies a correction.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L254-L351)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog.requirements

*method*

```python
def requirements(identifiers=(), *, lock_path=None, close_oxygen=False, reservoir=None, correction=None) -> dict
```

Describe box inputs and unresolved science before native export.

**Parameters**

- `identifiers` (default: `()`) — Reaction and/or snapshot IDs. Repetitions select the same record once, as in export.
- `lock_path` (default: `None`) — Replay a saved selection instead of selecting IDs. No database is needed with read_only=True.
- `close_oxygen` (default: `False`) — Request the explicit evolving O2 convention for eligible titrations. Cannot change a saved assumption.
- `correction` (default: `None`) — Proposed correction ID from corrections(). Select one channel without other policies when creating a lock. Species edits require a lock and bind_closed_box.
- `reservoir` (default: `None`) — Exact omitted gas name from the isolated channel's reservoir_option. Supply only when selecting IDs.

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L592-L630)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog.search

*method*

```python
def search(species=None, source=None, role=None, snapshot=None)
```

Search exact source species and roles across imported snapshots.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L353-L417)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog.selection

*method*

```python
def selection(identifiers, *, close_oxygen=False, reservoir=None, correction=None)
```

Pin source records once per ID, including unsupported channels.

Use requirements to review joint constraints before native export.
The fingerprint covers source revisions and any explicit policy.
Set reservoir to the exact gas name offered by show() for an
isolated channel. The study still supplies the gas inventory.
Use correction for one exact proposed product or species edit.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L487-L545)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog.show

*method*

```python
def show(identifier)
```

Inspect source parameters, provenance and export diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L419-L449)

### particula.dynamics.chemistry.catalog.store.ChemistryCatalog.source_bytes

*method*

```python
def source_bytes(digest)
```

Read a cached upstream file by its SHA-256 digest.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L219-L225)

## particula.dynamics.chemistry.catalog.store._digest

*function*

```python
def _digest(data)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L47-L48)

## particula.dynamics.chemistry.catalog.store._fingerprint

*function*

```python
def _fingerprint(data)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L51-L52)

## particula.dynamics.chemistry.catalog.store._inputs

*function*

```python
def _inputs(path, companions, origins)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L120-L140)

## particula.dynamics.chemistry.catalog.store._json

*function*

```python
def _json(data)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L41-L44)

## particula.dynamics.chemistry.catalog.store._read_entries

*function*

```python
def _read_entries(source, text, digest, companions, *, local_deck)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L66-L90)

## particula.dynamics.chemistry.catalog.store._recipe_files

*function*

```python
def _recipe_files(source)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L61-L63)

## particula.dynamics.chemistry.catalog.store._revision

*function*

```python
def _revision(entry, record, files, manifest)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L93-L117)

## particula.dynamics.chemistry.catalog.store._selection_ids

*function*

```python
def _selection_ids(identifiers, close_oxygen)
```

Validate the policy and canonicalize IDs before any database read.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L143-L155)

## particula.dynamics.chemistry.catalog.store._soap_source

*function*

```python
def _soap_source(source, text)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L55-L58)
