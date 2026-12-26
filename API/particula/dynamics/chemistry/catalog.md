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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L158-L741)

### particula.dynamics.chemistry.catalog.ChemistryCatalog._read_only

*attribute* · *instance attribute*

```python
_read_only = read_only
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L171-L171)

### particula.dynamics.chemistry.catalog.ChemistryCatalog.path

*attribute* · *instance attribute*

```python
path = Path(path or os.environ.get('PARTICULA_CHEM_CATALOG', default))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L168-L170)

### particula.dynamics.chemistry.catalog.ChemistryCatalog.__init__

*method*

```python
def __init__(path=None, *, read_only=False)
```

Use read_only=True to skip creation and open SQLite read-only.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L161-L195)

### particula.dynamics.chemistry.catalog.ChemistryCatalog._db

*method*

```python
def _db()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L197-L217)

### particula.dynamics.chemistry.catalog.ChemistryCatalog._inspect

*method*

```python
def _inspect(identifiers, lock_path, close_oxygen, reservoir=None, correction=None)
```

Inspect and retain the same selection for offline binding.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L632-L659)

### particula.dynamics.chemistry.catalog.ChemistryCatalog._selection

*method*

```python
def _selection(identifiers, lock_path, close_oxygen, reservoir=None, correction=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L547-L590)

### particula.dynamics.chemistry.catalog.ChemistryCatalog.corrections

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

### particula.dynamics.chemistry.catalog.ChemistryCatalog.export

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
- snapshot ID for a named source import. For MCM, inspect
- proposals with `corrections(snapshot=snapshot_id)`.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L227-L252)

### particula.dynamics.chemistry.catalog.ChemistryCatalog.import_file

*method*

```python
def import_file(source, path, *, release, mechanism, companions=(), aerosol=None, origins=())
```

Pin a source and optional companion files and return a snapshot ID.

For MCM, use `corrections(snapshot=snapshot_id)` to inspect proposed
product and species changes. Import never applies a correction.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L254-L351)

### particula.dynamics.chemistry.catalog.ChemistryCatalog.requirements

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

### particula.dynamics.chemistry.catalog.ChemistryCatalog.search

*method*

```python
def search(species=None, source=None, role=None, snapshot=None)
```

Search exact source species and roles across imported snapshots.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L353-L417)

### particula.dynamics.chemistry.catalog.ChemistryCatalog.selection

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

### particula.dynamics.chemistry.catalog.ChemistryCatalog.show

*method*

```python
def show(identifier)
```

Inspect source parameters, provenance and export diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L419-L449)

### particula.dynamics.chemistry.catalog.ChemistryCatalog.source_bytes

*method*

```python
def source_bytes(digest)
```

Read a cached upstream file by its SHA-256 digest.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/store.py#L219-L225)

**Modules**

- `particula.dynamics.chemistry.catalog.bundle`
- `particula.dynamics.chemistry.catalog.camx`
- `particula.dynamics.chemistry.catalog.cli`
- `particula.dynamics.chemistry.catalog.closed_box`
- `particula.dynamics.chemistry.catalog.cmc`
- `particula.dynamics.chemistry.catalog.corrections`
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
- `particula.dynamics.chemistry.catalog.reservoir`
- `particula.dynamics.chemistry.catalog.ro2`
- `particula.dynamics.chemistry.catalog.soap`
- `particula.dynamics.chemistry.catalog.sources`
- `particula.dynamics.chemistry.catalog.spectral_photolysis`
- `particula.dynamics.chemistry.catalog.store`
