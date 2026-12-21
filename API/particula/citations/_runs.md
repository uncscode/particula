# particula.citations._runs

*module*

Internal offline citation snapshots and selected-run reports.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L1-L1)

## particula.citations._runs._Identifier

*attribute* · *module attribute*

```python
_Identifier = tuple[str, str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L543-L543)

## particula.citations._runs._UseKey

*attribute* · *module attribute*

```python
_UseKey = tuple[str, str, str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L530-L530)

## particula.citations._runs.Report

*class* · *dataclass*

```python
class Report
```

A frozen configuration bibliography or selection of execution records.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L305-L359)

### particula.citations._runs.Report.binding

*attribute* · *class attribute* · *instance attribute*

```python
binding: str = dataclasses.field(default='unverified', compare=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L311-L311)

### particula.citations._runs.Report.payload

*attribute* · *instance attribute*

```python
payload: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L309-L309)

### particula.citations._runs.Report.__init__

*method*

```python
def __init__(payload: str, binding: str = 'unverified') -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L0-L0)

### particula.citations._runs.Report.__str__

*method*

```python
def __str__() -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L316-L317)

### particula.citations._runs.Report.data

*method*

```python
def data() -> Record
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L313-L314)

### particula.citations._runs.Report.explain

*method*

```python
def explain(key: str) -> str
```

Explain one selected work by its stable report key.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L319-L321)

### particula.citations._runs.Report.export

*method*

```python
def export(path: str | Path, *, format: str) -> tuple[str, ...]
```

Export references and return any conversion losses.

For a configuration preview in BibTeX or CSL JSON format, supply
a new .zip path. It contains references.bib or references.json and
the frozen provenance.json. Other exports write one plain file.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L323-L330)

### particula.citations._runs.Report.refresh

*method*

```python
def refresh() -> tuple[Report, Record]
```

Resolve recorded observations against the installed catalog.

**Returns**

- (`Report`) — A new report and changes keyed by execution ID. The original
- (`Record`) — snapshots and files remain unchanged.

**Raises**

- `ValueError` — If this report is a configuration preview.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L332-L344)

### particula.citations._runs.Report.save

*method*

```python
def save(path: str | Path) -> None
```

Save this report atomically, retaining its labels and evidence.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L346-L348)

### particula.citations._runs.Report.snapshots

*method*

```python
def snapshots() -> tuple[Snapshot, ...]
```

Recover the selected snapshots for offline combination.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L350-L359)

## particula.citations._runs.Snapshot

*class* · *dataclass*

```python
class Snapshot
```

Canonical immutable payload. The display label is stored separately.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L101-L112)

### particula.citations._runs.Snapshot.payload

*attribute* · *instance attribute*

```python
payload: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L105-L105)

### particula.citations._runs.Snapshot.id

*property*

```python
id: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L108-L109)

### particula.citations._runs.Snapshot.__init__

*method*

```python
def __init__(payload: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L0-L0)

### particula.citations._runs.Snapshot.data

*method*

```python
def data() -> Record
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L111-L112)

## particula.citations._runs._aggregate

*function*

```python
def _aggregate(records: Iterable[Record]) -> tuple[Record, Record]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L455-L477)

## particula.citations._runs._ancestors

*function*

```python
def _ancestors(catalog: Catalog, leaf: str) -> set[str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L90-L98)

## particula.citations._runs._catalog_data

*function*

```python
def _catalog_data(catalog: Catalog, scopes: set[str] | None = None) -> Record
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L41-L61)

## particula.citations._runs._changes

*function*

```python
def _changes(original: Record, revised: Record) -> Record
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L626-L642)

## particula.citations._runs._check_binding_fields

*function*

```python
def _check_binding_fields(recipe, artifact_digest, artifact_kind)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L126-L136)

## particula.citations._runs._comparison

*function*

```python
def _comparison(work: Record, doi_aliases: dict[str, str]) -> Record
```

Compare bibliographic payloads using reviewed identifier equivalences.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L425-L438)

## particula.citations._runs._digest

*function*

```python
def _digest(value: object) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L25-L26)

## particula.citations._runs._doi_aliases

*function*

```python
def _doi_aliases(records: list[Record]) -> dict[str, str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L441-L452)

## particula.citations._runs._embedded

*function*

```python
def _embedded(data: Record) -> Catalog
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L64-L87)

## particula.citations._runs._identities

*function*

```python
def _identities(records: Iterable[Record]) -> dict[str, str]
```

Collect reviewed key changes and persistent identifiers.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L362-L389)

## particula.citations._runs._json

*function*

```python
def _json(value: object) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L19-L22)

## particula.citations._runs._keyed_matches

*function*

```python
def _keyed_matches(data: Record) -> dict[_UseKey, Record]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L533-L540)

## particula.citations._runs._match_rules

*function*

```python
def _match_rules(catalog: Catalog, leaves: Iterable[str], version: str | None, **source: str) -> tuple[list[Record], list[Record]]
```

Resolve the reviewed bibliography for a set of scope IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L247-L279)

## particula.citations._runs._matches

*function*

```python
def _matches(data: Record) -> tuple[list[Record], list[Record]]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L282-L288)

## particula.citations._runs._merged_keys

*function*

```python
def _merged_keys(aliases: dict[str, set[str]], ids: dict[tuple[str, str], set[str]]) -> dict[str, str]
```

Resolve directed aliases before joining shared identifiers.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L392-L422)

## particula.citations._runs._pending

*function*

```python
def _pending(catalog: Catalog, project: str, ancestry: dict[str, set[str]]) -> list[Record]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L222-L244)

## particula.citations._runs._read_report

*function*

```python
def _read_report(data: Record) -> Report
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L715-L736)

## particula.citations._runs._recipe_source

*function*

```python
def _recipe_source(metadata: Record) -> Record
```

Recompute the local recipe ID from the reopened canonical settings.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L739-L747)

## particula.citations._runs._refresh_evidence

*function*

```python
def _refresh_evidence(data: Record) -> dict[str, dict[_Identifier, bool]]
```

Record whether each reviewed identifier is primary in this snapshot.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L546-L564)

## particula.citations._runs._rename_pairs

*function*

```python
def _rename_pairs(before: dict[_UseKey, Record], after: dict[_UseKey, Record], original: Record, revised: Record) -> list[tuple[_UseKey, _UseKey]]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L591-L623)

## particula.citations._runs._sha256

*function*

```python
def _sha256(value: object) -> bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L29-L34)

## particula.citations._runs._sorted

*function*

```python
def _sorted(records: Iterable[Record]) -> list[Record]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L37-L38)

## particula.citations._runs._source_snapshots

*function*

```python
def _source_snapshots(inherited_from: dict[str, str] | None) -> dict[str, str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L115-L123)

## particula.citations._runs._supports_rename

*function*

```python
def _supports_rename(identifier: _Identifier, old_primary: bool, old_work: Record, new_work: Record) -> bool
```

Assess a shared identifier in the direction of an explicit refresh.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L567-L588)

## particula.citations._runs._validate

*function*

```python
def _validate(snapshot: Snapshot) -> Record
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L291-L302)

## particula.citations._runs.binding_status

*function*

```python
def binding_status(snapshot: Snapshot, *, artifact: Path | None = None) -> str
```

Read identity and optional digest from the same open analysis file.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L750-L787)

## particula.citations._runs.capture

*function*

```python
def capture(catalog: Catalog, *, execution: str, boundary: str, backend: str, observed: Iterable[str], coverage: str, gaps: Iterable[str], version: str | None = None, revision: str | None = None, recipe: str | None = None, artifact_digest: str | None = None, artifact_kind: str | None = None, refresh_of: str | None = None, inherited_from: dict[str, str] | None = None) -> Snapshot
```

Freeze recorded leaves, ancestry and catalog evidence at one boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L139-L219)

## particula.citations._runs.combine

*function*

```python
def combine(selected: Iterable[Snapshot], *, labels: dict[str, str] | None = None) -> Report
```

Combine the explicitly supplied snapshots once per execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L480-L527)

## particula.citations._runs.load

*function*

```python
def load(path: Path, *, artifact: Path | None = None) -> Report
```

Verify every embedded reference and derived field without a catalog.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L689-L712)

## particula.citations._runs.refresh

*function*

```python
def refresh(report: Report, catalog: Catalog) -> tuple[Report, Record]
```

Re-evaluate only historical observations and compare evidence per run.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L645-L670)

## particula.citations._runs.save

*function*

```python
def save(path: Path, report: Report) -> None
```

Publish a complete report atomically, without replacing another file.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L673-L686)
