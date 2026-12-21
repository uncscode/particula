# particula.citations

*module*

Offline citation reports and explicit collection of successful calls.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/__init__.py#L1-L1)

## particula.citations.Report

*class* · *dataclass*

```python
class Report
```

Re-exported from: `particula.citations._runs`

A frozen configuration bibliography or selection of execution records.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L305-L359)

### particula.citations.Report.binding

*attribute* · *class attribute* · *instance attribute*

```python
binding: str = dataclasses.field(default='unverified', compare=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L311-L311)

### particula.citations.Report.payload

*attribute* · *instance attribute*

```python
payload: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L309-L309)

### particula.citations.Report.__init__

*method*

```python
def __init__(payload: str, binding: str = 'unverified') -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L0-L0)

### particula.citations.Report.__str__

*method*

```python
def __str__() -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L316-L317)

### particula.citations.Report.data

*method*

```python
def data() -> Record
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L313-L314)

### particula.citations.Report.explain

*method*

```python
def explain(key: str) -> str
```

Explain one selected work by its stable report key.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L319-L321)

### particula.citations.Report.export

*method*

```python
def export(path: str | Path, *, format: str) -> tuple[str, ...]
```

Export references and return any conversion losses.

For a configuration preview in BibTeX or CSL JSON format, supply
a new .zip path. It contains references.bib or references.json and
the frozen provenance.json. Other exports write one plain file.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L323-L330)

### particula.citations.Report.refresh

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

### particula.citations.Report.save

*method*

```python
def save(path: str | Path) -> None
```

Save this report atomically, retaining its labels and evidence.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L346-L348)

### particula.citations.Report.snapshots

*method*

```python
def snapshots() -> tuple[Snapshot, ...]
```

Recover the selected snapshots for offline combination.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L350-L359)

## particula.citations.collect

*function*

```python
def collect(label: str | None = None) -> _Collector
```

Re-exported from: `particula.citations._collection`

Collect successful enrolled calls in an independent task-local scope.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L343-L345)

## particula.citations.combine

*function*

```python
def combine(*reports: Report) -> Report
```

Select frozen reports, preserving their labels and source executions.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/__init__.py#L12-L21)

## particula.citations.load

*function*

```python
def load(path: str | Path, *, analysis: str | Path | None = None) -> Report
```

Read a frozen report and optionally verify its local analysis binding.

A bound report selects one result and may include its linked input
snapshots. Verification checks the selected result against the supplied
archive. A detached read leaves the binding unverified.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/__init__.py#L24-L33)

**Modules**

- `particula.citations._catalog`
- `particula.citations._collection`
- `particula.citations._export`
- `particula.citations._preview`
- `particula.citations._records`
- `particula.citations._runs`
