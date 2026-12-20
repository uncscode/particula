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

A portable selection containing every referenced snapshot.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L282-L312)

### particula.citations.Report.binding

*attribute* · *class attribute* · *instance attribute*

```python
binding: str = dataclasses.field(default='unverified', compare=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L288-L288)

### particula.citations.Report.payload

*attribute* · *instance attribute*

```python
payload: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L286-L286)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L293-L294)

### particula.citations.Report.data

*method*

```python
def data() -> Record
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L290-L291)

### particula.citations.Report.explain

*method*

```python
def explain(key: str) -> str
```

Explain one selected work by its stable report key.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L296-L298)

### particula.citations.Report.export

*method*

```python
def export(path: str | Path, *, format: str) -> tuple[str, ...]
```

Write the selected format and return any conversion losses.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L300-L302)

### particula.citations.Report.save

*method*

```python
def save(path: str | Path) -> None
```

Save this report atomically, retaining its labels and evidence.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L304-L306)

### particula.citations.Report.snapshots

*method*

```python
def snapshots() -> tuple[Snapshot, ...]
```

Recover the selected snapshots for offline combination.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_runs.py#L308-L312)

## particula.citations.collect

*function*

```python
def collect(label: str | None = None) -> _Collector
```

Re-exported from: `particula.citations._collection`

Collect successful enrolled calls in an independent task-local scope.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L329-L331)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/__init__.py#L24-L28)

**Modules**

- `particula.citations._catalog`
- `particula.citations._collection`
- `particula.citations._export`
- `particula.citations._records`
- `particula.citations._runs`
