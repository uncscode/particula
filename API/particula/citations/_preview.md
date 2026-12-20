# particula.citations._preview

*module*

Frozen configuration provenance, independent of observed run selection.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_preview.py#L1-L1)

## particula.citations._preview.configuration

*function*

```python
def configuration(catalog: Catalog, components: list[Record], version: str) -> _runs.Report
```

Build a candidate bibliography using the same scope rules as a run.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_preview.py#L8-L69)

## particula.citations._preview.read_preview

*function*

```python
def read_preview(data: Record) -> _runs.Report
```

Verify a preview against its embedded catalog.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_preview.py#L72-L81)
