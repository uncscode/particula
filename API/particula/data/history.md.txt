# particula.data.history

*module*

Carry contributor identities and quality records across causal windows.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/history.py#L1-L1)

## particula.data.history.add_history

*function*

```python
def add_history(frame: pl.LazyFrame, roles: tuple[str, ...], window: int, gap_seconds: float) -> pl.LazyFrame
```

Accumulate row lineage over trailing samples within each clock run.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/history.py#L6-L43)
