# particula.remote._ensemble

*module*

Bound a scientific matrix before submitting any of its stable case IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ensemble.py#L1-L1)

## particula.remote._ensemble._child

*function*

```python
def _child(job, case, root, profile, env, files)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ensemble.py#L90-L120)

## particula.remote._ensemble._expand

*function*

```python
def _expand(job, matrix, aerosol, profile)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ensemble.py#L42-L87)

## particula.remote._ensemble._load

*function*

```python
def _load(root, profile, sweep_id)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ensemble.py#L165-L175)

## particula.remote._ensemble._mapping

*function*

```python
def _mapping(root, sweep_id)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ensemble.py#L161-L162)

## particula.remote._ensemble._preview

*function*

```python
def _preview(job, root, profile, env, sweep, totals, files)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ensemble.py#L123-L158)

## particula.remote._ensemble._resolved

*function*

```python
def _resolved(db, plan)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ensemble.py#L178-L210)

## particula.remote._ensemble._sources

*function*

```python
def _sources(job, files, root)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ensemble.py#L23-L39)

## particula.remote._ensemble._submit

*function*

```python
def _submit(db, root, profile, plan, sweep, files, op, args, reserve)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ensemble.py#L213-L239)

## particula.remote._ensemble.dispatch

*function*

```python
def dispatch(root: Path, profile: dict, op: str, args: dict) -> dict
```

Preview offline, submit the pilot or admit only outstanding cases.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ensemble.py#L242-L277)
