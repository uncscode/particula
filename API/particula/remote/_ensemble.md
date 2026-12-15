# particula.remote._ensemble

*module*

Bound a scientific matrix before submitting any of its stable case IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ensemble.py#L1-L1)

## particula.remote._ensemble._case_job

*function*

```python
def _case_job(job, case, files)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ensemble.py#L90-L112)

## particula.remote._ensemble._child

*function*

```python
def _child(job, case, root, profile, env, files)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ensemble.py#L115-L125)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ensemble.py#L170-L180)

## particula.remote._ensemble._mapping

*function*

```python
def _mapping(root, sweep_id)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ensemble.py#L166-L167)

## particula.remote._ensemble._preview

*function*

```python
def _preview(job, root, profile, env, sweep, totals, files)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ensemble.py#L128-L163)

## particula.remote._ensemble._resolved

*function*

```python
def _resolved(db, plan)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ensemble.py#L183-L215)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ensemble.py#L218-L244)

## particula.remote._ensemble.dispatch

*function*

```python
def dispatch(root: Path, profile: dict, op: str, args: dict) -> dict
```

Preview offline, submit the pilot or admit only outstanding cases.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_ensemble.py#L247-L282)
