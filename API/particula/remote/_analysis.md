# particula.remote._analysis

*module*

Bind a trusted child script to one completed, immutable parent attempt.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_analysis.py#L1-L1)

## particula.remote._analysis._reservation

*function*

```python
def _reservation(original: dict, run: dict, source: Path) -> None
```

Check local plan terms or the worker's original approved request.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_analysis.py#L76-L117)

## particula.remote._analysis.bind

*function*

```python
def bind(plan: dict, parent: dict | None) -> dict
```

Include the script, arguments, resources and parent in approval.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_analysis.py#L55-L73)

## particula.remote._analysis.binding

*function*

```python
def binding(run: dict, manifest: dict) -> dict
```

Pin every output, including those that never leave the host.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_analysis.py#L19-L26)

## particula.remote._analysis.check_parent

*function*

```python
def check_parent(run: dict, attempt: Path, *, stage: bool = False, expected: str | None = None) -> str | None
```

Check the original reservation, closed evidence and isolated snapshot.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_analysis.py#L120-L170)

## particula.remote._analysis.remote_binding

*function*

```python
def remote_binding(run: dict, manifest: dict, status: dict, attempt: Path) -> dict
```

Pin the workstation's verified record of the resolved worker plan.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_analysis.py#L29-L47)

## particula.remote._analysis.request_hash

*function*

```python
def request_hash(job: dict, parent: dict | None) -> str
```

Preserve v1 request identities for independent workloads.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_analysis.py#L50-L52)
