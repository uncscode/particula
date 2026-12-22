# particula.remote._slurm_site

*module*

Fixed installed SSH endpoint and one-shot Slurm batch entry point.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L1-L1)

## particula.remote._slurm_site._LIMITS

*attribute* · *module attribute*

```python
_LIMITS = ('cpus', 'memory_mib', 'walltime_s', 'max_tasks', 'accounting_grace_s')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L38-L44)

## particula.remote._slurm_site._RESOURCE_FIELDS

*attribute* · *module attribute*

```python
_RESOURCE_FIELDS = ('SLURM_JOB_NUM_NODES', 'SLURM_NTASKS', 'SLURM_CPUS_ON_NODE', 'SLURM_CPUS_PER_TASK', 'SLURM_MEM_PER_NODE')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L472-L478)

## particula.remote._slurm_site._SITE

*attribute* · *module attribute*

```python
_SITE = ('site', 'cluster', 'user', 'account', 'partition')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L37-L37)

## particula.remote._slurm_site._SSH

*attribute* · *module attribute*

```python
_SSH = ('schema_version', 'alias', 'host', 'directory', 'uid', 'versions')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L36-L36)

## particula.remote._slurm_site._allocation

*function*

```python
def _allocation(batch, index, job)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L226-L227)

## particula.remote._slurm_site._attempt

*function*

```python
def _attempt(base, row, *, optional=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L149-L165)

## particula.remote._slurm_site._available

*function*

```python
def _available(path, row)
```

Hash readable siblings independently, including unexpected refusals.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L331-L366)

## particula.remote._slurm_site._check_start

*function*

```python
def _check_start(path, row, start, completion)
```

Check a partial start even for attempts without a saved start hash.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L300-L328)

## particula.remote._slurm_site._device

*function*

```python
def _device(profile: dict) -> str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L454-L469)

## particula.remote._slurm_site._evidence_present

*function*

```python
def _evidence_present(path)
```

Distinguish absent records from invalid bytes before reading a set.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L285-L297)

## particula.remote._slurm_site._identity

*function*

```python
def _identity(batch, profile)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L427-L451)

## particula.remote._slurm_site._inspect

*function*

```python
def _inspect(base, folder, batch, message)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L408-L424)

## particula.remote._slurm_site._observe_task

*function*

```python
def _observe_task(base, batch, index, result, pinned)
```

Missing task files cannot hide a fresh scheduler observation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L369-L405)

## particula.remote._slurm_site._path

*function*

```python
def _path(base, row)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L140-L146)

## particula.remote._slurm_site._preflight

*function*

```python
def _preflight(base, profile, code, staged)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L114-L137)

## particula.remote._slurm_site._prepare

*function*

```python
def _prepare(base, batch, requests)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L168-L197)

## particula.remote._slurm_site._records

*function*

```python
def _records(path, batch, index, job, logs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L230-L243)

## particula.remote._slurm_site._resources

*function*

```python
def _resources()
```

Capture scheduler counts, using null for missing or invalid fields.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L481-L487)

## particula.remote._slurm_site._site

*function*

```python
def _site(profile: dict, *, login: bool) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L83-L97)

## particula.remote._slurm_site._submit

*function*

```python
def _submit(base, folder, batch)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L209-L223)

## particula.remote._slurm_site._template

*function*

```python
def _template(base, profile)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L100-L111)

## particula.remote._slurm_site.dispatch

*function*

```python
def dispatch(message: dict) -> dict
```

Check the login identity for every operation, including downloads.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L246-L282)

## particula.remote._slurm_site.execute

*function*

```python
def execute(folder: Path, checksum: str) -> int
```

Resolve the staged job inside the allocation, never on login.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L502-L562)

## particula.remote._slurm_site.main

*function*

```python
def main() -> None
```

Serve one bounded control request independently of the terminal.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L565-L582)

## particula.remote._slurm_site.matches_resources

*function*

```python
def matches_resources(values: object, limits: dict) -> bool
```

Check batch allocation and requests separately from host capacity.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L490-L499)

## particula.remote._slurm_site.task

*function*

```python
def task(request: dict) -> dict
```

Bind the array slot to a specific complete request.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L200-L206)

## particula.remote._slurm_site.terms

*function*

```python
def terms(profile: dict, *, stored: bool = False) -> dict
```

Accept an explicit operator profile with no implicit allocation.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_site.py#L47-L80)
