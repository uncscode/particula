# particula.remote._slurm_scheduler

*module*

Slurm CLI operations on the login host for one approved cluster.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_scheduler.py#L1-L1)

## particula.remote._slurm_scheduler.STARTUP_FINALIZATION_S

*attribute* · *module attribute*

```python
STARTUP_FINALIZATION_S = 60
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_scheduler.py#L37-L37)

## particula.remote._slurm_scheduler._ACTIVE

*attribute* · *module attribute*

```python
_ACTIVE = {'PENDING': 'queued', 'CONFIGURING': 'queued', 'RUNNING': 'running', 'COMPLETING': 'running', 'SUSPENDED': 'suspended'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_scheduler.py#L19-L25)

## particula.remote._slurm_scheduler._FAILED

*attribute* · *module attribute*

```python
_FAILED = {'FAILED', 'TIMEOUT', 'NODE_FAIL', 'PREEMPTED', 'OUT_OF_MEMORY', 'BOOT_FAIL', 'DEADLINE', 'REVOKED'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_scheduler.py#L26-L35)

## particula.remote._slurm_scheduler._TIME

*attribute* · *module attribute*

```python
_TIME = '%Y-%m-%dT%H:%M:%S'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_scheduler.py#L36-L36)

## particula.remote._slurm_scheduler._UnavailableError

*class*

```python
class _UnavailableError(ComputeError)
```

Bases: `particula.remote._records.ComputeError`

The scheduler command failed before returning usable rows.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_scheduler.py#L40-L41)

### particula.remote._slurm_scheduler._UnavailableError.code

*attribute* · *instance attribute*

```python
code = code
```

Inherited from: `particula.remote._records.ComputeError`

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L24-L24)

### particula.remote._slurm_scheduler._UnavailableError.__init__

*method*

```python
def __init__(code: str, message: str)
```

Inherited from: `particula.remote._records.ComputeError`

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_records.py#L22-L24)

## particula.remote._slurm_scheduler._command

*function*

```python
def _command(tool: str, *args: str, script: bytes = b'') -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_scheduler.py#L44-L72)

## particula.remote._slurm_scheduler._pin

*function*

```python
def _pin(folder, batch, job)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_scheduler.py#L149-L159)

## particula.remote._slurm_scheduler._query

*function*

```python
def _query(batch, window, accounting)
```

Distinguish command unavailability from invalid or conflicting rows.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_scheduler.py#L236-L241)

## particula.remote._slurm_scheduler._rows

*function*

```python
def _rows(batch, window, accounting)
```

Query this cluster only, expanding arrays and excluding job steps.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_scheduler.py#L179-L233)

## particula.remote._slurm_scheduler._scope

*function*

```python
def _scope(profile: dict) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_scheduler.py#L75-L76)

## particula.remote._slurm_scheduler._state

*function*

```python
def _state(active, final)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_scheduler.py#L244-L255)

## particula.remote._slurm_scheduler.accepted

*function*

```python
def accepted(folder: Path, batch: dict) -> str | None
```

Read an original scheduler acknowledgement even during accounting lag.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_scheduler.py#L162-L176)

## particula.remote._slurm_scheduler.allocation_minutes

*function*

```python
def allocation_minutes(resources: dict, profile: dict) -> int
```

Round the child limit plus a single shared overhead allowance.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_scheduler.py#L79-L89)

## particula.remote._slurm_scheduler.batch_minutes

*function*

```python
def batch_minutes(batch: dict) -> int
```

Recheck the approved duration against the installed site cap.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_scheduler.py#L92-L101)

## particula.remote._slurm_scheduler.inspect

*function*

```python
def inspect(folder: Path, batch: dict, task: int, known: str | None, cancel: str | None) -> dict
```

Never infer success from disappearance or cancel a name alone.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_scheduler.py#L258-L344)

## particula.remote._slurm_scheduler.submit

*function*

```python
def submit(folder: Path, batch: dict, script: bytes) -> str
```

Claim the only submission window before entering sbatch.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_slurm_scheduler.py#L104-L146)
