# particula.execution.prepared_checkpoint

*module*

Prepared configuration around canonical resident continuation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_checkpoint.py#L1-L1)

## particula.execution.prepared_checkpoint._auxiliary_layout

*function*

```python
def _auxiliary_layout(dimensions, plans)
```

Return canonical array types and shapes for the planned observers.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_checkpoint.py#L285-L316)

## particula.execution.prepared_checkpoint._host_state

*function*

```python
def _host_state(resident, primary) -> Aerosol
```

Materialize validation state from canonical bytes, never inspection.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_checkpoint.py#L61-L98)

## particula.execution.prepared_checkpoint._preflight

*function*

```python
def _preflight(processes, saved, backend, device, process_registry=None)
```

Reject schema/configuration/device drift before any allocation/upload.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_checkpoint.py#L177-L282)

## particula.execution.prepared_checkpoint._restore_after_binding

*function*

```python
def _restore_after_binding(owner, saved)
```

Undo setup-only refresh/reset writes using canonical bytes once more.

Recompilation reconstructs private scratch and constant bindings. Some
direct adapters initialize shared registry buffers and thermodynamics at
setup, so restore their exact checkpoint contents after compilation. Keep
staging alive until the dedicated stream finishes every copy.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_checkpoint.py#L361-L405)

## particula.execution.prepared_checkpoint._restore_statistical_layout

*function*

```python
def _restore_statistical_layout(saved, processes, host, process_registry)
```

Verify the saved shape binding and requested solver material order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_checkpoint.py#L408-L437)

## particula.execution.prepared_checkpoint._restore_work_policy

*function*

```python
def _restore_work_policy(plans, saved)
```

Recover fixed reduction, sampling, and optional subcycling policies.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_checkpoint.py#L101-L174)

## particula.execution.prepared_checkpoint._validate_auxiliary

*function*

```python
def _validate_auxiliary(saved, plans)
```

Validate auxiliary inventories and counts before setup or upload.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_checkpoint.py#L319-L358)

## particula.execution.prepared_checkpoint.checkpoint

*function*

```python
def checkpoint(owner: Any) -> SimulationCheckpoint
```

Observe errors before saving canonical bytes and last-step results.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_checkpoint.py#L14-L58)

## particula.execution.prepared_checkpoint.resume_simulation

*function*

```python
def resume_simulation(processes: tuple[Any, ...], saved: SimulationCheckpoint, *, backend: Backend = Backend.WARP, device: str | None = None, process_registry=None, retry_subcycling=None)
```

Restore owned arrays and counters on the exact checkpoint device.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_checkpoint.py#L440-L534)
