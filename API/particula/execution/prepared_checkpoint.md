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

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_checkpoint.py#L313-L344)

## particula.execution.prepared_checkpoint._get_restart_registry

*function*

```python
def _get_restart_registry(saved, processes, registry)
```

Select native chemistry bindings only for statistical checkpoints.

**Parameters**

- `saved` — Validated checkpoint envelope.
- `processes` — Ordered requested runnables.
- `registry` — Optional caller-supplied adapter registrations.

**Returns**

- Independent registry or None for built-in processes.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_checkpoint.py#L182-L204)

## particula.execution.prepared_checkpoint._host_state

*function*

```python
def _host_state(resident, primary) -> Aerosol
```

Materialize validation state from canonical bytes, never inspection.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_checkpoint.py#L66-L103)

## particula.execution.prepared_checkpoint._preflight

*function*

```python
def _preflight(processes, saved, backend, device, process_registry=None)
```

Reject schema/configuration/device drift before any allocation/upload.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_checkpoint.py#L207-L310)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_checkpoint.py#L389-L433)

## particula.execution.prepared_checkpoint._restore_statistical_layout

*function*

```python
def _restore_statistical_layout(saved, processes, host, process_registry)
```

Verify the saved shape binding and requested solver material order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_checkpoint.py#L436-L478)

## particula.execution.prepared_checkpoint._restore_work_policy

*function*

```python
def _restore_work_policy(plans, saved)
```

Recover fixed reduction, sampling, and optional subcycling policies.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_checkpoint.py#L106-L179)

## particula.execution.prepared_checkpoint._resume_statistical_owner

*function*

```python
def _resume_statistical_owner(processes, saved, backend, device, registry, subcycling)
```

Dispatch the exact saved cohort format to its matching carrier.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_checkpoint.py#L481-L510)

## particula.execution.prepared_checkpoint._validate_auxiliary

*function*

```python
def _validate_auxiliary(saved, plans)
```

Validate auxiliary inventories and counts before setup or upload.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_checkpoint.py#L347-L386)

## particula.execution.prepared_checkpoint.checkpoint

*function*

```python
def checkpoint(owner: Any) -> SimulationCheckpoint
```

Observe errors before saving canonical bytes and last-step results.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_checkpoint.py#L19-L63)

## particula.execution.prepared_checkpoint.resume_simulation

*function*

```python
def resume_simulation(processes: tuple[Any, ...], saved: SimulationCheckpoint | StatisticalCoagulationCheckpoint | StatisticalSourceLossCheckpoint | StatisticalPipelineCheckpoint, *, backend: Backend = Backend.WARP, device: str | None = None, process_registry=None, retry_subcycling=None, _statistical_precursor: int = -1)
```

Restore owned arrays and counters on the exact checkpoint device.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_checkpoint.py#L513-L630)
