# particula.execution.prepared

*module*

Owned preparation, execution and observation of native Warp simulations.

Construction is routed through runnable preparation. Primary arrays and process
sidecars remain private and resident until an explicit observation. Warp CPU is
an explicit regression target; requesting CUDA never falls back to the CPU.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L1-L1)

## particula.execution.prepared.PreparedSimulation

*class*

```python
class PreparedSimulation
```

Own a fixed-layout simulation and its explicit CPU observation boundary.

Use a runnable's ``prepare`` method to construct this object. ``step`` and
``run`` enqueue work without downloading state. ``synchronize`` waits for
pending work, and ``snapshot`` returns detached CPU data for analysis.
Closing waits for outstanding work and releases owned storage without an
automatic download. Instances serialize their own operations.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L36-L936)

### particula.execution.prepared.PreparedSimulation._adaptive_allocation

*attribute* · *instance attribute*

```python
_adaptive_allocation: dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L77-L77)

### particula.execution.prepared.PreparedSimulation._auxiliary

*attribute* · *instance attribute*

```python
_auxiliary: dict[str, Any]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L68-L68)

### particula.execution.prepared.PreparedSimulation._bindings

*attribute* · *instance attribute*

```python
_bindings: dict[str, Any]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L65-L65)

### particula.execution.prepared.PreparedSimulation._capture

*attribute* · *instance attribute*

```python
_capture: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L69-L69)

### particula.execution.prepared.PreparedSimulation._clock

*attribute* · *instance attribute*

```python
_clock: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L71-L71)

### particula.execution.prepared.PreparedSimulation._closed

*attribute* · *instance attribute*

```python
_closed: bool
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L54-L54)

### particula.execution.prepared.PreparedSimulation._device

*attribute* · *instance attribute*

```python
_device: Device
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L51-L51)

### particula.execution.prepared.PreparedSimulation._device_failure

*attribute* · *instance attribute*

```python
_device_failure: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L64-L64)

### particula.execution.prepared.PreparedSimulation._diagnostics

*attribute* · *instance attribute*

```python
_diagnostics: Callable[[], Any] | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L62-L62)

### particula.execution.prepared.PreparedSimulation._extension_fields

*attribute* · *instance attribute*

```python
_extension_fields: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L72-L72)

### particula.execution.prepared.PreparedSimulation._extension_state

*attribute* · *instance attribute*

```python
_extension_state: dict[str, dict[str, Any]]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L73-L73)

### particula.execution.prepared.PreparedSimulation._guard

*attribute* · *instance attribute*

```python
_guard: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L60-L60)

### particula.execution.prepared.PreparedSimulation._host_context

*attribute* · *instance attribute*

```python
_host_context: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L78-L78)

### particula.execution.prepared.PreparedSimulation._initial_time

*attribute* · *instance attribute*

```python
_initial_time: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L70-L70)

### particula.execution.prepared.PreparedSimulation._last_rejection

*attribute* · *instance attribute*

```python
_last_rejection: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L76-L76)

### particula.execution.prepared.PreparedSimulation._last_steps

*attribute* · *instance attribute*

```python
_last_steps: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L55-L55)

### particula.execution.prepared.PreparedSimulation._last_time

*attribute* · *instance attribute*

```python
_last_time: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L56-L56)

### particula.execution.prepared.PreparedSimulation._lock

*attribute* · *instance attribute*

```python
_lock: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L53-L53)

### particula.execution.prepared.PreparedSimulation._observers

*attribute* · *instance attribute*

```python
_observers: list[Callable[[], Any]]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L66-L66)

### particula.execution.prepared.PreparedSimulation._operations

*attribute* · *instance attribute*

```python
_operations: tuple[Callable[[], None], ...] | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L57-L57)

### particula.execution.prepared.PreparedSimulation._particle_start_clocks

*attribute* · *instance attribute*

```python
_particle_start_clocks: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L46-L46)

### particula.execution.prepared.PreparedSimulation._pipeline

*attribute* · *instance attribute*

```python
_pipeline: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L47-L47)

### particula.execution.prepared.PreparedSimulation._plans

*attribute* · *instance attribute*

```python
_plans: tuple[Any, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L67-L67)

### particula.execution.prepared.PreparedSimulation._policy_change

*attribute* · *instance attribute*

```python
_policy_change: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L75-L75)

### particula.execution.prepared.PreparedSimulation._refresh

*attribute* · *instance attribute*

```python
_refresh: Callable[[], None] | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L63-L63)

### particula.execution.prepared.PreparedSimulation._registry

*attribute* · *instance attribute*

```python
_registry: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L59-L59)

### particula.execution.prepared.PreparedSimulation._rollback

*attribute* · *instance attribute*

```python
_rollback: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L74-L74)

### particula.execution.prepared.PreparedSimulation._session

*attribute* · *instance attribute*

```python
_session: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L58-L58)

### particula.execution.prepared.PreparedSimulation._statistical_layout

*attribute* · *instance attribute*

```python
_statistical_layout: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L48-L48)

### particula.execution.prepared.PreparedSimulation._statistical_particles

*attribute* · *instance attribute*

```python
_statistical_particles: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L49-L49)

### particula.execution.prepared.PreparedSimulation._stream

*attribute* · *instance attribute*

```python
_stream: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L61-L61)

### particula.execution.prepared.PreparedSimulation._time_step

*attribute* · *instance attribute*

```python
_time_step: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L52-L52)

### particula.execution.prepared.PreparedSimulation._wp

*attribute* · *instance attribute*

```python
_wp: Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L50-L50)

### particula.execution.prepared.PreparedSimulation.captured

*property*

```python
captured: bool
```

Report whether subsequent steps use this owner's live CUDA graph.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L869-L872)

### particula.execution.prepared.PreparedSimulation.closed

*property*

```python
closed: bool
```

Report whether owned resources have been released.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L368-L370)

### particula.execution.prepared.PreparedSimulation.completed_steps

*property*

```python
completed_steps: int
```

Return enqueued steps; synchronization establishes device success.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L347-L352)

### particula.execution.prepared.PreparedSimulation.current_time

*property*

```python
current_time: float
```

Return absolute enqueued time [s], including the initial time.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L363-L365)

### particula.execution.prepared.PreparedSimulation.device

*property*

```python
device: Device
```

Return the explicit backend and canonical native device.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L337-L339)

### particula.execution.prepared.PreparedSimulation.gas_names

*property*

```python
gas_names: tuple[str, ...]
```

Return the fixed full-gas order for updates and analysis.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L671-L675)

### particula.execution.prepared.PreparedSimulation.ion_inventory

*property*

```python
ion_inventory
```

Return a detached snapshot of the statistical ion inventory.

**Returns**

- A StatisticalIonInventory or None if no inventory is bound.
- Its counts array has shape (n_boxes, 3) with physical counts
- of positive ions, negative ions and neutral products, in that
- order, independent of the dry species order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L850-L866)

### particula.execution.prepared.PreparedSimulation.simulated_time

*property*

```python
simulated_time: float
```

Return enqueued simulated time in seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L355-L360)

### particula.execution.prepared.PreparedSimulation.time_step

*property*

```python
time_step: float
```

Return the frozen duration of one process sequence, in seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L342-L344)

### particula.execution.prepared.PreparedSimulation.__enter__

*method*

```python
def __enter__() -> PreparedSimulation
```

Enter an active simulation's explicit ownership scope.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L929-L932)

### particula.execution.prepared.PreparedSimulation.__exit__

*method*

```python
def __exit__(*_exc: object) -> None
```

Release resources on normal exit and exceptions.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L934-L936)

### particula.execution.prepared.PreparedSimulation.__init__

*method*

```python
def __init__() -> None
```

Reject direct construction without a validated process plan.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L80-L82)

### particula.execution.prepared.PreparedSimulation._bind

*method*

```python
def _bind(plans: tuple[Any, ...], *, statistical_precursor=-1) -> None
```

Compile a validated process plan against the owned resident state.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L188-L299)

### particula.execution.prepared.PreparedSimulation._check_device_failure

*method*

```python
def _check_device_failure(failure)
```

Interpret the compact device status on the owner stream.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L482-L531)

### particula.execution.prepared.PreparedSimulation._empty

*method* · *classmethod*

```python
def _empty(device: Device, time_step: float) -> PreparedSimulation
```

Create an owner and stream before either upload or exact restart.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L146-L186)

### particula.execution.prepared.PreparedSimulation._fault

*method*

```python
def _fault() -> None
```

Preserve resident fault and graph invalidation semantics.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L323-L334)

### particula.execution.prepared.PreparedSimulation._finish_adaptive_step

*method*

```python
def _finish_adaptive_step()
```

Observe status once and restore before releasing a rejected token.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L441-L456)

### particula.execution.prepared.PreparedSimulation._require_active

*method*

```python
def _require_active() -> None
```

Reject terminal state before observing or enqueueing anything.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L308-L316)

### particula.execution.prepared.PreparedSimulation._scope

*method*

```python
def _scope()
```

Select this owner's device/stream without inter-stream events.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L301-L306)

### particula.execution.prepared.PreparedSimulation._upload

*method* · *classmethod*

```python
def _upload(aerosol: Aerosol, *, device: Device, time_step: float, root_seed: int = 0, logical_box_ids: tuple[str, ...] | None = None) -> PreparedSimulation
```

Upload preflighted state and own its exact resident binding.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L84-L144)

### particula.execution.prepared.PreparedSimulation._validate_particle_clocks

*method*

```python
def _validate_particle_clocks() -> None
```

Check particle clocks before launching a shared node step.

A zero-duration call is a no-op. Gas-only mechanisms leave particle
clocks unchanged. Check the same sums used by snapshot restoration,
including the elapsed seconds recovered from any checkpoint.

**Raises**

- `ValueError` — A positive interval rounds away or overflows in a box.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L372-L395)

### particula.execution.prepared.PreparedSimulation._wait

*method*

```python
def _wait() -> None
```

Wait only for this simulation's CUDA stream (CPU work is eager).

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L318-L321)

### particula.execution.prepared.PreparedSimulation.capture

*method*

```python
def capture() -> None
```

Record one CUDA timestep without executing it or advancing time.

This explicit setup boundary synchronizes prior work. Later step/run
calls replay the owned graph. Shape, process order, duration and buffer
identities stay fixed; forcing updates may change values in place.
Warp CPU rejects. Warp may instantiate its executable on first replay;
performance measurements should warm up that replay separately.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L874-L886)

### particula.execution.prepared.PreparedSimulation.checkpoint

*method*

```python
def checkpoint() -> SimulationCheckpoint | StatisticalPipelineCheckpoint
```

Observe and save exact continuation bytes plus frozen configuration.

Unlike a CPU snapshot, this in-memory checkpoint preserves random
streams, GPU-only fields and step counters. Resume on the same device
through the original runnable or an equivalently configured sequence.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L831-L847)

### particula.execution.prepared.PreparedSimulation.close

*method*

```python
def close() -> None
```

Wait and release owned storage without downloading a final state.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L894-L927)

### particula.execution.prepared.PreparedSimulation.coagulation_diagnostics

*method*

```python
def coagulation_diagnostics(include_pairs: bool = False) -> dict[str, Any]
```

Observe compact work counts for the latest successful coagulation.

Counts describe this owner since preparation/restart; fresh owners
report zeros until a step runs. Capture recording does not advance them.
With include_pairs=True the ordered collision log is downloaded. Each
adaptive pass ends at pair_end_offsets[pass, box]. Entries beyond
the final offset are unused. This observer never downloads particles.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L619-L668)

### particula.execution.prepared.PreparedSimulation.cohort_diagnostics

*method*

```python
def cohort_diagnostics()
```

Observe detached per-box original-lineage outcome counts.

Counts partition initial seeds into reached, captured and unresolved.
Unresolved lineages are censored at the chosen observation end time.
These are lineage counts, not the number of surviving particles.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L812-L829)

### particula.execution.prepared.PreparedSimulation.crossing_observation

*method*

```python
def crossing_observation()
```

Read cumulative per-box growth and merger counts at the current time.

**Returns**

- A detached CrossingObservation with raw counts, box identities,
- represented volumes [m³] and completed simulation time [s].

**Raises**

- `ValueError` — The observer is absent or a substep violated its
monotone-growth contract.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L787-L810)

### particula.execution.prepared.PreparedSimulation.diagnostics

*method*

```python
def diagnostics() -> SimulationDiagnostics
```

Observe detached box/species reductions without downloading slots.

**Returns**

- (`SimulationDiagnostics`) — SimulationDiagnostics with number, charge and mass concentrations,
- (`SimulationDiagnostics`) — active-slot counts, forcing, and optional last-step latent energy.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L601-L617)

### particula.execution.prepared.PreparedSimulation.ion_cleanup_diagnostics

*method*

```python
def ion_cleanup_diagnostics()
```

Observe cumulative exported particles and mass [kg, box by species].

Exported charge is exactly zero by construction. Returned arrays are
detached; this explicit observation synchronizes the prepared owner.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L768-L785)

### particula.execution.prepared.PreparedSimulation.ion_source_diagnostics

*method*

```python
def ion_source_diagnostics()
```

Return cumulative injected pairs and mass [kg] for each box.

This explicit observation synchronizes and returns detached arrays.
Mass is extensive, in the native particle species order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L745-L766)

### particula.execution.prepared.PreparedSimulation.run

*method*

```python
def run(steps: int) -> None
```

Enqueue a nonnegative integer number of fixed-duration steps.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L458-L467)

### particula.execution.prepared.PreparedSimulation.snapshot

*method*

```python
def snapshot() -> Aerosol | Aerosol[StatisticalParticleData]
```

Download detached native CPU state, preserving names and measures.

Snapshot arrays never alias initial state, resident state, or earlier
snapshots, including when explicitly targeting Warp CPU. Derived vapor
pressure and random streams belong to execution/checkpoint state rather
than the CPU aerosol schema.

**Returns**

- (`Aerosol | Aerosol[StatisticalParticleData]`) — An independent aerosol with the original particle representation.
- (`Aerosol | Aerosol[StatisticalParticleData]`) — Fitted statistical particles retain their rows and material order.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L533-L599)

### particula.execution.prepared.PreparedSimulation.step

*method*

```python
def step() -> None
```

Advance one frozen process sequence.

Adaptive coagulation observes commit status and restores an exhausted
outer step on-device. Fixed steps defer observation.

A launch failure faults the binding. Earlier writes are not rolled back.
Asynchronous errors surface at a later synchronization or snapshot.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L397-L439)

### particula.execution.prepared.PreparedSimulation.synchronize

*method*

```python
def synchronize() -> None
```

Wait for pending work and surface asynchronous execution failures.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L469-L480)

### particula.execution.prepared.PreparedSimulation.uncapture

*method*

```python
def uncapture() -> None
```

Wait, release the graph and return to ordinary prepared execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L888-L892)

### particula.execution.prepared.PreparedSimulation.update_environment

*method*

```python
def update_environment(temperature=None, pressure=None, saturation_ratio=None) -> None
```

Replace specified environment fields between run segments.

Temperature [K] and pressure [Pa] accept scalars or per-box vectors.
Saturation accepts a scalar, full-gas vector or box-by-gas matrix; it
is externally prescribed when no condensation model is present. With
condensation, saturation is derived and cannot be prescribed here.
This explicit forcing boundary waits for prior work and its uploads.
Invalid values reject before any resident field is changed.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L677-L720)

### particula.execution.prepared.PreparedSimulation.update_gas

*method*

```python
def update_gas(concentration) -> None
```

Replace full-gas concentration [kg/m³] between run segments.

Accept a full-gas vector or box-by-gas matrix in ``gas_names`` order.
This explicit boundary waits for pending work, uploads owned values,
and refreshes derived saturation when condensation supplies its law.
It leaves particle state and process configuration unchanged.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L722-L743)

## particula.execution.prepared._get_statistical_nodes

*function*

```python
def _get_statistical_nodes(processes, aerosol, registry)
```

Share one fixed set of endpoints across chemistry and condensation.

Particle chemistry always requires the full fitted ranks and water last.
Gas-only mechanisms leave the template unchanged unless growth is present.
Slot-changing operations retain their own dedicated owners.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L980-L1028)

## particula.execution.prepared._prepare_statistical_owner

*function*

```python
def _prepare_statistical_owner(process, aerosol, target, dt, initial_time, root_seed, logical_box_ids, subcycling, work_config, reduction)
```

Prepare an owner for the native statistical slot layout.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L939-L977)

## particula.execution.prepared._requires_pipeline

*function*

```python
def _requires_pipeline(processes, aerosol, statistical_coupling, statistical_capacity, incompatible)
```

Select the shared carrier only for statistical event compositions.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L1031-L1059)

## particula.execution.prepared.prepare_simulation

*function*

```python
def prepare_simulation(processes: tuple[Any, ...], aerosol: Aerosol, *, backend: Backend = Backend.WARP, device: str = 'cuda:0', time_step: float, root_seed: int = 0, logical_box_ids: tuple[str, ...] | None = None, process_registry=None, condensation_reduction: str = 'auto', coagulation_work_config=None, coagulation_subcycling=None, statistical_coupling=None, statistical_capacity=None, time: float = 0.0, _statistical_precursor: int = -1) -> PreparedSimulation | PreparedStatisticalCoagulation | PreparedStatisticalSourceLoss
```

Validate the ordered process plan before uploading native state.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared.py#L1062-L1232)
