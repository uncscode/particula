# particula.dynamics.chemistry.resolved

*module*

Closed gas, bulk particle and reactive uptake in resolved boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L1-L1)

## particula.dynamics.chemistry.resolved.ResolvedChemistry

*class*

```python
class ResolvedChemistry(BoxProcess)
```

Bases: `particula.box_process.BoxProcess`

Couple a version-2 mechanism across gas and resolved particle masses.

Bulk rates use mol/m³ of instantaneous particle material. Uptake uses
a spherical collision area and mean molecular speed. An optional gas
diffusivity (m²/s) limits the combined uptake at each current radius.
RK23 absolute tolerances use mol/m³ of air for gas
and mol/m³ of the initial particle volume for each process interval.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L170-L265)

### particula.dynamics.chemistry.resolved.ResolvedChemistry._compensate_bulk

*attribute* · *class attribute* · *instance attribute*

```python
_compensate_bulk = True
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L181-L181)

### particula.dynamics.chemistry.resolved.ResolvedChemistry._namespace

*attribute* · *class attribute* · *instance attribute*

```python
_namespace = 'resolved_chemistry'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L180-L180)

### particula.dynamics.chemistry.resolved.ResolvedChemistry.algorithm_mode

*attribute* · *instance attribute*

```python
algorithm_mode = algorithm_mode
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L209-L209)

### particula.dynamics.chemistry.resolved.ResolvedChemistry.bound

*attribute* · *instance attribute*

```python
bound = bound
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L207-L207)

### particula.dynamics.chemistry.resolved.ResolvedChemistry.solver

*attribute* · *instance attribute*

```python
solver = solver
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L208-L208)

### particula.dynamics.chemistry.resolved.ResolvedChemistry.extension_id

*attribute* · *instance attribute*

```python
extension_id = extension_id or name
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L105-L105)

### particula.dynamics.chemistry.resolved.ResolvedChemistry.name

*attribute* · *instance attribute*

```python
name = name
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L100-L100)

### particula.dynamics.chemistry.resolved.ResolvedChemistry.parameters

*attribute* · *instance attribute*

```python
parameters = parameters
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L110-L110)

### particula.dynamics.chemistry.resolved.ResolvedChemistry.reads

*attribute* · *instance attribute*

```python
reads = tuple(reads)
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L101-L101)

### particula.dynamics.chemistry.resolved.ResolvedChemistry.representations

*attribute* · *instance attribute*

```python
representations = tuple(representations)
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L104-L104)

### particula.dynamics.chemistry.resolved.ResolvedChemistry.stochastic

*attribute* · *instance attribute*

```python
stochastic = stochastic
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L103-L103)

### particula.dynamics.chemistry.resolved.ResolvedChemistry.version

*attribute* · *instance attribute*

```python
version = version
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L111-L111)

### particula.dynamics.chemistry.resolved.ResolvedChemistry.writes

*attribute* · *instance attribute*

```python
writes = tuple(writes)
```

Inherited from: `particula.box_process.BoxProcess`

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L102-L102)

### particula.dynamics.chemistry.resolved.ResolvedChemistry._bulk_layout

*attribute* · *class attribute* · *instance attribute*

```python
_bulk_layout: BulkLayout | None = None
```

Inherited from: `particula.runnable.RunnableABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L163-L163)

### particula.dynamics.chemistry.resolved.ResolvedChemistry.__init__

*method*

```python
def __init__(bound: ResolvedBinding, solver=_DEFAULT_SOLVER, *, name='resolved_chemistry', algorithm_mode='optimized')
```

Select the immutable layout and per-box adaptive controls.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L183-L226)

### particula.dynamics.chemistry.resolved.ResolvedChemistry.advance

*method*

```python
def advance(aerosol, *, time, time_step, context)
```

Integrate one simultaneous closed material balance within a box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L249-L265)

### particula.dynamics.chemistry.resolved.ResolvedChemistry.configuration

*method*

```python
def configuration()
```

Return restart identity including densities, mappings and solver.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L228-L243)

### particula.dynamics.chemistry.resolved.ResolvedChemistry.validate

*method*

```python
def validate(aerosol)
```

Validate current representation, layout and inventories.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L245-L247)

### particula.dynamics.chemistry.resolved.ResolvedChemistry._box_substep_observations

*method*

```python
def _box_substep_observations(validating=False)
```

Inherited from: `particula.box_process.BoxProcess`

Mask provisional callback results unless a native owner opts in.

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L120-L126)

### particula.dynamics.chemistry.resolved.ResolvedChemistry.execute

*method*

```python
def execute(aerosol, time_step, sub_steps=1, *, context=None, time=0.0, _end_time=None)
```

Inherited from: `particula.box_process.BoxProcess`

Publish a successful process substep atomically across boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/box_process.py#L128-L215)

### particula.dynamics.chemistry.resolved.ResolvedChemistry.__or__

*method*

```python
def __or__(other: RunnableABC) -> RunnableSequence
```

Inherited from: `particula.runnable.RunnableABC`

Chain this Runnable with another using the '|' operator.

This method enables an easy way to sequence processes, so they
can be executed in a defined order.

**Parameters**

- `other` (`RunnableABC`) — Another Runnable to append after this one.

**Returns**

- (`RunnableSequence`) — A sequence containing both processes.

**Examples**

```py title="Chaining two processes"
combined_process = process1 | process2
final_aerosol = combined_process.execute(aerosol, time_step=1.0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L376-L397)

### particula.dynamics.chemistry.resolved.ResolvedChemistry._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Inherited from: `particula.runnable.RunnableABC`

Dispatch one staged interval through the native extension seam.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L260-L262)

### particula.dynamics.chemistry.resolved.ResolvedChemistry._box_worker

*method*

```python
def _box_worker(box, boxes, transaction)
```

Inherited from: `particula.runnable.RunnableABC`

Create isolated hook state for a single box.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L248-L250)

### particula.dynamics.chemistry.resolved.ResolvedChemistry._execute_box

*method*

```python
def _execute_box(aerosol, time_step, sub_steps=1)
```

Inherited from: `particula.runnable.RunnableABC`

Execute the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L264-L266)

### particula.dynamics.chemistry.resolved.ResolvedChemistry._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Report whether this process requires independent box streams.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L244-L246)

### particula.dynamics.chemistry.resolved.ResolvedChemistry._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

Inherited from: `particula.runnable.RunnableABC`

Prepare a non-failing diagnostics publisher before numeric writes.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L252-L254)

### particula.dynamics.chemistry.resolved.ResolvedChemistry._publish_batch

*method*

```python
def _publish_batch(aerosol, candidate, writers)
```

Inherited from: `particula.runnable.RunnableABC`

Commit all boxes together after successful staging.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L233-L235)

### particula.dynamics.chemistry.resolved.ResolvedChemistry._rate_box

*method*

```python
def _rate_box(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Evaluate the single-box numerical building block.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L256-L258)

### particula.dynamics.chemistry.resolved.ResolvedChemistry._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Validate process-wide controls before staging boxes.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L237-L238)

### particula.dynamics.chemistry.resolved.ResolvedChemistry._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Declare numeric destinations for transactional publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L240-L242)

### particula.dynamics.chemistry.resolved.ResolvedChemistry.prepare

*method*

```python
def prepare(aerosol: Aerosol, *, time_step: float, backend: Backend | None = None, device: str = 'cuda:0', root_seed: int = 0, logical_box_ids=None, process_registry=None, condensation_reduction: str = 'auto', coagulation_work_config=None, coagulation_subcycling=None, statistical_coupling=None, statistical_capacity=None, time: float = 0.0) -> PreparedOwner
```

Inherited from: `particula.runnable.RunnableABC`

Upload native state once and prepare supported resident GPU physics.

**Parameters**

- `aerosol` (`Aerosol`) — Initial native particle, gas and environment state.
- `time_step` (`float`) — Fixed duration of each complete process cycle [s].
- `backend` (`Backend | None`) (default: `None`) — Backend.WARP by default; CPU execution uses execute().
- `device` (`str`) (default: `'cuda:0'`) — Explicit Warp device, default CUDA device zero.
- `root_seed` (`int`) (default: `0`) — Seed for persistent random streams. In a coupled statistical cycle, collisions, binomial loss and ion events share one counter per logical box. Fresh preparation resets counters, so choose a new seed for an independent segment.
- `logical_box_ids` (default: `None`) — Optional stable identities in physical box order.
- `process_registry` (default: `None`) — Exact-type custom GPU adapter registrations.
- `condensation_reduction` (`str`) (default: `'auto'`) — Slot summation mode (auto, serial, chunked).
- `coagulation_work_config` (default: `None`) — Coagulation budgets and maximum parallel pair-search lanes per box (CoagulationWorkConfig).
- `coagulation_subcycling` (default: `None`) — Optional bounded adaptive policy.
- `statistical_coupling` (default: `None`) — Optional end-of-cycle ions and exchange.
- `statistical_capacity` (default: `None`) — Fixed flank slots per statistical box, including vacant slots for births, daughters and transfers.
- `time` (`float`) (default: `0.0`) — Absolute initial simulation time [s].

**Returns**

- (`PreparedOwner`) — An owned prepared simulation. Use its context manager or close().
- (`PreparedOwner`) — snapshot() returns detached CPU state for analysis and plotting.

**Raises**

- `ValueError` — If process physics or state cannot be represented.
- `RuntimeError` — If the requested runtime/device is unavailable.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L268-L334)

### particula.dynamics.chemistry.resolved.ResolvedChemistry.rate

*method*

```python
def rate(aerosol: Aerosol) -> Any
```

Inherited from: `particula.runnable.RunnableABC`

Evaluate detached box hooks and retain a leading box axis.

A bulk hook returns an ordered mapping of scalar tendencies per
second. Each key yields a detached float64 vector of shape (B,).
Other hooks retain their stacked array result.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L165-L176)

### particula.dynamics.chemistry.resolved.ResolvedChemistry.resume

*method*

```python
def resume(checkpoint: PreparedCheckpoint, *, backend: Backend | None = None, device: str | None = None, process_registry=None, retry_subcycling=None) -> PreparedOwner
```

Inherited from: `particula.runnable.RunnableABC`

Resume exact saved state using the same process configuration.

**Parameters**

- `checkpoint` (`PreparedCheckpoint`) — Exact continuation returned by a prepared owner.
- `backend` (`Backend | None`) (default: `None`) — Backend.WARP by default.
- `device` (`str | None`) (default: `None`) — Exact checkpoint device by default; migration rejects.
- `process_registry` (default: `None`) — Compatible caller-supplied GPU implementations.
- `retry_subcycling` (default: `None`) — Explicitly relax a saved adaptive coagulation policy while retaining the outer timestep and random streams.

**Returns**

- (`PreparedOwner`) — A new owner preserving state, RNG words, timestep and counters.
- (`PreparedOwner`) — Capture is explicit again; native graph handles are never restored.

**Raises**

- `ValueError` — If configuration, order, schema or device differs, or
current population cannot be admitted (e.g. unequal Brownian
counts after a later process injected new particles).

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L336-L374)

## particula.dynamics.chemistry.resolved._BoxKinetics

*class*

```python
class _BoxKinetics
```

Scale each particle's integrated moles by its initial volume.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L27-L167)

### particula.dynamics.chemistry.resolved._BoxKinetics.active

*attribute* · *instance attribute*

```python
active = particles.population[0] > 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L33-L33)

### particula.dynamics.chemistry.resolved._BoxKinetics.gas_terms

*attribute* · *instance attribute*

```python
gas_terms: dict[int, list[tuple[int, int]]] = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L62-L62)

### particula.dynamics.chemistry.resolved._BoxKinetics.gm

*attribute* · *instance attribute*

```python
gm = np.asarray(bound.gas_masses)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L37-L37)

### particula.dynamics.chemistry.resolved._BoxKinetics.initial

*attribute* · *instance attribute*

```python
initial = np.concatenate((aerosol.gas.concentration[0] / self.gm, masses / self.pm / reference[:, None].ravel()))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L41-L46)

### particula.dynamics.chemistry.resolved._BoxKinetics.k

*attribute* · *instance attribute*

```python
k = a * temp / t_ref ** exponent * np.exp(-energy / GAS_CONSTANT * temp)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L49-L53)

### particula.dynamics.chemistry.resolved._BoxKinetics.kinds

*attribute* · *instance attribute*

```python
kinds = bound.kinds
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L56-L56)

### particula.dynamics.chemistry.resolved._BoxKinetics.net

*attribute* · *instance attribute*

```python
net = np.asarray(bound.net)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L55-L55)

### particula.dynamics.chemistry.resolved._BoxKinetics.ng

*attribute* · *instance attribute*

```python
ng = self.gm.size
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L38-L38)

### particula.dynamics.chemistry.resolved._BoxKinetics.orders

*attribute* · *instance attribute*

```python
orders = np.asarray(bound.orders)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L54-L54)

### particula.dynamics.chemistry.resolved._BoxKinetics.partial_volume

*attribute* · *instance attribute*

```python
partial_volume = self.pm / particles.density
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L39-L39)

### particula.dynamics.chemistry.resolved._BoxKinetics.pm

*attribute* · *instance attribute*

```python
pm = np.asarray(bound.particle_masses)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L36-L36)

### particula.dynamics.chemistry.resolved._BoxKinetics.reference

*attribute* · *instance attribute*

```python
reference = masses / particles.density.sum(axis=1)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L35-L35)

### particula.dynamics.chemistry.resolved._BoxKinetics.sources

*attribute* · *instance attribute*

```python
sources = bound.sources
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L57-L57)

### particula.dynamics.chemistry.resolved._BoxKinetics.speed

*attribute* · *instance attribute*

```python
speed = np.sqrt(8 * GAS_CONSTANT * temp / np.pi * self.gm)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L69-L69)

### particula.dynamics.chemistry.resolved._BoxKinetics.transport

*attribute* · *instance attribute*

```python
transport = bound.transport
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L58-L58)

### particula.dynamics.chemistry.resolved._BoxKinetics.weights

*attribute* · *instance attribute*

```python
weights = slot_density(particles)[0]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L34-L34)

### particula.dynamics.chemistry.resolved._BoxKinetics.__init__

*method*

```python
def __init__(bound, aerosol)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L30-L71)

### particula.dynamics.chemistry.resolved._BoxKinetics._sum_gas_rates

*method*

```python
def _sum_gas_rates(dg, fluxes)
```

Combine gas and uptake fluxes in mol/m³-air/s for one stage.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L82-L97)

### particula.dynamics.chemistry.resolved._BoxKinetics.admissible

*method*

```python
def admissible(state)
```

Reject a negative concentration or an emptied active slot.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L73-L80)

### particula.dynamics.chemistry.resolved._BoxKinetics.publish

*method*

```python
def publish(aerosol, final)
```

Publish changed lanes and preserve inactive and inert values.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L156-L167)

### particula.dynamics.chemistry.resolved._BoxKinetics.rate

*method*

```python
def rate(time, state)
```

Return gas mol/m³-air/s and material mol/m³-initial-particle/s.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/resolved.py#L99-L154)
