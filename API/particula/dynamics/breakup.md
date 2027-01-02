# particula.dynamics.breakup

*module*

Spontaneous particle breakup on a discrete mass grid (Theory §5.5).

The loss and daughter terms follow Eqs. 5.5.1.1–2, with the mass condition
of Gabriel and Salvarani (2016), https://arxiv.org/abs/1309.2480.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/breakup.py#L1-L1)

## particula.dynamics.breakup.Breakup

*class*

```python
class Breakup(RunnableABC)
```

Bases: `particula.runnable.RunnableABC`

Break neutral particles into smaller pieces in discrete CPU bins.

Use a fresh instance per simulation. All boxes use the same mass grid
and rates. Within each box, every bin must have the same fixed material
mass fractions. Only represented counts change. Inherited ``rate``
returns the net resolved tendency in m⁻³ s⁻¹, shape (boxes, bins).

**Parameters**

- `mass` (`ArrayLike`) — Strictly increasing positive bin masses in kg, shape (bins,). The first mass is the cutoff for unresolved fragments.
- `breakup_rate` (`ArrayLike`) — Nonnegative rates in s⁻¹, shape (bins,). For explicit Euler stepping, each rate times the substep in seconds must be at most one, including in initially empty bins.
- `daughter_density` (`Callable[[NDArray[np.float64], float], ArrayLike]`) — Function of a 2-D array of daughter masses and a scalar parent mass (both kg). Return nonnegative pieces per kg as a scalar or matching array. Use a smooth density whose mass integral recovers each parent to 1e-12 relative accuracy with 64-point Gauss–Legendre quadrature per interval. Require finite yield with at most 1e-12 of the estimated fine pieces below 2⁻¹⁰⁴ times the cutoff.
- `daughter_yield` (`ArrayLike | None`) (default: `None`) — Optional independent expected pieces per burst, shape (bins,). Supply this to reject a mismatch in the number integral, which the mass check alone cannot detect.

Each successful substep accumulates the number and mass crossing below
the cutoff. Fines do not break again. Read both counters alongside the
remaining bin inventory. Neither counter is part of the aerosol.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/breakup.py#L124-L278)

### particula.dynamics.breakup.Breakup._composition

*attribute* · *instance attribute*

```python
_composition: NDArray[np.float64] | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/breakup.py#L194-L194)

### particula.dynamics.breakup.Breakup._fines

*attribute* · *instance attribute*

```python
_fines = np.empty((0, 2))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/breakup.py#L193-L193)

### particula.dynamics.breakup.Breakup._mass

*attribute* · *instance attribute*

```python
_mass = _nonnegative('mass', mass)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/breakup.py#L163-L163)

### particula.dynamics.breakup.Breakup._net_loss

*attribute* · *instance attribute*

```python
_net_loss = self._mass @ self._resolved + self._unresolved[1] / self._mass
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/breakup.py#L190-L192)

### particula.dynamics.breakup.Breakup._rates

*attribute* · *instance attribute*

```python
_rates = _nonnegative('breakup_rate', breakup_rate)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/breakup.py#L171-L171)

### particula.dynamics.breakup.Breakup._same_bin

*attribute* · *instance attribute*

```python
_same_bin = self._resolved.diagonal().copy()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/breakup.py#L188-L188)

### particula.dynamics.breakup.Breakup._bulk_layout

*attribute* · *class attribute* · *instance attribute*

```python
_bulk_layout: BulkLayout | None = None
```

Inherited from: `particula.runnable.RunnableABC`

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L163-L163)

### particula.dynamics.breakup.Breakup.fines_mass

*property*

```python
fines_mass: NDArray[np.float64]
```

Cumulative kg per box, empty until first positive step.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/breakup.py#L202-L204)

### particula.dynamics.breakup.Breakup.fines_number

*property*

```python
fines_number: NDArray[np.float64]
```

Cumulative pieces per box, empty until first positive step.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/breakup.py#L197-L199)

### particula.dynamics.breakup.Breakup.__init__

*method*

```python
def __init__(mass: ArrayLike, breakup_rate: ArrayLike, daughter_density: Callable[[NDArray[np.float64], float], ArrayLike], daughter_yield: ArrayLike | None = None) -> None
```

Integrate the supplied daughter law once on the fixed grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/breakup.py#L154-L194)

### particula.dynamics.breakup.Breakup._execute_box

*method*

```python
def _execute_box(aerosol, time_step, sub_steps=1)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/breakup.py#L237-L263)

### particula.dynamics.breakup.Breakup._prepare_commit

*method*

```python
def _prepare_commit(workers, uses_context)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/breakup.py#L265-L278)

### particula.dynamics.breakup.Breakup._rate_box

*method*

```python
def _rate_box(aerosol)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/breakup.py#L228-L235)

### particula.dynamics.breakup.Breakup._validate_batch

*method*

```python
def _validate_batch(aerosol)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/breakup.py#L209-L226)

### particula.dynamics.breakup.Breakup._writer_fields

*method*

```python
def _writer_fields(aerosol)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/breakup.py#L206-L207)

### particula.dynamics.breakup.Breakup.__or__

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

### particula.dynamics.breakup.Breakup._advance_box

*method*

```python
def _advance_box(aerosol, time_step)
```

Inherited from: `particula.runnable.RunnableABC`

Dispatch one staged interval through the native extension seam.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L260-L262)

### particula.dynamics.breakup.Breakup._box_worker

*method*

```python
def _box_worker(box, boxes, transaction)
```

Inherited from: `particula.runnable.RunnableABC`

Create isolated hook state for a single box.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L248-L250)

### particula.dynamics.breakup.Breakup._is_stochastic

*method*

```python
def _is_stochastic(aerosol)
```

Inherited from: `particula.runnable.RunnableABC`

Report whether this process requires independent box streams.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L244-L246)

### particula.dynamics.breakup.Breakup._publish_batch

*method*

```python
def _publish_batch(aerosol, candidate, writers)
```

Inherited from: `particula.runnable.RunnableABC`

Commit all boxes together after successful staging.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L233-L235)

### particula.dynamics.breakup.Breakup.execute

*method*

```python
def execute(aerosol: Aerosol, time_step: float, sub_steps: int = 1, *, context=None, time: float = 0.0) -> Aerosol
```

Inherited from: `particula.runnable.RunnableABC`

Advance every box, committing atomically after each process substep.

Contexts own independent logical-box random streams. Completed substeps
remain committed if a later one fails. Custom subclasses overriding
this method retain responsibility for their own execution semantics.

[View source](https://github.com/uncscode/particula/blob/main/particula/runnable.py#L178-L231)

### particula.dynamics.breakup.Breakup.prepare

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

### particula.dynamics.breakup.Breakup.rate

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

### particula.dynamics.breakup.Breakup.resume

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

## particula.dynamics.breakup._nonnegative

*function*

```python
def _nonnegative(name: str, values: ArrayLike) -> NDArray[np.float64]
```

Own finite real values without silently dropping masks or phase.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/breakup.py#L16-L23)

## particula.dynamics.breakup._project

*function*

```python
def _project(matrix, mantissa, exponent, diagonal=None)
```

Apply daughter yields, optionally subtracting one parent per event.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/breakup.py#L76-L121)

## particula.dynamics.breakup._yields

*function*

```python
def _yields(mass, density)
```

Integrate one column per parent, keeping both daughter moments.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/breakup.py#L26-L73)
