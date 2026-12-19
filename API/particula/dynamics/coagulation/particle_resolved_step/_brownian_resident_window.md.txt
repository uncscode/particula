# particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window

*module*

Private opt-in GPU-resident dry Brownian window for the G2 box.

This module provides a separate, opt-in Warp CUDA (``cuda:0``) resident
execution path for the original dry G2 alternating two-material box
(8192 represented members, 10 nm / 20 nm radii, density 1400 kg/m^3,
weights 1/2/4, 32/64 passes, 293 K, 101325 Pa), supporting both single-box
windows and concurrent multi-box batches sharing the same GPU kernels.

The default optimized mode carries the validated final scan of one pass
into the next within a segment and composes 16 parallel swap sequences.
Reference mode rescans every pass and performs serial swaps. Both
modes scan all slots at each segment boundary, including retries. Optimized
segments use two initial launches and nine more per pass. Reference mode
uses eight launches per pass.

Design and scientific boundary:
- Initial box validation, bounded raw PCG64 pool generation, and 1D integer
  volume-index ``s = a + 8*b`` transport lattice construction happen once on
  the host, followed by a single upfront upload to ``cuda:0``.
- Across passes inside a segment (0 -> 20 s or 20 -> 40 s), ordered counts,
  ordered masses, integer monomer tags, lattice indices, active-slot matching,
  16-bin grouped admission (0.25 ceiling), exact NumPy 2.3.4 PCG64
  Fisher-Yates permutation and ``(uint64 >> 11) * 2**-53`` ticket evaluation,
  disjoint tie-split updates, and Neumaier-compensated conservation checks
  stay entirely on device with no per-pass D2H, H2D, allocations, host
  callbacks, or synchronization waits.
- Batched execution processes independent boxes of identical initial weight
  and time step with launch counts independent of the batch size,
  preserving per-ID PCG64 streams, matching order, tags, debits, conservation,
  and fail-closed whole-segment rollback.
- Explicit host transfers occur only at initial upload, compact end-of-segment
  status checks, and explicit snapshots at 20 s and 40 s.
- Named numerical distinction (``G2-resident-lattice-v1``): single-particle
  Fuchs transport properties are looked up by integer volume index
  ``s = a + 8*b`` on a bounded precomputed lattice rather than re-evaluating
  ``_get_brownian_transport`` from accumulated fp64 species masses each pass.
  Out-of-range volume indices or off-lattice mass drift are rejected on device
  with full rollback to the last committed segment state.
- This path carries no inherited G2/G3/G6b qualification.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L1-L1)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.AlgorithmMode

*attribute* · *module attribute*

```python
AlgorithmMode = Literal['reference', 'optimized']
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L66-L66)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window._ADMISSION_CEILING

*attribute* · *module attribute*

```python
_ADMISSION_CEILING = 0.25
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L62-L62)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window._ALGORITHM_MODES

*attribute* · *module attribute*

```python
_ALGORITHM_MODES: tuple[AlgorithmMode, AlgorithmMode] = ('reference', 'optimized')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L67-L70)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window._DEFAULT_ALGORITHM_MODE

*attribute* · *module attribute*

```python
_DEFAULT_ALGORITHM_MODE: AlgorithmMode = 'optimized'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L71-L71)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window._DEFAULT_MAX_VOLUME_INDEX

*attribute* · *module attribute*

```python
_DEFAULT_MAX_VOLUME_INDEX = 4096
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L60-L60)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window._MAX_ALLOWED_VOLUME_INDEX

*attribute* · *module attribute*

```python
_MAX_ALLOWED_VOLUME_INDEX = 4096 + 8 * 4096
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L61-L61)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window._MAX_HOST_INPUT_BYTES

*attribute* · *module attribute*

```python
_MAX_HOST_INPUT_BYTES = 512 * 2 ** 20
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L64-L64)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window._MAX_HOST_POOL_BYTES

*attribute* · *module attribute*

```python
_MAX_HOST_POOL_BYTES = 512 * 2 ** 20
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L63-L63)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window._RESIDENT_LAW

*attribute* · *module attribute*

```python
_RESIDENT_LAW = 'G2-resident-lattice-v1/293K/101325Pa/PCG64/permutation-random/numpy-2.3.4'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L57-L59)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch

*class*

```python
class ResidentBrownianBatch
```

GPU-resident owner for a concurrent batch of dry G2 Brownian boxes.

Use :func:`open_resident_batch` or :func:`run_resident_batch` rather than
instantiating this class directly. All boxes share one initial weight,
step schedule, and read-only transport lattice while retaining distinct
uint32 box IDs, independent PCG64 streams, and isolated state rows. Any
box or host error during a segment rolls back the entire batch with no
partial publication. A failed restore or backup faults the owner.

A device rejection lists all failed IDs in input order. The first error
determines the exception type. For a deterministic rejection, start a
new batch with the original inputs and IDs of the unaffected boxes.
Retrying the unchanged batch will repeat a deterministic rejection.
If a launch was missed, retry the entire batch after successful
rollback and correction of the launch failure.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L582-L847)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch._batch_size

*attribute* · *instance attribute*

```python
_batch_size = len(self._box_ids)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L617-L617)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch._box_ids

*attribute* · *instance attribute*

```python
_box_ids = tuple(box_ids)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L616-L616)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch._closed

*attribute* · *instance attribute*

```python
_closed = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L621-L621)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch._committed

*attribute* · *instance attribute*

```python
_committed = (init_statuses, init_half_words)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L648-L648)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch._device_state

*attribute* · *instance attribute*

```python
_device_state = device_state
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L620-L620)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch._faulted

*attribute* · *instance attribute*

```python
_faulted = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L622-L622)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch._passes

*attribute* · *instance attribute*

```python
_passes = passes
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L618-L618)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch._seeds

*attribute* · *instance attribute*

```python
_seeds = tuple((list(seed) for seed in seeds))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L619-L619)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch.algorithm_mode

*property*

```python
algorithm_mode: AlgorithmMode
```

Return the explicit algorithm mode for this resident batch.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L693-L695)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch.allocated_bytes

*property*

```python
allocated_bytes: int
```

Return requested batch device array bytes, excluding overhead.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L708-L710)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch.batch_size

*property*

```python
batch_size: int
```

Return the number of independent boxes in this batch.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L678-L680)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch.box_ids

*property*

```python
box_ids: tuple[int, ...]
```

Return the ordered distinct uint32 box IDs in this batch.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L683-L685)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch.completed

*property*

```python
completed: int
```

Return the number of committed passes across the batch.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L698-L700)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch.identity

*property*

```python
identity: str
```

Return the distinct contract identifier for this resident path.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L688-L690)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch.time

*property*

```python
time: float
```

Return committed simulated time in seconds across the batch.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L703-L705)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch.__copy__

*method*

```python
def __copy__()
```

A second host clock cannot own the same mutable device arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L650-L652)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch.__enter__

*method*

```python
def __enter__() -> ResidentBrownianBatch
```

Return this open resident batch.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L658-L661)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch.__exit__

*method*

```python
def __exit__(exc_type, exc, tb) -> None
```

Close the batch when leaving a context block.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L663-L665)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch.__init__

*method*

```python
def __init__(box_ids: tuple[int, ...], weight: int, passes: int, max_volume_index: int, pool_size: int, identity: str, seeds: tuple[list[int], ...], device_state: Any, initial_totals: tuple[baseline._Totals, ...], algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE) -> None
```

Bind host shadow metadata to an initialized batched device state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L600-L648)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch.__reduce_ex__

*method*

```python
def __reduce_ex__(protocol)
```

Device handles are neither restart data nor copyable state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L654-L656)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch._require_live

*method*

```python
def _require_live() -> None
```

Reject operations on closed or faulted resident batches.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L667-L675)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch.advance_passes

*method*

```python
def advance_passes(n_passes: int) -> tuple[ResidentStatus, ...]
```

Execute ``n_passes`` concurrently across all boxes with rollback.

No D2H, H2D, device allocation, host callback, or wait occurs between
passes. One compact batched status readback occurs after the final
queued pass. Any error in any box restores the entire batch backup and
publishes nothing.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L729-L809)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch.advance_to_end

*method*

```python
def advance_to_end() -> tuple[ResidentStatus, ...]
```

Advance all boxes continuously from committed time to 40 s.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L819-L825)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch.advance_to_midpoint

*method*

```python
def advance_to_midpoint() -> tuple[ResidentStatus, ...]
```

Advance all boxes continuously from 0 s to the 20 s midpoint.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L811-L817)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch.close

*method*

```python
def close() -> None
```

Drop the owner's device reference and prevent further advances.

Other references, including retained tracebacks, may extend buffer
lifetimes beyond this call.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L839-L847)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch.pcg64_states

*method*

```python
def pcg64_states() -> tuple[dict[str, Any], ...]
```

Reconstruct committed NumPy PCG64 states for all boxes in order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L716-L727)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch.snapshots

*method*

```python
def snapshots() -> tuple[ParticleData, ...]
```

Download ordered counts and masses as detached SI ParticleData.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L827-L837)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianBatch.statuses

*method*

```python
def statuses() -> tuple[ResidentStatus, ...]
```

Return the last committed per-box statuses in input order.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L712-L714)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow

*class*

```python
class ResidentBrownianWindow
```

GPU-resident dry G2 Brownian window on Warp ``cuda:0``.

Use :func:`open_resident_window` or :func:`run_resident_window` rather than
instantiating this class directly. A window has one owner. Serialize
all calls, including observation and close, on the same CUDA stream.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L371-L579)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow._closed

*attribute* · *instance attribute*

```python
_closed = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L398-L398)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow._committed

*attribute* · *instance attribute*

```python
_committed = (ResidentStatus(box_id=box_id, weight=weight, passes=passes, completed=0, time=0.0, members=int(initial_totals.members), species=initial_totals.species, volume=float(initial_totals.volume), total_events=0, total_loss=0, rng_words_consumed=0, rng_pool_size=pool_size, allocated_bytes=int(device_state.allocated_bytes), max_volume_index=max_volume_index, identity=identity, algorithm_mode=mode), 0, 0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L402-L423)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow._device_state

*attribute* · *instance attribute*

```python
_device_state = device_state
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L397-L397)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow._faulted

*attribute* · *instance attribute*

```python
_faulted = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L399-L399)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow._passes

*attribute* · *instance attribute*

```python
_passes = passes
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L395-L395)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow._seed

*attribute* · *instance attribute*

```python
_seed = list(seed)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L396-L396)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow.algorithm_mode

*property*

```python
algorithm_mode: AlgorithmMode
```

Return the explicit algorithm mode for this resident window.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L458-L460)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow.allocated_bytes

*property*

```python
allocated_bytes: int
```

Return requested array bytes, excluding runtime overhead.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L473-L475)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow.completed

*property*

```python
completed: int
```

Return the number of committed passes.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L463-L465)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow.identity

*property*

```python
identity: str
```

Return the distinct contract identifier for this resident path.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L453-L455)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow.time

*property*

```python
time: float
```

Return committed simulated time in seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L468-L470)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow.__copy__

*method*

```python
def __copy__()
```

A second host clock cannot own the same mutable device arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L425-L427)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow.__enter__

*method*

```python
def __enter__() -> ResidentBrownianWindow
```

Return this open resident window.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L433-L436)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow.__exit__

*method*

```python
def __exit__(exc_type, exc, tb) -> None
```

Close the window when leaving a context block.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L438-L440)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow.__init__

*method*

```python
def __init__(box_id: int, weight: int, passes: int, max_volume_index: int, pool_size: int, identity: str, seed: list[int], device_state: Any, initial_totals: baseline._Totals, algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE) -> None
```

Bind host shadow metadata to an initialized device state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L379-L423)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow.__reduce_ex__

*method*

```python
def __reduce_ex__(protocol)
```

Device handles are neither restart data nor copyable state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L429-L431)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow._require_live

*method*

```python
def _require_live() -> None
```

Reject operations on closed or faulted resident windows.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L442-L450)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow.advance_passes

*method*

```python
def advance_passes(n_passes: int) -> ResidentStatus
```

Execute ``n_passes`` continuously on device with rollback on error.

No D2H, H2D, device allocation, host callback, or wait occurs between
passes. One compact status readback occurs after the final queued pass.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L488-L547)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow.advance_to_end

*method*

```python
def advance_to_end() -> ResidentStatus
```

Advance continuously from the current committed time to 40 s.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L557-L563)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow.advance_to_midpoint

*method*

```python
def advance_to_midpoint() -> ResidentStatus
```

Advance continuously from 0 s to the 20 s midpoint.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L549-L555)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow.close

*method*

```python
def close() -> None
```

Drop the owner's device reference and prevent further advances.

Other references, including retained tracebacks, may extend buffer
lifetimes beyond this call.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L571-L579)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow.pcg64_state

*method*

```python
def pcg64_state() -> dict[str, Any]
```

Reconstruct the exact committed NumPy PCG64 bit-generator state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L481-L486)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow.snapshot

*method*

```python
def snapshot() -> ParticleData
```

Read back ordered counts and masses as detached SI ParticleData.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L565-L569)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentBrownianWindow.status

*method*

```python
def status() -> ResidentStatus
```

Return the last committed status without synchronizing the device.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L477-L479)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentStatus

*class* · *dataclass*

```python
class ResidentStatus
```

Compact host-side status summary for a committed resident state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L336-L355)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentStatus.algorithm_mode

*attribute* · *class attribute* · *instance attribute*

```python
algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L355-L355)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentStatus.allocated_bytes

*attribute* · *instance attribute*

```python
allocated_bytes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L352-L352)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentStatus.box_id

*attribute* · *instance attribute*

```python
box_id: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L340-L340)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentStatus.completed

*attribute* · *instance attribute*

```python
completed: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L343-L343)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentStatus.identity

*attribute* · *instance attribute*

```python
identity: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L354-L354)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentStatus.max_volume_index

*attribute* · *instance attribute*

```python
max_volume_index: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L353-L353)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentStatus.members

*attribute* · *instance attribute*

```python
members: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L345-L345)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentStatus.passes

*attribute* · *instance attribute*

```python
passes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L342-L342)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentStatus.rng_pool_size

*attribute* · *instance attribute*

```python
rng_pool_size: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L351-L351)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentStatus.rng_words_consumed

*attribute* · *instance attribute*

```python
rng_words_consumed: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L350-L350)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentStatus.species

*attribute* · *instance attribute*

```python
species: tuple[float, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L346-L346)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentStatus.time

*attribute* · *instance attribute*

```python
time: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L344-L344)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentStatus.total_events

*attribute* · *instance attribute*

```python
total_events: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L348-L348)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentStatus.total_loss

*attribute* · *instance attribute*

```python
total_loss: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L349-L349)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentStatus.volume

*attribute* · *instance attribute*

```python
volume: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L347-L347)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentStatus.weight

*attribute* · *instance attribute*

```python
weight: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L341-L341)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentStatus.__init__

*method*

```python
def __init__(box_id: int, weight: int, passes: int, completed: int, time: float, members: int, species: tuple[float, float], volume: float, total_events: int, total_loss: int, rng_words_consumed: int, rng_pool_size: int, allocated_bytes: int, max_volume_index: int, identity: str, algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L0-L0)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentWindowRun

*class* · *dataclass*

```python
class ResidentWindowRun
```

Snapshots and committed statuses from a full 40 s resident run.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L358-L368)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentWindowRun.algorithm_mode

*attribute* · *class attribute* · *instance attribute*

```python
algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L368-L368)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentWindowRun.identity

*attribute* · *instance attribute*

```python
identity: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L367-L367)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentWindowRun.pcg64_state_40s

*attribute* · *instance attribute*

```python
pcg64_state_40s: dict[str, Any]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L366-L366)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentWindowRun.snapshot_20s

*attribute* · *instance attribute*

```python
snapshot_20s: ParticleData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L362-L362)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentWindowRun.snapshot_40s

*attribute* · *instance attribute*

```python
snapshot_40s: ParticleData
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L363-L363)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentWindowRun.status_20s

*attribute* · *instance attribute*

```python
status_20s: ResidentStatus
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L364-L364)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentWindowRun.status_40s

*attribute* · *instance attribute*

```python
status_40s: ResidentStatus
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L365-L365)

### particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.ResidentWindowRun.__init__

*method*

```python
def __init__(snapshot_20s: ParticleData, snapshot_40s: ParticleData, status_20s: ResidentStatus, status_40s: ResidentStatus, pcg64_state_40s: dict[str, Any], identity: str, algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L0-L0)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window._check_host_pool_budget

*function*

```python
def _check_host_pool_budget(batch_size: int, pool_size: int) -> int
```

Enforce bounded host raw PCG64 pool bytes for the entire batch.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L103-L115)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window._check_host_runtime

*function*

```python
def _check_host_runtime() -> None
```

Require the exact pinned Python/NumPy runtime before CUDA work.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L134-L142)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window._device_error

*function*

```python
def _device_error(status: int, failed_pass: int, *, box_id: int | None = None, batch_index: int | None = None) -> Exception
```

Build an exception for one device status, preserving its context.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L276-L302)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window._make_inspection

*function*

```python
def _make_inspection(counts: NDArray[np.float64], masses: NDArray[np.float64]) -> baseline._Inspection
```

Wrap detached single-box counts and masses as an inspection carrier.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L321-L333)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window._matches_initial_box

*function*

```python
def _matches_initial_box(box: ParticleData, reference: ParticleData) -> bool
```

Recognize exact copies of a validated, detached dry box.

Compare raw bits to distinguish signed zeros. Only plain owned arrays
qualify. Any other layout or representation takes the full validator.
The upload reads only the detached reference, never the caller's arrays.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L239-L273)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window._reconstruct_pcg64_state

*function*

```python
def _reconstruct_pcg64_state(seed: list[int], words_consumed: int, has_u32: int, u32_cache: int) -> dict[str, Any]
```

Reconstruct exact committed NumPy PCG64 bit-generator state.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L305-L318)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window._resident_identity

*function*

```python
def _resident_identity(max_volume_index: int, algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE) -> str
```

Return a distinct stream and numerical contract identifier.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L84-L95)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window._resolve_pool_size

*function*

```python
def _resolve_pool_size(batch_size: int, n_slots: int, passes: int, pool_size: int | None) -> int
```

Resolve and validate per-box and whole-batch host PCG64 pool bounds.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L118-L131)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window._validate_algorithm_mode

*function*

```python
def _validate_algorithm_mode(algorithm_mode: Any) -> AlgorithmMode
```

Validate an explicit resident algorithm mode without GPU allocation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L74-L81)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window._validate_batch_inputs

*function*

```python
def _validate_batch_inputs(particles: Any, box_ids: Any) -> tuple[tuple[ParticleData, ...], tuple[int, ...]]
```

Validate batch sequence containers and unique uint32 box IDs.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L209-L236)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window._validate_box_id

*function*

```python
def _validate_box_id(box_id: Any) -> int
```

Validate one unsigned 32-bit integer box ID.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L145-L149)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window._validate_controls

*function*

```python
def _validate_controls(box_id: int, time_step: float, temperature: float, pressure: float, max_volume_index: int, pool_size: int | None, ceiling: float, algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE) -> int
```

Validate scalar controls strictly without allocating GPU resources.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L185-L206)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window._validate_scalar_controls

*function*

```python
def _validate_scalar_controls(time_step: float, temperature: float, pressure: float, max_volume_index: int, pool_size: int | None, ceiling: float, algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE) -> int
```

Validate shared scalar controls without allocating GPU resources.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L152-L182)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.default_pool_size

*function*

```python
def default_pool_size(n_slots: int, passes: int) -> int
```

Return a conservative bounded raw PCG64 uint64 pool size per box.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L98-L100)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.open_resident_batch

*function*

```python
def open_resident_batch(particles: Sequence[ParticleData], *, box_ids: Sequence[int], time_step: float, temperature: float = 293.0, pressure: float = 101325.0, max_volume_index: int = _DEFAULT_MAX_VOLUME_INDEX, pool_size: int | None = None, algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE, _ceiling: float = _ADMISSION_CEILING) -> ResidentBrownianBatch
```

Validate a batch of dry G2 boxes and upload them once to ``cuda:0``.

All inputs, IDs, weights, host pool bounds, pinned runtime/device guards,
and whole-batch VRAM budgets are validated before any PCG64 draw or device
allocation occurs. The detached input arrays and raw random pool each
have a 512 MiB limit. These limits exclude temporary array storage.

**Parameters**

- `particles` (`Sequence[ParticleData]`) — Nonempty sequence of native resolved dry G2 boxes of identical initial weight (1, 2, or 4). Input arrays are never mutated.
- `box_ids` (`Sequence[int]`) — Sequence of distinct unsigned 32-bit PCG64 stream indices aligned with ``particles``.
- `time_step` (`float`) — Fixed pass duration in seconds, 1.25 (32 passes) or 0.625 (64 passes).
- `temperature` (`float`) (default: `293.0`) — Air temperature in K (must be 293.0).
- `pressure` (`float`) (default: `101325.0`) — Air pressure in Pa (must be 101325.0).
- `max_volume_index` (`int`) (default: `_DEFAULT_MAX_VOLUME_INDEX`) — Inclusive upper bound for the precomputed integer volume-index lattice ``s = a + 8*b`` (8..36864, default 4096).
- `pool_size` (`int | None`) (default: `None`) — Optional reduced per-box size of the upfront raw PCG64 uint64 pool. Defaults to ``passes * (2 * n_slots + 256)``.
- `algorithm_mode` (`AlgorithmMode`) (default: `_DEFAULT_ALGORITHM_MODE`) — Use ``"optimized"`` (default) to reuse validated scans within each segment, or ``"reference"`` to rescan every pass with the original shuffle.
- `_ceiling` (`float`) (default: `_ADMISSION_CEILING`) — Internal admission ceiling in ``(0, 0.25]`` for testing stricter admission rejection; cannot weaken 0.25.

**Returns**

- `Open` (`ResidentBrownianBatch`) — class:`ResidentBrownianBatch` holding preallocated ``cuda:0``
- (`ResidentBrownianBatch`) — buffers ready for concurrent multi-pass execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L999-L1147)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.open_resident_window

*function*

```python
def open_resident_window(particle: ParticleData, *, box_id: int, time_step: float, temperature: float = 293.0, pressure: float = 101325.0, max_volume_index: int = _DEFAULT_MAX_VOLUME_INDEX, pool_size: int | None = None, algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE, _ceiling: float = _ADMISSION_CEILING) -> ResidentBrownianWindow
```

Validate a dry G2 box and upload it once to ``cuda:0``.

**Parameters**

- `particle` (`ParticleData`) — One native resolved G2 box of alternating 10 nm and 20 nm monomers with density 1400 kg/m^3, 8192 represented members, and weight 1, 2, or 4. Input arrays are never mutated.
- `box_id` (`int`) — Stable unsigned 32-bit PCG64 stream index.
- `time_step` (`float`) — Fixed pass duration in seconds, 1.25 (32 passes) or 0.625 (64 passes).
- `temperature` (`float`) (default: `293.0`) — Air temperature in K (must be 293.0).
- `pressure` (`float`) (default: `101325.0`) — Air pressure in Pa (must be 101325.0).
- `max_volume_index` (`int`) (default: `_DEFAULT_MAX_VOLUME_INDEX`) — Inclusive upper bound for the precomputed integer volume-index lattice ``s = a + 8*b`` (8..36864, default 4096).
- `pool_size` (`int | None`) (default: `None`) — Optional reduced size of the upfront raw PCG64 uint64 pool. Defaults to ``passes * (2 * n_slots + 256)``.
- `algorithm_mode` (`AlgorithmMode`) (default: `_DEFAULT_ALGORITHM_MODE`) — Use ``"optimized"`` (default) to reuse validated scans within each segment, or ``"reference"`` to rescan every pass with the original shuffle.
- `_ceiling` (`float`) (default: `_ADMISSION_CEILING`) — Internal admission ceiling in ``(0, 0.25]`` for testing stricter admission rejection; cannot weaken 0.25.

**Returns**

- `Open` (`ResidentBrownianWindow`) — class:`ResidentBrownianWindow` holding preallocated ``cuda:0``
- (`ResidentBrownianWindow`) — buffers ready for continuous multi-pass execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L850-L953)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.run_resident_batch

*function*

```python
def run_resident_batch(particles: Sequence[ParticleData], *, box_ids: Sequence[int], time_step: float, temperature: float = 293.0, pressure: float = 101325.0, max_volume_index: int = _DEFAULT_MAX_VOLUME_INDEX, pool_size: int | None = None, algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE) -> tuple[ResidentWindowRun, ...]
```

Run a full 40 s resident batch with 20 s and 40 s snapshots per box.

Performs one upfront upload for the whole batch, continuous concurrent
on-device execution from 0 to 20 s, one explicit synchronized status check
and detached snapshot download at 20 s, continuous concurrent on-device
execution from 20 to 40 s, one explicit synchronized status check and
detached snapshot download at 40 s, and closure of the batch.

> **Note**
>
> Each returned :class:`ResidentStatus` records the owning batch's total
> requested device array bytes in ``allocated_bytes``; all physical,
> conservation, and PCG64 stream fields are per-box.

**Parameters**

- `particles` (`Sequence[ParticleData]`) — Nonempty sequence of native resolved dry G2 boxes of identical initial weight (1, 2, or 4). Input arrays are never mutated.
- `box_ids` (`Sequence[int]`) — Sequence of distinct unsigned 32-bit PCG64 stream indices aligned with ``particles``.
- `time_step` (`float`) — Fixed pass duration in seconds, 1.25 (32 passes) or 0.625 (64 passes).
- `temperature` (`float`) (default: `293.0`) — Air temperature in K (must be 293.0).
- `pressure` (`float`) (default: `101325.0`) — Air pressure in Pa (must be 101325.0).
- `max_volume_index` (`int`) (default: `_DEFAULT_MAX_VOLUME_INDEX`) — Inclusive upper bound for the precomputed integer volume-index lattice ``s = a + 8*b`` (8..36864, default 4096).
- `pool_size` (`int | None`) (default: `None`) — Optional reduced per-box size of the upfront raw PCG64 uint64 pool. Defaults to ``passes * (2 * n_slots + 256)``.
- `algorithm_mode` (`AlgorithmMode`) (default: `_DEFAULT_ALGORITHM_MODE`) — Use ``"optimized"`` (default) to reuse validated scans within each segment, or ``"reference"`` to rescan every pass with the original shuffle.

**Returns**

- (`ResidentWindowRun`) — Tuple of :class:`ResidentWindowRun` objects in the same order as
- (`...`) — ``particles`` and ``box_ids``.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L1150-L1224)

## particula.dynamics.coagulation.particle_resolved_step._brownian_resident_window.run_resident_window

*function*

```python
def run_resident_window(particle: ParticleData, *, box_id: int, time_step: float, temperature: float = 293.0, pressure: float = 101325.0, max_volume_index: int = _DEFAULT_MAX_VOLUME_INDEX, pool_size: int | None = None, algorithm_mode: AlgorithmMode = _DEFAULT_ALGORITHM_MODE) -> ResidentWindowRun
```

Run a full 40 s resident dry G2 window with 20 s and 40 s snapshots.

Performs one upfront upload, continuous on-device execution from 0 to 20 s,
one explicit status check and snapshot at 20 s, continuous on-device
execution from 20 to 40 s, one explicit status check and snapshot at 40 s,
and closure of the window.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/coagulation/particle_resolved_step/_brownian_resident_window.py#L956-L996)
