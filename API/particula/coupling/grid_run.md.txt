# particula.coupling.grid_run

*module*

Conservative fixed-grid execution and completed-interval checkpoints.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L1-L1)

## particula.coupling.grid_run.GridRun

*class*

```python
class GridRun
```

Carry named inventory and stable particles across accepted intervals.

CPU uses NumPy for conservative transport. Particle face traversal uses
the same compiled Warp operation on CPU and CUDA. Observation, checkpoint
and host-owned input are explicit synchronization boundaries. Binned
intervals also check a device status before accepting the fields.

Inside `citations.collect()`, a completed Particula field update
records the face exchange method. Host-supplied inventories bypass
that method. Replaying stored winds or releases gives no information
about which wind or emission model produced them.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L195-L1180)

### particula.coupling.grid_run.GridRun._faulted

*attribute* · *instance attribute*

```python
_faulted = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L246-L246)

### particula.coupling.grid_run.GridRun._inlet_forcing

*attribute* · *instance attribute*

```python
_inlet_forcing = self.inlet
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L267-L267)

### particula.coupling.grid_run.GridRun.device

*attribute* · *instance attribute*

```python
device = wp.get_device(device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L240-L240)

### particula.coupling.grid_run.GridRun.dispersion

*attribute* · *instance attribute*

```python
dispersion = dispersion
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L247-L247)

### particula.coupling.grid_run.GridRun.exports

*attribute* · *instance attribute*

```python
exports = np.zeros_like(a)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L272-L272)

### particula.coupling.grid_run.GridRun.forcing

*attribute* · *instance attribute*

```python
forcing = forcing
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L237-L237)

### particula.coupling.grid_run.GridRun.gpu

*attribute* · *instance attribute*

```python
gpu = self.device.is_cuda
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L241-L241)

### particula.coupling.grid_run.GridRun.grid

*attribute* · *instance attribute*

```python
grid = forcing.grid
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L238-L238)

### particula.coupling.grid_run.GridRun.imports

*attribute* · *instance attribute*

```python
imports = np.zeros_like(a)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L271-L271)

### particula.coupling.grid_run.GridRun.index

*attribute* · *instance attribute*

```python
index = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L245-L245)

### particula.coupling.grid_run.GridRun.inlet

*attribute* · *instance attribute*

```python
inlet = inlet if self.gpu else inlet.copy()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L264-L264)

### particula.coupling.grid_run.GridRun.jump_neighbors

*attribute* · *instance attribute*

```python
jump_neighbors = self.neighbor if self.gpu else self._device_array(self.neighbor, wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L305-L309)

### particula.coupling.grid_run.GridRun.lanes

*attribute* · *instance attribute*

```python
lanes = uptake.bind(layout) if uptake else ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L249-L249)

### particula.coupling.grid_run.GridRun.layout

*attribute* · *instance attribute*

```python
layout = layout
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L239-L239)

### particula.coupling.grid_run.GridRun.manual_records

*attribute* · *instance attribute*

```python
manual_records = len(self.releases)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L252-L252)

### particula.coupling.grid_run.GridRun.neighbor

*attribute* · *instance attribute*

```python
neighbor = self.grid.neighbors
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L268-L268)

### particula.coupling.grid_run.GridRun.owner

*attribute* · *instance attribute*

```python
owner = owner
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L244-L244)

### particula.coupling.grid_run.GridRun.releases

*attribute* · *instance attribute*

```python
releases = tuple(releases)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L250-L250)

### particula.coupling.grid_run.GridRun.scratch

*attribute* · *instance attribute*

```python
scratch = wp.empty_like(self.state)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L303-L303)

### particula.coupling.grid_run.GridRun.signature

*attribute* · *instance attribute*

```python
signature = digest.hexdigest()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L298-L298)

### particula.coupling.grid_run.GridRun.state

*attribute* · *instance attribute*

```python
state = a.copy()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L270-L270)

### particula.coupling.grid_run.GridRun.surface

*attribute* · *instance attribute*

```python
surface = surface
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L251-L251)

### particula.coupling.grid_run.GridRun.uptake

*attribute* · *instance attribute*

```python
uptake = uptake
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L248-L248)

### particula.coupling.grid_run.GridRun.volume

*attribute* · *instance attribute*

```python
volume = self.grid.volume
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L269-L269)

### particula.coupling.grid_run.GridRun.__init__

*method*

```python
def __init__(forcing, layout, inventory, *, releases=(), bed=None, surface=None, inlet=None, inlet_mixing_ratio=None, uptake=None, dispersion=None, owner='particula', device='cpu')
```

Bind forcing, inventory lanes and the execution device.

Initial gas masses (kg), counts and material masses (kg) are
stored in float64. If any nonzero value would round to zero,
construction raises ValueError before the first interval.

inlet supplies kg or count per m³ for volume-based transport.
inlet_mixing_ratio supplies kg or count per kg dry air for mass
forcing. Both broadcast to (cell, face, inventory lane). CPU, CUDA
and checkpoint signatures use the same float64 inlet values.
A nonzero inlet that would round to zero raises ValueError.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L209-L309)

### particula.coupling.grid_run.GridRun._advance_fields

*method*

```python
def _advance_fields(host_data, outgoing, incoming, dry_mass, sub, dt)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L600-L633)

### particula.coupling.grid_run.GridRun._advance_frame

*method*

```python
def _advance_frame(f, host)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L510-L548)

### particula.coupling.grid_run.GridRun._advance_particles

*method*

```python
def _advance_particles(i, clock, step_dt, speed, k, jumps)
```

Traverse physical boundaries, then sample mapped mixing faces.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L695-L748)

### particula.coupling.grid_run.GridRun._apply_uptake

*method*

```python
def _apply_uptake(dt)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L765-L802)

### particula.coupling.grid_run.GridRun._check_checkpoint_particles

*method*

```python
def _check_checkpoint_particles(values, bed_mass, index)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L1143-L1180)

### particula.coupling.grid_run.GridRun._check_checkpoint_surface

*method*

```python
def _check_checkpoint_surface(archive, idx)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L1108-L1126)

### particula.coupling.grid_run.GridRun._checkpoint_bed

*method*

```python
def _checkpoint_bed(pending)
```

Sum reserved material identically for checkpoint and restore.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L1128-L1141)

### particula.coupling.grid_run.GridRun._device_array

*method*

```python
def _device_array(a, dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L341-L344)

### particula.coupling.grid_run.GridRun._emit_binned

*method*

```python
def _emit_binned()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L750-L763)

### particula.coupling.grid_run.GridRun._field_total

*method*

```python
def _field_total(a)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L919-L926)

### particula.coupling.grid_run.GridRun._history_id

*method*

```python
def _history_id(index)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L907-L914)

### particula.coupling.grid_run.GridRun._init_particles

*method*

```python
def _init_particles(bed)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L392-L477)

### particula.coupling.grid_run.GridRun._initial_inventory

*method*

```python
def _initial_inventory(inventory, n)
```

Require each nonzero initial lane to survive float64 storage.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L311-L317)

### particula.coupling.grid_run.GridRun._install_host

*method*

```python
def _install_host(a, imp, exp)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L831-L844)

### particula.coupling.grid_run.GridRun._prepare_inlet

*method* · *staticmethod*

```python
def _prepare_inlet(volume, ratio, layout, n)
```

Return the measure, float64 table and schema 1 compatibility.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L319-L339)

### particula.coupling.grid_run.GridRun._read

*method*

```python
def _read(a)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L916-L917)

### particula.coupling.grid_run.GridRun._require_consistent

*method*

```python
def _require_consistent()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L901-L905)

### particula.coupling.grid_run.GridRun._reserve_bed

*method*

```python
def _reserve_bed(bed, manual)
```

Reserve only scheduled manual kg, independently of the patches.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L346-L390)

### particula.coupling.grid_run.GridRun._stage_binned_fields

*method*

```python
def _stage_binned_fields(*args)
```

Keep the accepted fields intact even across several buffer swaps.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L550-L567)

### particula.coupling.grid_run.GridRun._step_schedule

*method*

```python
def _step_schedule(f, dt, cfl)
```

Bound the outgoing fraction and stochastic first-contact step.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L663-L693)

### particula.coupling.grid_run.GridRun._substep_inlet

*method*

```python
def _substep_inlet(incoming, steps)
```

Prepare fixed exterior amounts for indivisible tiny transfers.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L635-L661)

### particula.coupling.grid_run.GridRun._transport

*method*

```python
def _transport(outgoing, incoming, measure, steps, inlet)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L846-L899)

### particula.coupling.grid_run.GridRun._validate_fields

*method*

```python
def _validate_fields()
```

Check completed inventories without downloading CUDA fields.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L569-L598)

### particula.coupling.grid_run.GridRun._validate_host

*method*

```python
def _validate_host(f, h)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L804-L829)

### particula.coupling.grid_run.GridRun.advance

*method*

```python
def advance(host=None)
```

Transport and apply uptake once, rejecting unusable binned fields.

A ValueError for inconsistent occupancy or unrepresentable particle
mass leaves the run at the previous completed interval.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L479-L489)

### particula.coupling.grid_run.GridRun.advance_interval

*method*

```python
def advance_interval(frame, host=None)
```

Accept one live host interval and retain forcing for exact replay.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L491-L508)

### particula.coupling.grid_run.GridRun.budget

*method*

```python
def budget()
```

Reduce fields and resolved count, charge and kg by fate.

With manual records, exact bed accounting also sums pending count,
charge and material mass across manual and surface records.

**Raises**

- `RuntimeError` — A grid step is incomplete.
- `FloatingPointError` — In exact accounting, a pending value is
nonfinite or converting a total to float64 overflows.
Pending count or charge can overflow even when bed mass fits.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L928-L1002)

### particula.coupling.grid_run.GridRun.checkpoint

*method*

```python
def checkpoint(path)
```

Write a completed boundary, recording explicit inlet precision.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L1022-L1049)

### particula.coupling.grid_run.GridRun.restore

*method*

```python
def restore(path)
```

Restore matching state at an accepted interval boundary.

Schema 1 did not record inlet dtype. Only use a legacy checkpoint
with the original native-order float64 inlet or no prescribed inlet.
Replay if the original dtype is unknown.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L1051-L1106)

### particula.coupling.grid_run.GridRun.snapshot

*method*

```python
def snapshot()
```

Download fields, stable IDs, xyz and event times.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L1004-L1020)

## particula.coupling.grid_run.HostTransport

*class* · *dataclass*

```python
class HostTransport
```

Already transported extensive inventories at a completed host interval.

imports and exports are nonnegative per-cell boundary totals over the
interval. Internal redistribution belongs to the host. GridRun rejects
negative values in wider floating arrays before rounding inventories
and both ledgers to float64. Each lane must balance after this rounding,
before uptake. The previous total plus imports must match the supplied
inventory plus exports (relative tolerance 1e-11, absolute tolerance 0).

For a single cell with only an export, round the export to float64
first, then subtract it from the stored inventory to get the remainder.
Rounding both shares independently can cause a trace gas budget to fail
even when the shares sum exactly in higher precision.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L171-L192)

### particula.coupling.grid_run.HostTransport.end

*attribute* · *instance attribute*

```python
end: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L189-L189)

### particula.coupling.grid_run.HostTransport.exports

*attribute* · *instance attribute*

```python
exports: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L192-L192)

### particula.coupling.grid_run.HostTransport.imports

*attribute* · *instance attribute*

```python
imports: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L191-L191)

### particula.coupling.grid_run.HostTransport.inventories

*attribute* · *instance attribute*

```python
inventories: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L190-L190)

### particula.coupling.grid_run.HostTransport.start

*attribute* · *instance attribute*

```python
start: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L188-L188)

### particula.coupling.grid_run.HostTransport.__init__

*method*

```python
def __init__(start: float, end: float, inventories: np.ndarray, imports: np.ndarray, exports: np.ndarray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L0-L0)

## particula.coupling.grid_run.Release

*class* · *dataclass*

```python
class Release
```

One stable particle record, slip (m/s) and launch interval.

A launch interval of -1 means initially airborne. Other records reserve
the specified particle inventory in the bed until that interval begins.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L158-L168)

### particula.coupling.grid_run.Release.interval

*attribute* · *class attribute* · *instance attribute*

```python
interval: int = -1
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L168-L168)

### particula.coupling.grid_run.Release.particle

*attribute* · *instance attribute*

```python
particle: Particle
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L166-L166)

### particula.coupling.grid_run.Release.slip

*attribute* · *instance attribute*

```python
slip: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L167-L167)

### particula.coupling.grid_run.Release.__init__

*method*

```python
def __init__(particle: Particle, slip: float, interval: int = -1) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L0-L0)

## particula.coupling.grid_run._exact_totals

*function*

```python
def _exact_totals(rows)
```

Sum finite inventory columns before rounding any subtotal.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L116-L122)

## particula.coupling.grid_run._face_amount

*function*

```python
def _face_amount(transfer, measure, inventory, steps)
```

Move a donor fraction of each lane, using m³ or kg of dry air.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L133-L155)

## particula.coupling.grid_run._particle_clocks

*function*

```python
def _particle_clocks(start, end, steps)
```

Yield float64 substep starts, their rounding residuals and ends (s).

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L100-L113)

## particula.coupling.grid_run._rounded

*function*

```python
def _rounded(totals, name)
```

Report a range error only at the final float64 conversion.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L125-L130)

## particula.coupling.grid_run._uptake_factors

*function*

```python
def _uptake_factors(rate, dt)
```

Return retain, fraction, scale and exact weak exposure for Warp.

For survival (retain=True), apply scale after multiplying the gas
by fraction. A positive first digit selects exact weak transfer in
place of the ordinary transfer fraction.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L36-L75)

## particula.coupling.grid_run._uptake_units

*function*

```python
def _uptake_units(rate, dt)
```

Return exact linear transfer per kg in units of 2**-1074 kg.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L27-L33)

## particula.coupling.grid_run._weak_product

*function*

```python
def _weak_product(initial, units)
```

Round weak transfer to the local float64 spacing in kg per cell.

For x = rate * dt at most about 2**-1022, the correction from x to
1 - exp(-x) is negative and at most x/2 relative to x. A linear
product of float64 gas and rate with even a 113-bit clock has at
most 219 significant bits. Only at an exact midpoint can the
correction affect rounding, and then the lower mass wins.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L78-L97)
