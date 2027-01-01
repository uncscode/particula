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

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L76-L909)

### particula.coupling.grid_run.GridRun._faulted

*attribute* · *instance attribute*

```python
_faulted = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L121-L121)

### particula.coupling.grid_run.GridRun._inlet_forcing

*attribute* · *instance attribute*

```python
_inlet_forcing = self.inlet
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L142-L142)

### particula.coupling.grid_run.GridRun.device

*attribute* · *instance attribute*

```python
device = wp.get_device(device)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L115-L115)

### particula.coupling.grid_run.GridRun.dispersion

*attribute* · *instance attribute*

```python
dispersion = dispersion
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L122-L122)

### particula.coupling.grid_run.GridRun.exports

*attribute* · *instance attribute*

```python
exports = np.zeros_like(a)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L147-L147)

### particula.coupling.grid_run.GridRun.forcing

*attribute* · *instance attribute*

```python
forcing = forcing
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L112-L112)

### particula.coupling.grid_run.GridRun.gpu

*attribute* · *instance attribute*

```python
gpu = self.device.is_cuda
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L116-L116)

### particula.coupling.grid_run.GridRun.grid

*attribute* · *instance attribute*

```python
grid = forcing.grid
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L113-L113)

### particula.coupling.grid_run.GridRun.imports

*attribute* · *instance attribute*

```python
imports = np.zeros_like(a)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L146-L146)

### particula.coupling.grid_run.GridRun.index

*attribute* · *instance attribute*

```python
index = 0
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L120-L120)

### particula.coupling.grid_run.GridRun.inlet

*attribute* · *instance attribute*

```python
inlet = inlet if self.gpu else inlet.copy()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L139-L139)

### particula.coupling.grid_run.GridRun.jump_neighbors

*attribute* · *instance attribute*

```python
jump_neighbors = self.neighbor if self.gpu else self._device_array(self.neighbor, wp.int32)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L177-L181)

### particula.coupling.grid_run.GridRun.lanes

*attribute* · *instance attribute*

```python
lanes = uptake.bind(layout) if uptake else ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L124-L124)

### particula.coupling.grid_run.GridRun.layout

*attribute* · *instance attribute*

```python
layout = layout
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L114-L114)

### particula.coupling.grid_run.GridRun.manual_records

*attribute* · *instance attribute*

```python
manual_records = len(self.releases)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L127-L127)

### particula.coupling.grid_run.GridRun.neighbor

*attribute* · *instance attribute*

```python
neighbor = self.grid.neighbors
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L143-L143)

### particula.coupling.grid_run.GridRun.owner

*attribute* · *instance attribute*

```python
owner = owner
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L119-L119)

### particula.coupling.grid_run.GridRun.releases

*attribute* · *instance attribute*

```python
releases = tuple(releases)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L125-L125)

### particula.coupling.grid_run.GridRun.scratch

*attribute* · *instance attribute*

```python
scratch = wp.empty_like(self.state)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L175-L175)

### particula.coupling.grid_run.GridRun.signature

*attribute* · *instance attribute*

```python
signature = digest.hexdigest()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L170-L170)

### particula.coupling.grid_run.GridRun.state

*attribute* · *instance attribute*

```python
state = a.copy()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L145-L145)

### particula.coupling.grid_run.GridRun.surface

*attribute* · *instance attribute*

```python
surface = surface
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L126-L126)

### particula.coupling.grid_run.GridRun.uptake

*attribute* · *instance attribute*

```python
uptake = uptake
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L123-L123)

### particula.coupling.grid_run.GridRun.volume

*attribute* · *instance attribute*

```python
volume = self.grid.volume
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L144-L144)

### particula.coupling.grid_run.GridRun.__init__

*method*

```python
def __init__(forcing, layout, inventory, *, releases=(), bed=None, surface=None, inlet=None, inlet_mixing_ratio=None, uptake=None, dispersion=None, owner='particula', device='cpu')
```

Bind forcing, inventory lanes and the execution device.

inlet supplies kg or count per m³ for volume-based transport.
inlet_mixing_ratio supplies kg or count per kg dry air for mass
forcing. Both broadcast to (cell, face, inventory lane).

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L90-L181)

### particula.coupling.grid_run.GridRun._advance_fields

*method*

```python
def _advance_fields(host_data, outgoing, incoming, dry_mass, sub, dt)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L425-L458)

### particula.coupling.grid_run.GridRun._advance_frame

*method*

```python
def _advance_frame(f, host)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L330-L373)

### particula.coupling.grid_run.GridRun._advance_particles

*method*

```python
def _advance_particles(i, start, step_dt, speed, k, jumps)
```

Traverse physical boundaries, then sample mapped mixing faces.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L520-L570)

### particula.coupling.grid_run.GridRun._apply_uptake

*method*

```python
def _apply_uptake(dt)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L587-L605)

### particula.coupling.grid_run.GridRun._check_checkpoint_particles

*method*

```python
def _check_checkpoint_particles(values, bed_mass, index)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L875-L909)

### particula.coupling.grid_run.GridRun._check_checkpoint_surface

*method*

```python
def _check_checkpoint_surface(archive, idx)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L855-L873)

### particula.coupling.grid_run.GridRun._device_array

*method*

```python
def _device_array(a, dtype=wp.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L200-L203)

### particula.coupling.grid_run.GridRun._emit_binned

*method*

```python
def _emit_binned()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L572-L585)

### particula.coupling.grid_run.GridRun._field_total

*method*

```python
def _field_total(a)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L718-L725)

### particula.coupling.grid_run.GridRun._history_id

*method*

```python
def _history_id(index)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L706-L713)

### particula.coupling.grid_run.GridRun._init_particles

*method*

```python
def _init_particles(bed)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L205-L297)

### particula.coupling.grid_run.GridRun._install_host

*method*

```python
def _install_host(a, imp, exp)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L630-L643)

### particula.coupling.grid_run.GridRun._prepare_inlet

*method* · *staticmethod*

```python
def _prepare_inlet(volume, ratio, layout, n)
```

Bind the inlet values to their declared carrier measure.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L183-L198)

### particula.coupling.grid_run.GridRun._read

*method*

```python
def _read(a)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L715-L716)

### particula.coupling.grid_run.GridRun._require_consistent

*method*

```python
def _require_consistent()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L700-L704)

### particula.coupling.grid_run.GridRun._stage_binned_fields

*method*

```python
def _stage_binned_fields(*args)
```

Keep the accepted fields intact even across several buffer swaps.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L375-L392)

### particula.coupling.grid_run.GridRun._step_schedule

*method*

```python
def _step_schedule(f, dt, cfl)
```

Bound the outgoing fraction and stochastic first-contact step.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L488-L518)

### particula.coupling.grid_run.GridRun._substep_inlet

*method*

```python
def _substep_inlet(incoming, steps)
```

Prepare fixed exterior amounts for indivisible tiny transfers.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L460-L486)

### particula.coupling.grid_run.GridRun._transport

*method*

```python
def _transport(outgoing, incoming, measure, steps, inlet)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L645-L698)

### particula.coupling.grid_run.GridRun._validate_fields

*method*

```python
def _validate_fields()
```

Check completed inventories without downloading CUDA fields.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L394-L423)

### particula.coupling.grid_run.GridRun._validate_host

*method*

```python
def _validate_host(f, h)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L607-L628)

### particula.coupling.grid_run.GridRun.advance

*method*

```python
def advance(host=None)
```

Transport and apply uptake once, rejecting unusable binned fields.

A ValueError for inconsistent occupancy or unrepresentable particle
mass leaves the run at the previous completed interval.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L299-L309)

### particula.coupling.grid_run.GridRun.advance_interval

*method*

```python
def advance_interval(frame, host=None)
```

Accept one live host interval and retain forcing for exact replay.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L311-L328)

### particula.coupling.grid_run.GridRun.budget

*method*

```python
def budget()
```

Reduce fields and resolved count, charge and kg by fate.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L727-L764)

### particula.coupling.grid_run.GridRun.checkpoint

*method*

```python
def checkpoint(path)
```

Write the state at a completed coupling boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L784-L809)

### particula.coupling.grid_run.GridRun.restore

*method*

```python
def restore(path)
```

Restore matching state at an accepted interval boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L811-L853)

### particula.coupling.grid_run.GridRun.snapshot

*method*

```python
def snapshot()
```

Download fields, stable IDs, xyz and event times.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L766-L782)

## particula.coupling.grid_run.HostTransport

*class* · *dataclass*

```python
class HostTransport
```

Already transported extensive inventories at a completed host interval.

imports and exports are nonnegative per-cell boundary totals over the
interval. Internal redistribution belongs to the host.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L61-L73)

### particula.coupling.grid_run.HostTransport.end

*attribute* · *instance attribute*

```python
end: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L70-L70)

### particula.coupling.grid_run.HostTransport.exports

*attribute* · *instance attribute*

```python
exports: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L73-L73)

### particula.coupling.grid_run.HostTransport.imports

*attribute* · *instance attribute*

```python
imports: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L72-L72)

### particula.coupling.grid_run.HostTransport.inventories

*attribute* · *instance attribute*

```python
inventories: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L71-L71)

### particula.coupling.grid_run.HostTransport.start

*attribute* · *instance attribute*

```python
start: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L69-L69)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L48-L58)

### particula.coupling.grid_run.Release.interval

*attribute* · *class attribute* · *instance attribute*

```python
interval: int = -1
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L58-L58)

### particula.coupling.grid_run.Release.particle

*attribute* · *instance attribute*

```python
particle: Particle
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L56-L56)

### particula.coupling.grid_run.Release.slip

*attribute* · *instance attribute*

```python
slip: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L57-L57)

### particula.coupling.grid_run.Release.__init__

*method*

```python
def __init__(particle: Particle, slip: float, interval: int = -1) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L0-L0)

## particula.coupling.grid_run._face_amount

*function*

```python
def _face_amount(transfer, measure, inventory, steps)
```

Move a donor fraction of each lane, using m³ or kg of dry air.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_run.py#L24-L45)
