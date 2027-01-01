# particula.coupling.grid_warp

*module*

Float64 Warp operations for prescribed field sampling and transport.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L1-L1)

## particula.coupling.grid_warp.F

*attribute* · *module attribute*

```python
F = Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L26-L26)

## particula.coupling.grid_warp.Index3

*attribute* · *module attribute*

```python
Index3 = Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L24-L24)

## particula.coupling.grid_warp.IntMatrix

*attribute* · *module attribute*

```python
IntMatrix = Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L22-L22)

## particula.coupling.grid_warp.Keys

*attribute* · *module attribute*

```python
Keys = Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L23-L23)

## particula.coupling.grid_warp.Position3

*attribute* · *module attribute*

```python
Position3 = Any
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L25-L25)

## particula.coupling.grid_warp._FACE_SCALE

*attribute* · *module attribute*

```python
_FACE_SCALE = wp.constant(wp.float64(2.0 ** 540))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L40-L40)

## particula.coupling.grid_warp._MIN_NORMAL

*attribute* · *module attribute*

```python
_MIN_NORMAL = wp.constant(wp.float64(2.0 ** -1022))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L39-L39)

## particula.coupling.grid_warp._MIX_FIRST

*attribute* · *module attribute*

```python
_MIX_FIRST = wp.constant(wp.uint64(13787848793156543929))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L252-L252)

## particula.coupling.grid_warp._MIX_SECOND

*attribute* · *module attribute*

```python
_MIX_SECOND = wp.constant(wp.uint64(10723151780598845931))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L253-L253)

## particula.coupling.grid_warp._TWO_PI

*attribute* · *module attribute*

```python
_TWO_PI = wp.constant(wp.float64(2.0 * np.pi))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L254-L254)

## particula.coupling.grid_warp._array

*function*

```python
def _array(values, device, dtype=F)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L35-L36)

## particula.coupling.grid_warp._contact_time

*function*

```python
def _contact_time(start: F, residual: F, elapsed: F, end: F)
```

Add an interior flight to the split substep clock in seconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L284-L298)

## particula.coupling.grid_warp._deposit

*function*

```python
def _deposit(state: FloatMatrix, i: int, gas: int, material: int, fraction: F)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L197-L201)

## particula.coupling.grid_warp._face_amount

*function*

```python
def _face_amount(transfer: F, measure: F, inventory: F, steps: F)
```

Apply the same scaled small-fraction calculation as NumPy.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L43-L52)

## particula.coupling.grid_warp._gather

*function*

```python
def _gather(i: int, j: int, nb: IntMatrix, incoming: FloatMatrix, outgoing: FloatMatrix, volume: FloatVector, inlet: FloatTensor, old: FloatMatrix, updated: FloatMatrix, imports: FloatMatrix, exports: FloatMatrix, steps: F)
```

Gather one conservative substep per cell and inventory lane.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L55-L88)

## particula.coupling.grid_warp._mix64

*function*

```python
def _mix64(x: wp.uint64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L257-L262)

## particula.coupling.grid_warp._normal_draw

*function*

```python
def _normal_draw(key: wp.uint64, interval: int, step: int, axis: int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L277-L281)

## particula.coupling.grid_warp._uniform_draw

*function*

```python
def _uniform_draw(key: wp.uint64, interval: int, step: int, lane: int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L265-L274)

## particula.coupling.grid_warp._uptake_occupied

*function*

```python
def _uptake_occupied(state: FloatMatrix, gas: int, number: int, material: int, retain: bool, fraction: F, scale: F, first: int, stop: int)
```

Require both count and existing material in the destination bin.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L223-L248)

## particula.coupling.grid_warp.accumulate

*function*

```python
def accumulate(ledger: FloatMatrix, increment: FloatMatrix)
```

Accumulate host-reported boundary totals on device.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L504-L508)

## particula.coupling.grid_warp.check_inventory

*function*

```python
def check_inventory(state: FloatMatrix, imports: FloatMatrix, exports: FloatMatrix, gases: int, bins: int, materials: int, mass_sum_limit: F, status: IntVector)
```

Mirror the host inventory checks and report only a failure code.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L156-L194)

## particula.coupling.grid_warp.diffuse_cells

*function*

```python
def diffuse_cells(interval: int, step: int, end: F, keys: Keys, fraction: FloatMatrix, neighbors: IntMatrix, shape: Index3, lo: Position3, width: Position3, jac_edge: FloatVector, bc: IntVector, pos: FloatMatrix, cells: IntVector, status: IntVector, event_time: FloatVector)
```

Sample conservative face exchanges on variable-K or mapped cells.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L417-L483)

## particula.coupling.grid_warp.field_totals

*function*

```python
def field_totals(state: FloatMatrix, total: FloatVector)
```

Reduce extensive fields at an observation boundary.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L486-L490)

## particula.coupling.grid_warp.move_particles

*function*

```python
def move_particles(interval: int, step: int, keys: Keys, diffusivity: Position3, start: F, residual: F, end: F, dt: F, shape: Index3, lo: Position3, width: Position3, bc: IntVector, jac: FloatVector, speed: FloatMatrix, slip: FloatVector, release: IntVector, pos: FloatMatrix, cell: IntVector, status: IntVector, event_time: FloatVector)
```

Advance each stable record through mapped cell faces.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L301-L414)

## particula.coupling.grid_warp.particle_totals

*function*

```python
def particle_totals(state: IntVector, inventory: FloatMatrix, total: FloatMatrix)
```

Reduce particle payloads by transport fate.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L493-L501)

## particula.coupling.grid_warp.transport

*function*

```python
def transport(nb: IntMatrix, incoming: FloatMatrix, outgoing: FloatMatrix, volume: FloatVector, inlet: FloatTensor, old: FloatMatrix, updated: FloatMatrix, imports: FloatMatrix, exports: FloatMatrix)
```

Gather face transfers already expressed per substep.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L91-L118)

## particula.coupling.grid_warp.transport_interval

*function*

```python
def transport_interval(nb: IntMatrix, incoming: FloatMatrix, outgoing: FloatMatrix, volume: FloatVector, inlet: FloatTensor, old: FloatMatrix, updated: FloatMatrix, imports: FloatMatrix, exports: FloatMatrix, steps: F)
```

Gather one equal share of the supplied interval's face transfers.

For indivisible subnormal inflows, GridRun supplies the rounded
substep inlet amount and a unit multiplier after division by steps.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L121-L153)

## particula.coupling.grid_warp.uptake

*function*

```python
def uptake(state: FloatMatrix, gas: int, number: int, material: int, fraction: F)
```

Transfer a supplied fraction for positive count in a validated field.

This kernel subtracts the transfer from the gas. A fraction rounded
to one leaves zero gas. Use GridRun with Uptake to resolve small
surviving masses from a first-order rate and interval duration.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/grid_warp.py#L204-L220)
