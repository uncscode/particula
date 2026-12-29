# particula.coupling.flow_replay

*module*

Accepted grid intervals and native trajectory replay, with SI metadata.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L1-L1)

## particula.coupling.flow_replay._FRAME_FIELDS

*attribute* · *module attribute*

```python
_FRAME_FIELDS = ('air', 'transfer', 'mixing', 'speed', 'diffusivity')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L36-L36)

## particula.coupling.flow_replay._MASS_UNITS

*attribute* · *module attribute*

```python
_MASS_UNITS = {: _UNITS, 'transfer': 'kg dry air outward', 'mixing': 'kg dry air', 'dry_air_mass': 'kg dry air per cell'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L30-L35)

## particula.coupling.flow_replay._UNITS

*attribute* · *module attribute*

```python
_UNITS = {'air': ['m/s', 'm/s', 'm/s', 'K', 'Pa', 'kg/kg dry air'], 'time': 's', 'coordinates': 'm', 'transfer': 'm3 outward', 'mixing': 'm3', 'diffusivity': 'm2/s along grid lines', 'speed': 'm/s reference'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L19-L27)

## particula.coupling.flow_replay.GridReplay

*class*

```python
class GridReplay(FlowStrategy)
```

Bases: `particula.coupling.flows.FlowStrategy`

Immutable forcing with fixed geometry and exact interval transfers.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L133-L284)

### particula.coupling.flow_replay.GridReplay.frames

*attribute* · *instance attribute*

```python
frames = tuple((validated_interval(grid, f) for f in frames))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L142-L142)

### particula.coupling.flow_replay.GridReplay.grid

*attribute* · *instance attribute*

```python
grid = grid
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L140-L140)

### particula.coupling.flow_replay.GridReplay.identity

*attribute* · *instance attribute*

```python
identity = digest.hexdigest()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L168-L168)

### particula.coupling.flow_replay.GridReplay.provenance

*attribute* · *instance attribute*

```python
provenance = provenance
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L141-L141)

### particula.coupling.flow_replay.GridReplay.times

*attribute* · *instance attribute*

```python
times = np.array([self.frames[0].start, *[f.end for f in self.frames]], dtype=np.float64)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L152-L155)

### particula.coupling.flow_replay.GridReplay.__init__

*method*

```python
def __init__(grid, frames, provenance)
```

Validate field alignment, shared faces and accepted times.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L136-L168)

### particula.coupling.flow_replay.GridReplay.interval

*method*

```python
def interval(grid, start, end, mixing=None, *, device='cpu')
```

Return the exact next recorded interval on matching geometry.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L200-L214)

### particula.coupling.flow_replay.GridReplay.load

*method* · *classmethod*

```python
def load(path)
```

Read versioned numerical data without pickle.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L258-L284)

### particula.coupling.flow_replay.GridReplay.net_volume_gain_fraction

*method*

```python
def net_volume_gain_fraction() -> NDArray[np.float64]
```

Report net advective air gain in units of each cell's volume.

**Returns**

- (`NDArray[np.float64]`) — A dimensionless array of shape (intervals, cells). Row i gives
- (`NDArray[np.float64]`) — inflow minus outflow (m³) from times[i] to times[i + 1], divided
- (`NDArray[np.float64]`) — by each physical cell volume (m³) in cell ID order. Positive
- (`NDArray[np.float64]`) — values indicate gain and negative values indicate loss.

**Raises**

- `ValueError` — Only volume-based forcing has transfers in m³.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L216-L234)

### particula.coupling.flow_replay.GridReplay.record

*method* · *classmethod*

```python
def record(grid, provider, times, mixing=None, *, provenance, device='cpu')
```

Record forcing through each endpoint, honoring short advances.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L170-L198)

### particula.coupling.flow_replay.GridReplay.save

*method*

```python
def save(path)
```

Write the forcing, geometry, conventions and provenance.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L236-L256)

### particula.coupling.flow_replay.GridReplay.trajectory

*method*

```python
def trajectory(parcel_id)
```

Inherited from: `particula.coupling.flows.FlowStrategy`

Return a recorded native parcel history by stable identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L41-L43)

## particula.coupling.flow_replay.LiveGrid

*class*

```python
class LiveGrid
```

A host-driven grid binding, retaining accepted forcing for replay.

Supply a matched recorded prefix when reopening a host restart. The source
ID identifies the host experiment and its authoritative field schema.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L287-L326)

### particula.coupling.flow_replay.LiveGrid.frames

*attribute* · *instance attribute*

```python
frames = list(history.frames) if history else []
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L316-L316)

### particula.coupling.flow_replay.LiveGrid.grid

*attribute* · *instance attribute*

```python
grid = grid
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L302-L302)

### particula.coupling.flow_replay.LiveGrid.identity

*attribute* · *instance attribute*

```python
identity = digest.hexdigest()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L309-L309)

### particula.coupling.flow_replay.LiveGrid.provenance

*attribute* · *instance attribute*

```python
provenance = source_id
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L303-L303)

### particula.coupling.flow_replay.LiveGrid.start

*attribute* · *instance attribute*

```python
start = float(start)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L304-L304)

### particula.coupling.flow_replay.LiveGrid.times

*attribute* · *instance attribute*

```python
times = [self.start, *[f.end for f in self.frames]]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L317-L317)

### particula.coupling.flow_replay.LiveGrid.__init__

*method*

```python
def __init__(grid, start, source_id, history=None)
```

Bind geometry and optionally restore its accepted history.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L294-L317)

### particula.coupling.flow_replay.LiveGrid.commit

*method*

```python
def commit(frame)
```

Retain the accepted immutable forcing after a successful step.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L323-L326)

### particula.coupling.flow_replay.LiveGrid.recording

*method*

```python
def recording()
```

Export the accepted history through the standard replay path.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L319-L321)

## particula.coupling.flow_replay.TrajectoryReplay

*class* · *dataclass*

```python
class TrajectoryReplay(FlowStrategy)
```

Bases: `particula.coupling.flows.FlowStrategy`

Offer one named trajectory using the existing CSV/JSON record.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L68-L78)

### particula.coupling.flow_replay.TrajectoryReplay.trace

*attribute* · *instance attribute*

```python
trace: ParcelTrace
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L72-L72)

### particula.coupling.flow_replay.TrajectoryReplay.__init__

*method*

```python
def __init__(trace: ParcelTrace) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L0-L0)

### particula.coupling.flow_replay.TrajectoryReplay.trajectory

*method*

```python
def trajectory(parcel_id)
```

Retrieve the recorded forcing without spatial extrapolation.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L74-L78)

### particula.coupling.flow_replay.TrajectoryReplay.interval

*method*

```python
def interval(grid, start, end, mixing, *, device='cpu')
```

Inherited from: `particula.coupling.flows.FlowStrategy`

Offer a grid interval or reject an incompatible provider.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L37-L39)

## particula.coupling.flow_replay._dry_mass

*function*

```python
def _dry_mass(value, transfer)
```

Check the fixed dry-air reference mass and local balance.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L81-L95)

## particula.coupling.flow_replay.frozen_array

*function*

```python
def frozen_array(value, shape)
```

Validate, copy and freeze a finite float64 array.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L59-L65)

## particula.coupling.flow_replay.same_carrier

*function*

```python
def same_carrier(first, second)
```

Compare the reference cell masses (or the volume convention).

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L39-L41)

## particula.coupling.flow_replay.save_archive

*function*

```python
def save_archive(path, metadata, **arrays)
```

Atomically replace an archive after all arrays have been written.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L44-L56)

## particula.coupling.flow_replay.validated_interval

*function*

```python
def validated_interval(grid, f)
```

Copy an interval and check shared faces, mixing and boundary rules.

Fixed dry-air mass requires balanced transfers in every cell. Volume
transfers may leave a net gain or loss within a cell.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L98-L130)
