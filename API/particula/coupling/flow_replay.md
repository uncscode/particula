# particula.coupling.flow_replay

*module*

Accepted grid intervals and native trajectory replay, with SI metadata.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L1-L1)

## particula.coupling.flow_replay._CLOCK_FORMAT

*attribute* · *module attribute*

```python
_CLOCK_FORMAT = [_LONG.nmant, _LONG.minexp, _LONG.maxexp]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L39-L39)

## particula.coupling.flow_replay._FRAME_FIELDS

*attribute* · *module attribute*

```python
_FRAME_FIELDS = ('air', 'transfer', 'mixing', 'speed', 'diffusivity')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L37-L37)

## particula.coupling.flow_replay._LONG

*attribute* · *module attribute*

```python
_LONG = np.finfo(np.longdouble)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L38-L38)

## particula.coupling.flow_replay._MASS_UNITS

*attribute* · *module attribute*

```python
_MASS_UNITS = {: _UNITS, 'transfer': 'kg dry air outward', 'mixing': 'kg dry air', 'dry_air_mass': 'kg dry air per cell'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L31-L36)

## particula.coupling.flow_replay._UNITS

*attribute* · *module attribute*

```python
_UNITS = {'air': ['m/s', 'm/s', 'm/s', 'K', 'Pa', 'kg/kg dry air'], 'time': 's', 'coordinates': 'm', 'transfer': 'm3 outward', 'mixing': 'm3', 'diffusivity': 'm2/s along grid lines', 'speed': 'm/s reference'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L20-L28)

## particula.coupling.flow_replay.GridReplay

*class*

```python
class GridReplay(FlowStrategy)
```

Bases: `particula.coupling.flows.FlowStrategy`

Immutable forcing with fixed geometry and exact interval transfers.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L206-L373)

### particula.coupling.flow_replay.GridReplay._archive_times

*attribute* · *instance attribute*

```python
_archive_times = self.times
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L232-L232)

### particula.coupling.flow_replay.GridReplay.frames

*attribute* · *instance attribute*

```python
frames = tuple((validated_interval(grid, f) for f in frames))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L215-L215)

### particula.coupling.flow_replay.GridReplay.grid

*attribute* · *instance attribute*

```python
grid = grid
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L213-L213)

### particula.coupling.flow_replay.GridReplay.identity

*attribute* · *instance attribute*

```python
identity = digest.hexdigest()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L257-L257)

### particula.coupling.flow_replay.GridReplay.provenance

*attribute* · *instance attribute*

```python
provenance = provenance
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L214-L214)

### particula.coupling.flow_replay.GridReplay.times

*attribute* · *instance attribute*

```python
times = np.array([self.frames[0].start, *[f.end for f in self.frames]])
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L225-L227)

### particula.coupling.flow_replay.GridReplay.__init__

*method*

```python
def __init__(grid, frames, provenance)
```

Validate field alignment, shared faces and accepted times.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L209-L257)

### particula.coupling.flow_replay.GridReplay.interval

*method*

```python
def interval(grid, start, end, mixing=None, *, device='cpu')
```

Return the exact next recorded interval on matching geometry.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L288-L302)

### particula.coupling.flow_replay.GridReplay.load

*method* · *classmethod*

```python
def load(path)
```

Read forcing, requiring matching precision for extended clocks.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L348-L373)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L304-L322)

### particula.coupling.flow_replay.GridReplay.record

*method* · *classmethod*

```python
def record(grid, provider, times, mixing=None, *, provenance, device='cpu')
```

Record forcing through each endpoint, honoring short advances.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L259-L286)

### particula.coupling.flow_replay.GridReplay.save

*method*

```python
def save(path)
```

Write forcing with a versioned clock, geometry and provenance.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L324-L346)

### particula.coupling.flow_replay.GridReplay.trajectory

*method*

```python
def trajectory(parcel_id)
```

Inherited from: `particula.coupling.flows.FlowStrategy`

Return a recorded native parcel history by stable identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L124-L126)

## particula.coupling.flow_replay.LiveGrid

*class*

```python
class LiveGrid
```

A host-driven grid binding, retaining accepted forcing for replay.

Supply a matched recorded prefix when reopening a host restart. The source
ID identifies the host experiment and its authoritative field schema.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L376-L414)

### particula.coupling.flow_replay.LiveGrid.frames

*attribute* · *instance attribute*

```python
frames = list(history.frames) if history else []
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L404-L404)

### particula.coupling.flow_replay.LiveGrid.grid

*attribute* · *instance attribute*

```python
grid = grid
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L387-L387)

### particula.coupling.flow_replay.LiveGrid.identity

*attribute* · *instance attribute*

```python
identity = digest.hexdigest()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L397-L397)

### particula.coupling.flow_replay.LiveGrid.provenance

*attribute* · *instance attribute*

```python
provenance = source_id
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L388-L388)

### particula.coupling.flow_replay.LiveGrid.start

*attribute* · *instance attribute*

```python
start = _clock_value(start)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L389-L389)

### particula.coupling.flow_replay.LiveGrid.times

*attribute* · *instance attribute*

```python
times = [self.start, *[f.end for f in self.frames]]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L405-L405)

### particula.coupling.flow_replay.LiveGrid.__init__

*method*

```python
def __init__(grid, start, source_id, history=None)
```

Bind geometry and optionally restore its accepted history.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L383-L405)

### particula.coupling.flow_replay.LiveGrid.commit

*method*

```python
def commit(frame)
```

Retain the accepted immutable forcing after a successful step.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L411-L414)

### particula.coupling.flow_replay.LiveGrid.recording

*method*

```python
def recording()
```

Export the accepted history through the standard replay path.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L407-L409)

## particula.coupling.flow_replay.TrajectoryReplay

*class* · *dataclass*

```python
class TrajectoryReplay(FlowStrategy)
```

Bases: `particula.coupling.flows.FlowStrategy`

Offer one named trajectory using the existing CSV/JSON record.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L140-L150)

### particula.coupling.flow_replay.TrajectoryReplay.trace

*attribute* · *instance attribute*

```python
trace: ParcelTrace
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L144-L144)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L146-L150)

### particula.coupling.flow_replay.TrajectoryReplay.interval

*method*

```python
def interval(grid, start, end, mixing, *, device='cpu')
```

Inherited from: `particula.coupling.flows.FlowStrategy`

Offer a grid interval or reject an incompatible provider.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L120-L122)

## particula.coupling.flow_replay._archive_intervals

*function*

```python
def _archive_intervals(meta, times)
```

Read ordinary boundary vectors or per-frame extended clocks.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L94-L108)

## particula.coupling.flow_replay._clock_value

*function*

```python
def _clock_value(value)
```

Keep wider seconds and reject integer clocks that would round.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L42-L58)

## particula.coupling.flow_replay._decode_time

*function*

```python
def _decode_time(text)
```

Restore each endpoint at its original arithmetic precision.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L74-L91)

## particula.coupling.flow_replay._dry_mass

*function*

```python
def _dry_mass(value, transfer)
```

Check the fixed dry-air reference mass and local balance.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L153-L167)

## particula.coupling.flow_replay._encode_time

*function*

```python
def _encode_time(value)
```

Encode wide seconds as an integer times a power of two.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L61-L71)

## particula.coupling.flow_replay.frozen_array

*function*

```python
def frozen_array(value, shape)
```

Validate, copy and freeze a finite float64 array.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L131-L137)

## particula.coupling.flow_replay.same_carrier

*function*

```python
def same_carrier(first, second)
```

Compare the reference cell masses (or the volume convention).

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L111-L113)

## particula.coupling.flow_replay.save_archive

*function*

```python
def save_archive(path, metadata, **arrays)
```

Atomically replace an archive after all arrays have been written.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L116-L128)

## particula.coupling.flow_replay.validated_interval

*function*

```python
def validated_interval(grid, f)
```

Copy an interval and check shared faces, mixing and boundary rules.

Fixed dry-air mass requires balanced transfers in every cell. Volume
transfers may leave a net gain or loss within a cell.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flow_replay.py#L170-L203)
