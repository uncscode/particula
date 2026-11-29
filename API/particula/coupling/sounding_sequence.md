# particula.coupling.sounding_sequence

*module*

Time-dependent profile forcing for moving air and fixed finite volumes.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L1-L1)

## particula.coupling.sounding_sequence.ChangingSoundingFlow

*class* · *dataclass*

```python
class ChangingSoundingFlow(SpatialFlow)
```

Bases: `particula.coupling.flows.SpatialFlow`

Interpolate atmospheric profiles over level ground or a fixed dune.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L22-L176)

### particula.coupling.sounding_sequence.ChangingSoundingFlow.sequence

*attribute* · *instance attribute*

```python
sequence: SoundingSequence
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L26-L26)

### particula.coupling.sounding_sequence.ChangingSoundingFlow.terrain

*attribute* · *class attribute* · *instance attribute*

```python
terrain: tuple | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L27-L27)

### particula.coupling.sounding_sequence.ChangingSoundingFlow.__init__

*method*

```python
def __init__(sequence: SoundingSequence, terrain: tuple | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L0-L0)

### particula.coupling.sounding_sequence.ChangingSoundingFlow.__post_init__

*method*

```python
def __post_init__()
```

Check that the common profile spans the entire prescribed dune.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L29-L34)

### particula.coupling.sounding_sequence.ChangingSoundingFlow._provider

*method*

```python
def _provider(profile)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L36-L39)

### particula.coupling.sounding_sequence.ChangingSoundingFlow.interval

*method*

```python
def interval(grid, start, end, mixing=None, *, device='cpu')
```

Split at knots and face reversals before integrating linear flux.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L148-L176)

### particula.coupling.sounding_sequence.ChangingSoundingFlow.parcel_trace

*method*

```python
def parcel_trace(parcel_id, xyz, time, aerosol, *, provenance)
```

Integrate each linear time segment and retain the profile knots.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L53-L146)

### particula.coupling.sounding_sequence.ChangingSoundingFlow.reference_air

*method*

```python
def reference_air(grid, coord, time, device)
```

Sample pointwise atmosphere on the fixed grid geometry.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L47-L51)

### particula.coupling.sounding_sequence.ChangingSoundingFlow.sample

*method*

```python
def sample(xyz, time, *, device='cpu')
```

Sample world positions within the common profile coverage.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L41-L45)

### particula.coupling.sounding_sequence.ChangingSoundingFlow.trajectory

*method*

```python
def trajectory(parcel_id)
```

Inherited from: `particula.coupling.flows.FlowStrategy`

Return a recorded native parcel history by stable identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L41-L43)
