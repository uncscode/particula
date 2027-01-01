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

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L170-L402)

### particula.coupling.sounding_sequence.ChangingSoundingFlow.sequence

*attribute* · *instance attribute*

```python
sequence: SoundingSequence
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L174-L174)

### particula.coupling.sounding_sequence.ChangingSoundingFlow.terrain

*attribute* · *class attribute* · *instance attribute*

```python
terrain: tuple | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L175-L175)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L177-L182)

### particula.coupling.sounding_sequence.ChangingSoundingFlow._parcel_wind

*method*

```python
def _parcel_wind(eta, samples)
```

Integrate linear segments at a fixed height between sample times.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L295-L328)

### particula.coupling.sounding_sequence.ChangingSoundingFlow._provider

*method*

```python
def _provider(profile)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L184-L187)

### particula.coupling.sounding_sequence.ChangingSoundingFlow.interval

*method*

```python
def interval(grid, start, end, mixing=None, *, device='cpu')
```

Split at knots and face reversals before integrating linear flux.

Reversal times use the precision of the requested seconds (at least
float64). Rounding an interior reversal to a clock tick can affect
the volume exchanged during a very short frame. If a reversal rounds
onto a sounding knot in the accepted interval, raise ValueError.
Use a local time origin or a wider clock to improve resolution.
A finite frame can lie between knots whose difference overflows.
In that case only the time fractions use scaled seconds.
A nonzero layer mean wind that rounds to zero in the float64 profile
raises ValueError before computing transfers.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L330-L402)

### particula.coupling.sounding_sequence.ChangingSoundingFlow.parcel_trace

*method*

```python
def parcel_trace(parcel_id, xyz, time, aerosol, *, provenance)
```

Integrate each linear time segment and retain the profile knots.

Integrate the mean wind at the fixed streamline height, retaining
the measured vertical segments through cancellation. Raise ValueError
if a nonzero segment mean rounds to zero in float64.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L205-L293)

### particula.coupling.sounding_sequence.ChangingSoundingFlow.reference_air

*method*

```python
def reference_air(grid, coord, time, device)
```

Sample pointwise atmosphere on the fixed grid geometry.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L200-L203)

### particula.coupling.sounding_sequence.ChangingSoundingFlow.sample

*method*

```python
def sample(xyz, time, *, device='cpu')
```

Sample world positions within the common profile coverage.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L189-L198)

### particula.coupling.sounding_sequence.ChangingSoundingFlow.trajectory

*method*

```python
def trajectory(parcel_id)
```

Inherited from: `particula.coupling.flows.FlowStrategy`

Return a recorded native parcel history by stable identity.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/flows.py#L124-L126)

## particula.coupling.sounding_sequence._distinct_ratios

*function*

```python
def _distinct_ratios(pairs)
```

Keep one pair per exact ratio of opposite wind magnitudes.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L58-L65)

## particula.coupling.sounding_sequence._interpolated_ratios

*function*

```python
def _interpolated_ratios(sequence, i, field, heights, segments)
```

Find distinct exact reversals among vertically interpolated winds.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L68-L90)

## particula.coupling.sounding_sequence._ratio_keys

*function*

```python
def _ratio_keys(pairs)
```

Identify equal ratios of nonzero wind magnitudes without rounding.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L44-L55)

## particula.coupling.sounding_sequence._reversal_candidates

*function*

```python
def _reversal_candidates(sequence, i, field, levels, a, b, boundary)
```

Find candidate crossings without losing small layer speeds.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L93-L167)

## particula.coupling.sounding_sequence._rounded_reversal

*function*

```python
def _rounded_reversal(knot, other, wind, opposite)
```

Round a linear wind reversal once on the requested clock.

[View source](https://github.com/uncscode/particula/blob/main/particula/coupling/sounding_sequence.py#L24-L41)
