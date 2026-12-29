# particula.data.collection

*module*

Keep heterogeneous instrument products and campaign annotations together.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L1-L1)

## particula.data.collection.MeasurementCollection

*class*

```python
class MeasurementCollection(Mapping[str, Measurement])
```

Bases: ``

Named products from a campaign with independent clocks, grids and QC.

**Parameters**

- `members` (`Mapping[str, Measurement]`) — Unique logical instrument names mapped to measurements.
- `events` (`Sequence[CampaignEvent]`) (default: `()`) — Time-bounded annotations scoped to a member or one field.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L27-L254)

### particula.data.collection.MeasurementCollection._bounds

*attribute* · *instance attribute*

```python
_bounds: tuple[datetime, datetime] | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L64-L64)

### particula.data.collection.MeasurementCollection._members

*attribute* · *instance attribute*

```python
_members = dict(members)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L42-L42)

### particula.data.collection.MeasurementCollection.events

*attribute* · *instance attribute*

```python
events = tuple(events)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L53-L53)

### particula.data.collection.MeasurementCollection.__getitem__

*method*

```python
def __getitem__(key: str) -> Measurement
```

Return one typed member within the collection selection.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L74-L82)

### particula.data.collection.MeasurementCollection.__init__

*method*

```python
def __init__(members: Mapping[str, Measurement], *, events: Sequence[CampaignEvent] = ()) -> None
```

Validate member names and event scopes without joining records.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L35-L64)

### particula.data.collection.MeasurementCollection.__iter__

*method*

```python
def __iter__() -> Iterator[str]
```

Iterate over member names in insertion order.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L70-L72)

### particula.data.collection.MeasurementCollection.__len__

*method*

```python
def __len__() -> int
```

Return the number of named products.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L66-L68)

### particula.data.collection.MeasurementCollection.average

*method*

```python
def average(every: str | timedelta, origin: datetime, weighting: str, fields: dict[str, list[str]], exposure: dict[str, str] | None = None, exclude_events: Sequence[str] = (), exclude_flags: dict[str, list[str]] | None = None, exclude_repaired: bool = False) -> WindowComparison
```

Aggregate each selected field on one origin-anchored UTC grid.

With verified exposure, each field's ``.coverage`` is its
``.exposure_s`` divided by the window duration inside the selection,
in seconds. A partial edge window can therefore have coverage 1.0.
For a fully sampled 24-hour window, require 86,400 seconds of
exposure.

**Parameters**

- `every` (`str | timedelta`) — Fixed window width, e.g. '1m'.
- `origin` (`datetime`) — Offset-aware instant anchoring window boundaries.
- `weighting` (`str`) — 'sample' for equal-weight means or 'exposure' for verified interval overlap. Actual counts sum under 'sample'.
- `fields` (`dict[str, list[str]]`) — Per-member scalar or common-grid spectrum field names.
- `exposure` (`dict[str, str] | None`) (default: `None`) — Verified duration in seconds per member, starting at the scan timestamp. Nominal scan or retrace times are insufficient.
- `exclude_events` (`Sequence[str]`) (default: `()`) — One event kind or a sequence of kinds to omit within their field or member scope.
- `exclude_flags` (`dict[str, list[str]] | None`) (default: `None`) — Vendor or derived flags to omit by member.
- `exclude_repaired` (`bool`) (default: `False`) — Omit reconstructed records if true.

**Returns**

- (`WindowComparison`) — A comparison with aggregation provenance and a lazy aligned table.
- (`WindowComparison`) — Empty scalar windows have zero contributors and a null value.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L95-L150)

### particula.data.collection.MeasurementCollection.match_nearest

*method*

```python
def match_nearest(left: str, right: str, *, tolerance: str | timedelta) -> pl.LazyFrame
```

Match to the nearest right timestamp within an explicit tolerance.

**Returns**

- (`pl.LazyFrame`) — All left observations with qualified columns, nullable right
- (`pl.LazyFrame`) — observations and signed right-minus-left offset in nanoseconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L152-L196)

### particula.data.collection.MeasurementCollection.open

*method* · *classmethod*

```python
def open(destination: str | PathLike[str]) -> Self
```

Reopen a relocated campaign and verify each referenced member ID.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L225-L254)

### particula.data.collection.MeasurementCollection.save

*method*

```python
def save(destination: str | PathLike[str]) -> None
```

Save the campaign and its members atomically under one root.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L198-L223)

### particula.data.collection.MeasurementCollection.select_time

*method*

```python
def select_time(start: datetime | str, stop: datetime | str) -> Self
```

Select a half-open interval using timezone-aware bounds.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/collection.py#L84-L93)
