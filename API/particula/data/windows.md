# particula.data.windows

*module*

Aggregate independent UTC measurement tables on a common half-open grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L1-L1)

## particula.data.windows.CampaignEvent

*class* · *dataclass*

```python
class CampaignEvent
```

A half-open annotation on one deployment and optionally one channel.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L51-L74)

### particula.data.windows.CampaignEvent.field

*attribute* · *class attribute* · *instance attribute*

```python
field: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L59-L59)

### particula.data.windows.CampaignEvent.kind

*attribute* · *instance attribute*

```python
kind: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L55-L55)

### particula.data.windows.CampaignEvent.member

*attribute* · *instance attribute*

```python
member: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L58-L58)

### particula.data.windows.CampaignEvent.start

*attribute* · *instance attribute*

```python
start: datetime | str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L56-L56)

### particula.data.windows.CampaignEvent.stop

*attribute* · *instance attribute*

```python
stop: datetime | str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L57-L57)

### particula.data.windows.CampaignEvent.__init__

*method*

```python
def __init__(kind: str, start: datetime | str, stop: datetime | str, member: str, field: str | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L0-L0)

### particula.data.windows.CampaignEvent.record

*method*

```python
def record() -> dict
```

Return portable bounds in UTC and the scope of this annotation.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L61-L74)

## particula.data.windows.WindowComparison

*class*

```python
class WindowComparison
```

Member summaries on one common UTC grid, with aggregation provenance.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L108-L170)

### particula.data.windows.WindowComparison._frame

*attribute* · *instance attribute*

```python
_frame = frame
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L113-L113)

### particula.data.windows.WindowComparison.manifest

*attribute* · *instance attribute*

```python
manifest = deepcopy(metadata)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L114-L114)

### particula.data.windows.WindowComparison.__getitem__

*method*

```python
def __getitem__(member: str) -> pl.LazyFrame
```

Select the window key and all summaries for one campaign member.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L122-L128)

### particula.data.windows.WindowComparison.__init__

*method*

```python
def __init__(frame: pl.LazyFrame, metadata: dict) -> None
```

Bind the aligned query to its units and analysis policy.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L111-L114)

### particula.data.windows.WindowComparison.align_windows

*method*

```python
def align_windows(how: str = 'grid') -> pl.LazyFrame
```

Return the full grid, including empty windows, for lazy analysis.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L116-L120)

### particula.data.windows.WindowComparison.open

*method* · *classmethod*

```python
def open(destination: str | PathLike[str]) -> WindowComparison
```

Restore a window comparison and verify its aggregation provenance.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L144-L170)

### particula.data.windows.WindowComparison.save

*method*

```python
def save(destination: str | PathLike[str]) -> None
```

Write the comparison with its units, parents and window policy.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L130-L142)

## particula.data.windows._assign_windows

*function*

```python
def _assign_windows(frame: pl.LazyFrame, definitions: dict, support: str | None, weighting: str, anchor: int, step: int, low: int, high: int) -> pl.LazyFrame
```

Assign samples or clipped verified intervals to fixed window keys.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L314-L373)

## particula.data.windows._event_intervals

*function*

```python
def _event_intervals(events: list[CampaignEvent], field: str) -> list[tuple[int, int]]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L173-L187)

## particula.data.windows._exposure_summary

*function*

```python
def _exposure_summary(frame: pl.LazyFrame, grid: pl.LazyFrame, field: str, label: str, exclusions: list[tuple[int, int]], *, weighted_mean: bool, spectrum: bool) -> pl.LazyFrame
```

Measure retained scan support and optionally average interval means.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L203-L262)

## particula.data.windows._quality_filter

*function*

```python
def _quality_filter(frame: pl.LazyFrame, product: Measurement, alias: str, exclude_repaired: bool, flags_to_exclude: list[str]) -> pl.LazyFrame
```

Retain the analyst's selected records for one instrument.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L397-L418)

## particula.data.windows._retained_duration

*function*

```python
def _retained_duration(begin: pl.Expr, end: pl.Expr, exclusions: list[tuple[int, int]]) -> pl.Expr
```

Return nanoseconds of an interval outside the merged exclusions.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L190-L200)

## particula.data.windows._sample_summary

*function*

```python
def _sample_summary(frame: pl.LazyFrame, grid: pl.LazyFrame, field: str, label: str, quantity: str, exclusions: list[tuple[int, int]], width: int | None) -> pl.LazyFrame
```

Reduce samples by start time and count valid observations.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L265-L311)

## particula.data.windows._window_field

*function*

```python
def _window_field(product: Measurement, name: str, definitions: dict, spectrum: dict) -> tuple[dict, int | None]
```

Determine the reduction and validate any spectrum coordinates.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L376-L394)

## particula.data.windows.average_members

*function*

```python
def average_members(members: dict[str, Measurement], events: tuple[CampaignEvent, ...], start: datetime, stop: datetime, *, every: str | timedelta, origin: datetime, weighting: str, fields: dict[str, list[str]], exposure: dict[str, str] | None = None, exclude_events: tuple[str, ...] = (), exclude_flags: dict[str, list[str]] | None = None, exclude_repaired: bool = False) -> WindowComparison
```

Compute independent member summaries before joining their window keys.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L421-L551)

## particula.data.windows.checked_clock

*function*

```python
def checked_clock(product: Measurement) -> pl.LazyFrame
```

Require a UTC clock and unique source-scoped scan IDs at evaluation.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L93-L105)

## particula.data.windows.checked_rows

*function*

```python
def checked_rows(frame: pl.LazyFrame, invalid: pl.Expr, message: str) -> pl.LazyFrame
```

Check one aggregate invariant when the Polars query executes.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L77-L90)

## particula.data.windows.duration_ns

*function*

```python
def duration_ns(value: str | timedelta) -> int
```

Return a positive fixed duration in integer nanoseconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L19-L39)

## particula.data.windows.instant_ns

*function*

```python
def instant_ns(value: datetime | str) -> int
```

Return UTC nanoseconds for an aware timestamp.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/windows.py#L42-L48)
