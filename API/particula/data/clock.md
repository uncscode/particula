# particula.data.clock

*module*

Apply traceable instrument-clock corrections to observation times.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/clock.py#L1-L1)

## particula.data.clock._check_anchor_clock_history

*function*

```python
def _check_anchor_clock_history(manifest: dict) -> None
```

Reject shifts when a legacy product lost an inherited correction.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/clock.py#L12-L25)

## particula.data.clock.correct_clock

*function*

```python
def correct_clock(product: Measurement, *, offset_seconds: float, start: datetime | str, stop: datetime | str, source: str) -> Measurement
```

Add a signed clock offset to reported timestamps in a half-open interval.

**Parameters**

- `product` (`Measurement`) — Source measurements whose clock was compared to a reference.
- `offset_seconds` (`float`) — Seconds to add to the reported time to obtain UTC.
- `start` (`datetime | str`) — Inclusive lower bound on the originally reported clock.
- `stop` (`datetime | str`) — Exclusive upper bound on the originally reported clock.
- `source` (`str`) — Reference observation or clock-comparison record. An inlet residence time is a separate physical quantity.

**Returns**

- (`Measurement`) — A typed product with corrected time_utc and original reported_time_utc.
- (`Measurement`) — Scan identity and acquisition durations remain tied to the source.

**Raises**

- `ValueError` — The interval overlaps an existing clock correction, the
anchor's correction history is incomplete, or the offset cannot
be expressed as whole nanoseconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/clock.py#L28-L98)
