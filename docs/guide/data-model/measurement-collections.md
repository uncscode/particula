# Compare instruments on a common time grid

A counter may report a rate every few seconds while a mobility sizer reports
one spectrum per scan. To compare their time series, choose the time interval
and compute each instrument's statistic separately. A measurement collection
keeps named products together while preserving their clocks, units, coordinate
grids, and source diagnostics.

## Import the July 10 instrument files

To reproduce the hour below, install the measurement dependencies with
`python -m pip install "particula[data]"`. Download the
[field exports ZIP](../../../website/public/study-data/measurement-exports.zip)
to your working directory. Extract it once, then run the Python blocks from
that same directory.

```bash
python -m zipfile -e measurement-exports.zip measurement-exports
```

The July 10 logs are in separate instrument folders. Each import writes a
Parquet dataset that you can reopen for later comparisons.

```python
from pathlib import Path
from particula.data import import_to_parquet

exports = Path("measurement-exports")
import_to_parquet(exports / "CPC_3010_data/CPC_3010_data_20220710_Jul.csv",
                  "counter-dataset", profile="cpc-3010")
import_to_parquet(exports / "SMPS_data/2022-07-10_094659_SMPS.csv",
                  "mobility-dataset", profile="smps-aim")
```

For your own files, [choose an import profile](measurements.md) that matches
the instrument layout, units and clock.

## Assign observations to minutes

Open the two datasets and identify them by their roles in this campaign.
Choose distinct member names without periods, such as `inlet` and `outlet`
for two physical counters with the same profile. Supply timezone-aware bounds
at microsecond precision. An ISO bound with a nonzero sub-microsecond part
raises an error. Imported scan timestamps retain their nanosecond precision.
Here the counter uses Unix seconds and
the mobility export uses the UTC interpretation specified in the donor's
settings. An export that only prints a date and time needs a site clock
interpretation before comparison.

```python
from datetime import UTC, datetime, timedelta

from particula.data import MeasurementCollection, open_measurement

start = datetime(2022, 7, 10, 12, tzinfo=UTC)
stop = start + timedelta(hours=1)
members = {
    "inlet": open_measurement("counter-dataset"),
    "sizer": open_measurement("mobility-dataset"),
}
campaign = MeasurementCollection(members)
hour = campaign.select_time(start, stop)
fields = {"inlet": ["count_rate"], "sizer": ["total_number"]}
minute = hour.average(
    every="1m", origin=start, weighting="sample", fields=fields
)
comparison = minute.align_windows(how="grid")
print(comparison.collect().height)  # 60 one-minute windows
```

Each sample receives equal weight within its instrument and window. A
reading at exactly 12:01 enters the minute beginning at 12:01. The hour ends
before the 13:00 observation. The lazy comparison has one row per requested
minute. `inlet.count_rate` is a mean in counts/s, and `sizer.total_number` is
a mean in m⁻³ for the supplied profiles. Their respective `.n` columns count
valid contributing observations. A window with zero contributors retains a
null mean. A field declared as actual detector counts sums the pulses in the
window. A rate field averages the reported rates. For a spectrum on one grid,
each channel has its own mean and count of valid observations. Pooling
spectra from different diameter grids requires an explicit regridding method.

Use `comparison.collect()` to inspect this hour or
`comparison.sink_parquet("minute-comparison.parquet")` to write the table.
The comparison's `minute.manifest` records the parent product IDs, field
units, origin, selection bounds and quality policy. Keep this metadata with
an exported table when another analyst will interpret its units or exclusions.

In the [July 10 campaign check](../../studies/validation/workflows-and-releases/measurement-import.md#compare-an-hour-on-a-minute-grid),
the counter contributed to all 60 minutes and the sizer to 40. All 40 sizer
scans carried an incomplete-scan warning. A populated minute means that an
observation started within the minute. The sample means alone cannot tell
how much of the minute either inlet sampled air.

### Recover the hourly counter mean from minute summaries

To give every counter reading in the July hour equal weight, multiply each
minute mean by its valid sample count before pooling. Keep the minutes
without sizer scans because the question concerns the whole counter record.

```python
table = comparison.collect()
rates = table["inlet.count_rate"]
counts = table["inlet.count_rate.n"]
if counts.sum() == 0:
    raise ValueError("No valid counter readings in this hour")
print(counts.sum(), (rates * counts).sum() / counts.sum(), rates.mean())
```

The 1,203 readings average 15,951.20 counts/s. Giving each populated minute
equal weight yields 15,947.15 counts/s because three minutes contain 21
readings and the other 57 contain 20. Both calculations describe reported
rates. Estimating total detected pulses requires the live time associated
with each rate.

### Match individual readings

For a comparison of individual readings, use an explicit tolerance such as
`campaign.match_nearest("inlet", "sizer", tolerance="2s")`. Inspect both
qualified `time_utc` columns and `time_offset_ns` (right minus left).
A missing right-hand value can mean the nearest scan fell outside the
tolerance. Choose a tolerance justified by the clock and sampling protocols.
Duplicate right-hand timestamps make the match ambiguous and raise an error.

## Correct a logger clock against a reference pulse

The July counter file starts at 05:00:02 UTC. Suppose an independent pulse
record places that first reading at 05:00:00 UTC and establishes the same
offset until the logger was reset at 05:00:08 on its reported clock. This
hypothetical fast clock needs a correction of −2 s (reference minus
reported). A clock that reports the same pulse two seconds early would
need +2 s. Use the unselected counter product so that a reading moved
across a window boundary is available when you select the corrected times.

```python
from particula.data import correct_clock

aligned_counter = correct_clock(
    members["inlet"], offset_seconds=-2,
    start="2022-07-10T05:00:02Z", stop="2022-07-10T05:00:08Z",
    source="Illustrative reference pulse at 05:00:00 UTC",
)
print(aligned_counter.lazy_frame.select(
    "scan_id", "reported_time_utc", "time_utc"
).head(3).collect())
```

The first two readings move from 05:00:02 and 05:00:05 to 05:00:00 and
05:00:03. The reading reported at 05:00:08 stays at 05:00:08 because the
stop is exclusive. The product retains the reference source and offset alongside the correction interval so another analyst can trace the change. To align with the sizer, construct a collection with
`{"inlet": aligned_counter, "sizer": members["sizer"]}` and select the
desired interval on that clock. Use a reference comparison to determine the
logger offset for your deployment. Transport through the inlet introduces
a separate physical delay.

## Use verified acquisition intervals for exposure weighting

Use `weighting="exposure"` for interval means when the timestamp marks
the start of acquisition and the measured duration is available in seconds.
Pass a mapping such as `exposure={"inlet": "live_seconds"}`, where the named
column records independently verified sample exposure. Each scan contributes
its valid overlap with the window. For example, a 75 s acquisition that starts
at 12:00:45 contributes 15 s before 12:01 and 60 s after it. In those
minutes, `.exposure_s` is 15 and 60 seconds and `.coverage` is 0.25 and 1.0
if this was the only acquisition. Duration and overlap checks apply after
flag and repair exclusions, to scans starting in the selection and earlier
scans with verified exposure extending into it. For each selected field,
Particula removes excluded event intervals and missing observations before
checking for overlap. Any remaining overlap raises an error. Pulse totals lack
within-interval timing, so exposure weighting rejects those fields. Retrace
time lies outside sample exposure. An incomplete mobility scan's nominal scan
duration cannot establish its actual exposure or an individual channel's dwell
time.

### Keep only complete 24-hour windows

For each field, `.coverage` is the verified exposure in `.exposure_s`
divided by the window duration **inside the selected interval**, in seconds.

Suppose you select eight UTC days from midnight to midnight. The `inlet`
counter records one `count_rate` reading at the start of every hour with
3,600 seconds of verified exposure in `live_seconds`. Use `every="1d"` with
an origin at noon UTC. With `weighting="sample"`, passing
`exposure={"inlet": "live_seconds"}` adds exposure and coverage while
giving each reading equal weight.

All nine windows have full coverage. The selection includes only midnight
to noon in the first window and noon to midnight in the last. Each edge
has 43,200 seconds of exposure, so its coverage is 43,200 / 43,200 = 1.0.
If `daily` is the collected table, use
`daily.filter(daily["inlet.count_rate.exposure_s"] == 86_400)` to keep
only the seven complete noon-to-noon windows.

## Keep field warnings and campaign events distinct

To exclude a vendor condition, give the member name and the exact flag in
`exclude_flags`. For example, adding
`exclude_flags={"sizer": ["Incomplete Scan"]}` to the July calculation leaves
the sizer with zero contributors throughout the hour. The inlet counter
retains all of its samples. Use `exclude_repaired=True` when the analysis
should omit reconstructed logger records.

For a documented change in sampling conditions, record a time-bounded
campaign event. Omit `field` for a member-wide event, or supply the name
of an existing field to limit the exclusion to that channel. This example
excludes a five-minute zero check from the inlet counter's ambient readings.

```python
from particula.data import CampaignEvent

zero_check = CampaignEvent(
    kind="zero_check", start=start, stop=start + timedelta(minutes=5),
    member="inlet", field="count_rate",
)
annotated = MeasurementCollection(members, events=[zero_check])
ambient = annotated.select_time(start, stop).average(
    every="1m", origin=start, weighting="sample", fields=fields,
    exclude_events="zero_check",
).align_windows(how="grid")
```

Compare `ambient` and `comparison` to see the effect on the first five
`inlet.count_rate.n` values. The scope identifies the affected member and,
when specified, its field. With exposure weighting the excluded event
splits the valid interval at the event boundaries. Other channels and deployments keep their own
observations. Scan identifiers are local to the source. Use
`(source_sha256, scan_id)` when tracing a reading across products.

### Match valid intervals before dividing two means

Equal counts and coverage can hide a mismatch in sampling times. Suppose
two instruments measure excess particles and CO₂ above known backgrounds
on the same air volume basis. Their clocks and six-minute acquisition
intervals have been verified. Only the first 18 minutes of this synthetic
hour were sampled.

| Minutes | Particles (cm⁻³) | CO₂ (mg m⁻³) | Missing reading |
| --- | ---: | ---: | --- |
| 0–6 | 500 | 1.58 | Particles |
| 6–12 | 1,500 | 4.74 | CO₂ |
| 12–18 | 1,000 | 3.16 | Neither |

With all three pairs, the ratio of the means is 1,000 / 3.16. Remove the
indicated readings and each instrument still has two readings and 0.20
coverage. The particle mean rises to 1,250 while the CO₂ mean falls to
2.37. Their ratio is about **1.67 times** the complete ratio.

<details>
<summary>Run this setup to create the two synthetic measurements</summary>

The text profile stores CO₂ as a dimensionless ratio to 1 mg m⁻³, so its
numerical values match the table. Empty cells mark missing readings.

```python
from datetime import UTC, datetime, timedelta
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from particula.data import CampaignEvent, MeasurementCollection, read_measurement

t0 = datetime(2022, 7, 10, 12, tzinfo=UTC)
step = timedelta(minutes=6)


def instrument(name, quantity, unit, values):
    label = "CO2 excess / (1 mg m^-3)" if name == "co2" else "Particle excess"
    profile = {
        "$schema": "./profile.schema.json", "schema_version": "1",
        "profile_id": name, "description": f"Synthetic {name} excess",
        "input": {"encoding": "utf-8", "delimiter": ",", "header_record": None},
        "time": {"kind": "unix", "unit": "s", "timezone": "UTC", "column": 0},
        "on_bad_record": "error", "missing_tokens": [""],
        "fields": [
            dict(name="excess", column=1, description=label,
                 quantity=quantity,
                 source_unit=unit, output_unit=unit, dtype="float64"),
            dict(name="live", column=2, description="Acquisition time",
                 quantity="duration", source_unit="s", output_unit="s",
                 dtype="float64"),
        ],
    }
    with TemporaryDirectory() as folder:
        path = Path(folder) / f"{name}.csv"
        path.write_text("".join(
            f"{int((t0 + i * step).timestamp())},{value},360\n"
            for i, value in enumerate(values)
        ))
        return read_measurement(path, profile=profile)


sensors = {
    "particles": instrument("particles", "number_concentration", "1/cm^3",
                            ["", 1500, 1000]),
    "co2": instrument("co2", "ratio", "1", [1.58, "", 3.16]),
}
```

</details>

Run the setup above, then mark each unpaired interval on **both** members.
Each event targets the excess field on one member, leaving other channels
available. Giving all four events the same kind lets you exclude them
together before averaging.

```python
gaps = [
    CampaignEvent(
        "unpaired", t0 + i * step, t0 + (i + 1) * step, member, field="excess"
    )
    for i in (0, 1)
    for member in sensors
]
selected = MeasurementCollection(sensors, events=gaps).select_time(
    t0, t0 + timedelta(hours=1)
)


def hourly(exclude_events=()):
    windows = selected.average(
        every="1h", origin=t0, weighting="exposure",
        fields={name: ["excess"] for name in sensors},
        exposure={name: "live" for name in sensors},
        exclude_events=exclude_events,
    )
    return windows.align_windows(how="grid").collect().row(0, named=True)


separate = hourly()
paired = hourly("unpaired")
for field in ("particles.excess", "co2.excess"):
    assert separate[field + ".n"] == 2
    assert isclose(separate[field + ".coverage"], 0.20)
    assert paired[field + ".n"] == 1
    assert isclose(paired[field + ".coverage"], 0.10)

assert isclose(separate["particles.excess"], 1250)
assert isclose(separate["co2.excess"], 2.37)
assert isclose(paired["particles.excess"], 1000)
assert isclose(paired["co2.excess"], 3.16)
complete_ratio = (500 + 1500 + 1000) / (1.58 + 4.74 + 3.16)
separate_ratio = separate["particles.excess"] / separate["co2.excess"]
paired_ratio = paired["particles.excess"] / paired["co2.excess"]
assert isclose(separate_ratio / complete_ratio, 5 / 3)
assert isclose(paired_ratio, complete_ratio)
```

Only minutes 12–18 contribute to both means. Restoring the CO₂ unit and
converting cm⁻³ to m⁻³ gives about 3.16 × 10⁸ particles per mg of CO₂.
This one interval recovers the complete ratio because all three pairs
share that ratio. For your own data, use the verified start and stop times
to identify where either reading is missing or fails quality checks.
Report the common coverage and interpret the ratio over that time.

## Move and reopen the campaign

Save the collection and move the complete directory, including its member
datasets. Saving a time-selected collection records the selection bounds and
includes the underlying member datasets. Opening the directory restores the
typed products and their diagnostics. Check a member's manifest to identify the original source.

```python
annotated.save("july-campaign")
restored = MeasurementCollection.open("july-campaign")
assert (
    restored["sizer"].manifest["source_sha256"]
    == members["sizer"].manifest["source_sha256"]
)
```

Alignment puts readings on a shared clock. Converting count rate into a
number concentration also requires a compatible sample flow and its
calibration. [Process calibrated measurements](measurement-processing.md).

Keep the returned window object to save the analysis policy with the values.
`minute["inlet"]` selects one member’s summaries. `minute.save("july-minutes")`
writes the lazy comparison and its manifest, and
`WindowComparison.open("july-minutes")` restores the units, grids, UTC bounds,
QC choices and parent product identities. Reopening checks that every selected
field has its value, valid sample count and any requested exposure columns.

With sample weighting, a verified duration adds `.exposure_s` and `.coverage`
to the pulse sum, scalar mean or per-channel spectrum means. A pulse reading
of zero contributes its measured live time. A missing reading contributes zero
seconds. For a spectrum, both columns describe **scan-level exposure**. A scan
with at least one observed channel contributes its verified duration once.
Individual channel dwell times require separate measurements.
