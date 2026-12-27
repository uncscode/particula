"""Synthetic logger records for clock, flow and acquisition-time budgets."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

pytest.importorskip("polars")
pytest.importorskip("pint")
pytest.importorskip("jsonschema")
from particula.data import (  # noqa: E402
    CampaignEvent,
    Deployment,
    MeasurementCollection,
    OperationRegistry,
    correct_clock,
    describe_profile,
)
from particula.instruments import Instrument  # noqa: E402

START = datetime(2023, 11, 14, 22, 13, 20, tzinfo=UTC)
SECOND = 1_000_000_000
EPOCH_NS = 1_700_000_000 * SECOND
# A few binary64 operations on small, nonnegative signals and durations.
RTOL = 16 * np.finfo(float).eps


def _logger(path, rows):
    """Read synthetic (ns from START, counts/s, L/min, live s, V, flags)."""
    profile = describe_profile("cpc-3010")
    profile.update(profile_id="bench", on_bad_record="error")
    profile["input"]["record_width"] = 6
    profile["vendor_flags"] = {"column": 5, "separator": ";"}
    profile["fields"] = profile["fields"][:1]
    for column, (name, quantity, unit) in enumerate(
        [
            ("flow", "volumetric_flow", "L/min"),
            ("live", "duration", "s"),
            ("voltage", "voltage", "V"),
        ],
        start=2,
    ):
        profile["fields"].append(
            dict(
                name=name,
                column=column,
                description=name,
                quantity=quantity,
                source_unit=unit,
                output_unit=unit,
                dtype="float64",
            )
        )
    with path.open("w") as stream:
        for offset, rate, flow, live, volts, flags in rows:
            seconds, ns = divmod(EPOCH_NS + offset, SECOND)
            stream.write(
                f"{seconds}.{ns:09d},{rate},{flow},{live},{volts},{flags}\n"
            )
    return Instrument(
        profile,
        deployment=Deployment(path.stem, inlet="A", volume_basis="ambient"),
    ).read(path)


def _rates(path, readings):
    """Supply a constant flow and voltage for (ns, counts/s, live s) rows."""
    return _logger(path, [(t, r, 0.6, d, 1, "") for t, r, d in readings])


def _at(seconds):
    """Return a UTC selection or event boundary."""
    return START + timedelta(seconds=seconds)


def test_fractional_epoch_and_adjacent_clock_resets(tmp_path):
    """Resolve synthetic scans on both sides of a logger reset.

    Particula (2026), Check the first reading against the logger, and
    Correct a logger clock against a reference pulse
    https://github.com/uncscode/particula/blob/0faf86f43374b9f7af22e5a2dce2cae02544e81a/docs/guide/data-model/measurements.md#check-the-first-reading-against-the-logger
    https://github.com/uncscode/particula/blob/0faf86f43374b9f7af22e5a2dce2cae02544e81a/docs/guide/data-model/measurement-collections.md#correct-a-logger-clock-against-a-reference-pulse

    Unix 1700000000 is START. The last tick of second zero moves into
    second one after +7 ns. Only the scan originally in second one gets
    the next correction of -3 ns. The stop at second two is exclusive.
    """
    offsets = [0, SECOND - 1, SECOND + 100_000_020, 2 * SECOND]
    raw = _rates(tmp_path / "pulse", [(t, 10, 0.01) for t in offsets])
    assert raw.frame["time_utc"].dt.epoch("ns").to_list() == [
        EPOCH_NS + t for t in offsets
    ]
    first = correct_clock(
        raw, start=START, stop=_at(1), offset_seconds=7e-9, source="pulse A"
    )
    final = correct_clock(
        first, start=_at(1), stop=_at(2), offset_seconds=-3e-9, source="pulse B"
    ).frame
    assert final["reported_time_utc"].equals(raw.frame["time_utc"])
    assert (final["time_utc"].dt.epoch("ns") - EPOCH_NS).to_list() == [
        7,
        SECOND + 6,
        SECOND + 100_000_017,
        2 * SECOND,
    ]


def test_nearest_pulse_resolution(tmp_path):
    """Match synthetic pulses at ±250 ns and reject ±251 ns.

    Particula (2026), Match individual readings
    https://github.com/uncscode/particula/blob/0faf86f43374b9f7af22e5a2dce2cae02544e81a/docs/guide/data-model/measurement-collections.md#match-individual-readings

    Subtract each trigger time from its nearest reference. Keeping the
    full tick difference matters even when the two share a microsecond.
    At 6 and 8 s there are two candidates. The closer reference is
    100 ns away versus 200 ns, first later and then earlier.
    """
    left = _rates(
        tmp_path / "trigger",
        [
            (t, 10, 1)
            for t in (
                500,
                2 * SECOND,
                4 * SECOND,
                6 * SECOND,
                8 * SECOND,
                10 * SECOND,
            )
        ],
    )
    right = _rates(
        tmp_path / "reference",
        [
            (250, 4, 1),
            (2 * SECOND + 250, 8, 1),
            (4 * SECOND + 251, 9, 1),
            (6 * SECOND - 200, 1e7, 1e-7),
            (6 * SECOND + 100, 2e7, 1e-7),
            (8 * SECOND - 100, 3e7, 1e-7),
            (8 * SECOND + 200, 4e7, 1e-7),
            (10 * SECOND - 251, 5, 1),
        ],
    )
    matches = (
        MeasurementCollection({"a": left, "b": right})
        .match_nearest("a", "b", tolerance="250ns")
        .collect()
    )
    assert matches["time_offset_ns"].to_list() == [
        -250,
        250,
        None,
        100,
        -100,
        None,
    ]
    assert matches["b.count_rate"].to_list() == [4, 8, None, 2e7, 3e7, None]


def test_causal_voltage_at_gap_limit(tmp_path):
    """Distinguish an allowed gap from one extra tick in synthetic data.

    Particula (2026), Apply a causal filter across input batches
    https://github.com/uncscode/particula/blob/0faf86f43374b9f7af22e5a2dce2cae02544e81a/docs/guide/data-model/measurement-processing.md#apply-a-causal-filter-across-input-batches

    Particula (2026), contributor history after a clock gap
    https://github.com/uncscode/particula/blob/0faf86f43374b9f7af22e5a2dce2cae02544e81a/docs/guide/data-model/measurement-processing.md#prescribe-save-and-replay-the-calculation

    At 0.5 s the two samples still share weight equally, so (1+5)/2
    gives 3 V. After 0.500000001 s the old sample expires. The new
    pair gives (2+6)/2 = 4 V, followed by (6+10)/2 = 8 V. Only the
    first sample of each run lacks a second contributor.
    """
    raw = _logger(
        tmp_path / "sensor",
        [
            (0, 10, 0.6, 0.1, 1, ""),
            (SECOND // 2, 10, 0.6, 0.1, 5, ""),
            (SECOND + 1, 10, 0.6, 0.1, 2, ""),
            (SECOND + 1 + SECOND // 4, 10, 0.6, 0.1, 6, ""),
            (SECOND + SECOND // 2, 10, 0.6, 0.1, 10, ""),
        ],
    )
    mean = OperationRegistry().resolve("particula.signal.voltage_mean", "1")
    result = mean.configure(window=2, max_gap_seconds=0.5).execute(signal=raw)
    frame = result.frame
    assert frame["mean_voltage"].to_list() == [None, 3, None, 4, 8]
    assert frame["parent_signal_scan_ids"].to_list() == [
        [1],
        [1, 2],
        [3],
        [3, 4],
        [4, 5],
    ]
    assert frame["quality_flags"].to_list() == [
        ["incomplete_window"],
        [],
        ["incomplete_window"],
        [],
        [],
    ]


def test_flow_normalization_and_derived_flags(tmp_path):
    """Recover pulses from synthetic concentrations and measured volumes.

    Particula (2026), Pair the count rate with the calibrated sample flow
    https://github.com/uncscode/particula/blob/0faf86f43374b9f7af22e5a2dce2cae02544e81a/docs/guide/data-model/measurement-processing.md#pair-the-count-rate-with-the-calibrated-sample-flow
    Particula (2026), Keep field warnings and campaign events distinct
    https://github.com/uncscode/particula/blob/0faf86f43374b9f7af22e5a2dce2cae02544e81a/docs/guide/data-model/measurement-collections.md#keep-field-warnings-and-campaign-events-distinct
    BIPM (2019, updated 2026), SI Brochure, tables 7–8
    https://doi.org/10.59161/AUEZ1291

    One litre is 1000 cm³ and one minute is 60 s. Over one second,
    the first three scans sample 5, 20 and 10 cm³ of ambient air.
    A measured zero counts. Zero flow gives no concentration. Excluding
    either of "warm" and "drift" leaves two valid values, including the
    similarly named but distinct status "warm_ok".
    """
    raw = _logger(
        tmp_path / "ambient",
        [
            (0, 15, 0.3, 1, 1, "warm_ok"),
            (SECOND, 40, 1.2, 1, 1, "log;warm"),
            (2 * SECOND, 0, 0.6, 1, 1, ""),
            (3 * SECOND, 60, 0, 1, 1, ""),
            (4 * SECOND, 90, 0.6, 1, 1, "drift"),
        ],
    )
    process = OperationRegistry().resolve(
        "particula.particle_counter.number_concentration", "1"
    )
    product = process.execute(rate=raw, sample_flow=raw)
    assert product.manifest["lineage"]["output"]["output_unit"] == "1/cm^3"
    frame = product.frame
    values = frame["number_concentration"]
    np.testing.assert_allclose(
        values[:3].to_numpy() * [5, 20, 10], [15, 40, 0], rtol=RTOL, atol=0
    )
    assert values[3] is None
    assert "nonpositive:sample_flow" in frame["quality_flags"][3]
    assert values[4] == pytest.approx(9, rel=RTOL, abs=0)
    clean = (
        MeasurementCollection({"air": product})
        .select_time(START, _at(5))
        .average(
            every="5s",
            origin=START,
            weighting="sample",
            fields={"air": ["number_concentration"]},
            exclude_flags={"air": ["drift", "warm"]},
        )["air"]
        .collect()
    )
    assert clean["air.number_concentration.n"].to_list() == [2]
    assert clean["air.number_concentration"].item() == pytest.approx(
        1.5, rel=RTOL, abs=0
    )


def test_nested_and_disjoint_outages(tmp_path):
    """Subtract the union of synthetic outages once per affected field.

    Particula (2026), Keep field warnings and campaign events distinct
    https://github.com/uncscode/particula/blob/0faf86f43374b9f7af22e5a2dce2cae02544e81a/docs/guide/data-model/measurement-collections.md#keep-field-warnings-and-campaign-events-distinct

    Both channels lose [1,4) ∪ [3.5,5) = [1,5) s. The nested rate
    outage [2,3) cannot shorten that union.
    Only the rate loses [6,7) and [8,9). Its four live seconds comprise
    three at 10 counts/s and one at 50 counts/s, giving 80 pulses.
    Flow retains four seconds at 0.3 and two at 1.2 L/min.
    """
    raw = _logger(
        tmp_path / "counter",
        [
            (0, 10, 0.3, 8, 1, ""),
            (8 * SECOND, 50, 1.2, 2, 1, ""),
        ],
    )
    events = [
        CampaignEvent("off", _at(a), _at(b), "c", field=field)
        for a, b, field in [
            (6, 7, "count_rate"),
            (2, 3, "count_rate"),
            (3.5, 5, None),
            (1, 4, None),
            (8, 9, "count_rate"),
        ]
    ]
    row = (
        MeasurementCollection({"c": raw}, events=events)
        .select_time(START, _at(10))
        .average(
            every="10s",
            origin=START,
            weighting="exposure",
            exposure={"c": "live"},
            fields={"c": ["count_rate", "flow"]},
            exclude_events="off",
        )["c"]
        .collect()
        .row(0, named=True)
    )
    assert row["c.count_rate.exposure_s"] == 4
    assert row["c.flow.exposure_s"] == 6
    assert row["c.count_rate"] == 20
    assert row["c.flow"] == pytest.approx(0.6, rel=RTOL, abs=0)


def test_fractional_live_time_across_offset_windows(tmp_path):
    """Conserve the integrated rate of a synthetic, piecewise constant signal.

    Particula (2026), Use verified acquisition intervals for exposure weighting
    https://github.com/uncscode/particula/blob/0faf86f43374b9f7af22e5a2dce2cae02544e81a/docs/guide/data-model/measurement-collections.md#use-verified-acquisition-intervals-for-exposure-weighting

    Select [0.25,3.75) s with edges at 0.5, 1.5, 2.5 and 3.5 s.
    The first scan reaches 1.125 s. A 0.125 s gap precedes the second
    scan, which extends past the selection. The mixed window contains
    5 + 10 pulses. Over the full selection, 0.875 s at 8 counts/s and
    2.5 s at 40 counts/s give 107 pulses.
    """
    raw = _rates(tmp_path / "detector", [(0, 8, 1.125), (1_250_000_000, 40, 3)])
    windows = (
        MeasurementCollection({"c": raw})
        .select_time(_at(0.25), _at(3.75))
        .average(
            every="1s",
            origin=_at(2.5),
            weighting="exposure",
            fields={"c": ["count_rate"]},
            exposure={"c": "live"},
        )["c"]
        .collect()
    )
    assert windows["window_start"].to_list() == [
        _at(t) for t in (-0.5, 0.5, 1.5, 2.5, 3.5)
    ]
    assert windows["c.count_rate.n"].to_list() == [1, 2, 1, 1, 1]
    live = windows["c.count_rate.exposure_s"].to_numpy()
    np.testing.assert_array_equal(live, [0.25, 0.875, 1, 1, 0.25])
    np.testing.assert_array_equal(
        windows["c.count_rate.coverage"], [1, 0.875, 1, 1, 1]
    )
    pulses = windows["c.count_rate"].to_numpy() * live
    np.testing.assert_allclose(pulses, [2, 15, 40, 40, 10], rtol=RTOL, atol=0)
    assert pulses.sum() == pytest.approx(107, rel=RTOL, abs=0)


def test_independent_sample_and_live_time_budgets(tmp_path):
    """Keep synthetic counter means independent of other clocks and live time.

    Particula (2026), Assign observations to minutes and the sample
    weighting rules under Move and reopen the campaign
    https://github.com/uncscode/particula/blob/0faf86f43374b9f7af22e5a2dce2cae02544e81a/docs/guide/data-model/measurement-collections.md#assign-observations-to-minutes
    https://github.com/uncscode/particula/blob/0faf86f43374b9f7af22e5a2dce2cae02544e81a/docs/guide/data-model/measurement-collections.md#move-and-reopen-the-campaign

    In [0,2) s, A has two starts at 4 and 16 counts/s, with unequal
    live times. B has one valid start at 30. Its missing sample adds
    no live time. In [2,4), only B starts, but A still samples for
    half a second. A's zero at 4 s contributes to the last window.
    """
    a = _rates(
        tmp_path / "a", [(0, 4, 0.5), (SECOND, 16, 1.5), (4 * SECOND, 0, 1)]
    )
    b = _rates(
        tmp_path / "b",
        [(0, ".", 0.25), (SECOND // 2, 30, 1), (2 * SECOND, 6, 0.25)],
    )
    frame = (
        MeasurementCollection({"a": a, "b": b})
        .select_time(START, _at(5))
        .average(
            every="2s",
            origin=START,
            weighting="sample",
            fields={"a": ["count_rate"], "b": ["count_rate"]},
            exposure={"a": "live", "b": "live"},
        )
        .align_windows()
        .collect()
    )
    for name, means, counts, seconds, fractions in [
        ("a", [10, None, 0], [2, 0, 1], [1.5, 0.5, 1], [0.75, 0.25, 1]),
        ("b", [30, 6, None], [1, 1, 0], [1, 0.25, 0], [0.5, 0.125, 0]),
    ]:
        label = f"{name}.count_rate"
        assert frame[label].to_list() == means
        assert frame[label + ".n"].to_list() == counts
        assert frame[label + ".exposure_s"].to_list() == seconds
        assert frame[label + ".coverage"].to_list() == fractions
