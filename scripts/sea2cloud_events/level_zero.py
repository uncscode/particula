"""Reduce the March 2020 Tangaroa Level 0 counts on their archive UTC clock.

Run from the checkout with Python, NumPy, Polars and matplotlib:
python scripts/sea2cloud_events/level_zero.py RAW_DIRECTORY OUTPUT_DIRECTORY
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from defusedxml import ElementTree

ROOT = Path(__file__).resolve().parent.parent.parent
EPOCH = datetime(2020, 3, 19, tzinfo=UTC)
CPC_BYTES = [118768, 119156, 118914, 118622, 118622, 91316, 119140, 87827]

PACKET_NOTE = """Tangaroa aerosol counter reconstruction, March 2020

PSM: Sellegri, Peltola and Chamba, doi:10.6096/4009. Parallel CPC: Peltola
and Sellegri, doi:10.6096/4011. Tracer timing: ASIT VOC tank products
doi:10.6096/4010 and native VOC product doi:10.25326/y3vz-sp14. Campaign
observations are distributed under CC BY 4.0. Published size-band series and
acid forcing are from Salignat et al., doi:10.5194/egusphere-2026-6891.
Input-audit.json identifies the source files used and their SHA256 digests.

Extract this package. Put the corresponding raw files into one directory.
With Python 3.12, Polars, matplotlib, NumPy, SciPy and defusedxml installed:
python level_zero.py RAW OUT --history ship-history.json

UTC in archive tables follows timestamp labels. In cpc-shift products the
CPC clock is moved to the PSM clock, in psm-shift products the reverse.
The applied offset (minutes) is the maximum non-event rank correlation in
the one-minute clock scan. Preserve both time conventions in subsequent work.
psm-plateaus.csv gives the retained parts of both flow steps. In the pairs
tables, first/last/utc delimit and center the high-flow plateau. Neighboring
low-flow measurements bracket the estimate. early/late select CPC records
one minute earlier/later than the central join. A missing field is unpaired.
cm3 suffix means particles per cubic centimetre. Signed differences retain
negatives. CPC flags 0x40 and 0x80 mark liquid-level and concentration
errors; 0xc0 includes both. The VOC candidate tag is a tracer window. The
four-port log, inlet efficiency corrections and exhaust mask are unverified.
The summary windows are left-closed, right-open. Figure 5a markers and model
curves retain their published time base in every panel.
"""


def psm_steps(path):
    """Summarize contiguous, settled, status-clean portions of flow plateaus."""
    d = pl.read_csv(path, skip_rows=1, has_header=False)
    if d.width != 23 or not (d[:, 20] == "Not Airmodus CPC").all(
        ignore_nulls=False
    ):
        raise ValueError(f"Unrecognized A11 format in {path.name}")
    t = d[:, 0].str.to_datetime("%d.%m.%Y %H:%M:%S", time_zone="UTC")
    if (
        t.null_count()
        or not t.is_sorted()
        or not (d[:, 2] == 0).all(ignore_nulls=False)
    ):
        raise ValueError("Inspect clock order and cutoff calibration")
    dt = t.diff().dt.total_seconds()
    valid = (
        (d[:, 14] == 1)
        & (d[:, 15] == 1)
        & (d[:, 18] == 1)
        & (d[:, 21] == "0x0000")
        & (d[:, 22] == "0x0000")
        & d[:, 1].is_finite()
        & (d[:, 1] >= 0)
        & ~t.is_duplicated()
    )
    # Missing flow breaks the plateau just like any out-of-band flow.
    flow = d[:, 3].cast(pl.Float64)
    mode = pl.Series(
        np.select(
            [
                flow.is_between(0.95, 1.05).fill_null(False),
                flow.is_between(0.08, 0.12).fill_null(False),
            ],
            [1, 3],
            0,
        )
    )
    group = ((mode != mode.shift()) | (dt != 1)).fill_null(True).cum_sum()
    points = pl.DataFrame(dict(utc=t, signal=d[:, 1], cutoff=mode, group=group))
    settled = pl.col("utc") - pl.col("utc").min().over("group") >= pl.duration(
        seconds=10
    )
    steps = (
        points.filter(valid, mode != 0, settled)
        .group_by("group", maintain_order=True)
        .agg(
            utc=pl.col("utc").median(),
            first=pl.col("utc").min(),
            last=pl.col("utc").max(),
            nominal_nm=pl.col("cutoff").first(),
            seconds=pl.len(),
            psm_cm3=pl.col("signal").mean(),
        )
        .drop("group")
        .filter(pl.col("seconds") >= 30)
    )
    qc = dict(
        rows=len(d),
        repeated_rows=len(t) - t.n_unique(),
        absent_seconds=(dt - 1).clip(lower_bound=0).sum(),
        usable_seconds=steps["seconds"].sum(),
        steps=len(steps),
    )
    return steps, qc


def read_cpc(path):
    """Retain the original status word with every minute reading."""
    d = pl.read_csv(
        path, comment_prefix="#", has_header=False, columns=list(range(8))
    )
    t = d.select(pl.datetime(*d.columns[:6], time_zone="UTC")).to_series()
    if t.null_count() or t.is_duplicated().any() or not t.is_sorted():
        raise ValueError(f"Ambiguous CPC timestamps in {path}")
    concentration = d[:, 6]
    if (
        concentration.null_count()
        or not (concentration.is_finite() & (concentration >= 0)).all()
    ):
        raise ValueError(f"Invalid CPC concentration in {path}")
    return pl.DataFrame(
        dict(cpc_utc=t, cpc_cm3=concentration, flag=d[:, 7].str.strip_chars())
    )


def tracer_windows(path):
    """Use only the interiors of contiguous groups of populated VOC scans."""
    with ZipFile(path) as archive:
        sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
    times = []
    for row in sheet.findall(".//{*}row")[1:]:
        cells = {c.get("r").rstrip("0123456789"): c for c in row}
        if not any(
            col not in {"A", "B", "C", "D", "E", "F"}
            and cell.get("t", "n") == "n"
            and cell.findtext("{*}v") is not None
            for col, cell in cells.items()
        ):
            continue
        values = [float(cells[col].findtext("{*}v")) for col in "ABCDEF"]
        times.append(
            datetime(*map(int, values[:5]), tzinfo=UTC)
            + timedelta(seconds=values[5])
        )
    stamps = pl.Series("time", sorted(times))
    groups = (stamps.diff().dt.total_seconds() > 210).fill_null(False).cum_sum()
    return (
        pl.DataFrame({"group": groups, "time": stamps})
        .group_by("group", maintain_order=True)
        .agg(
            start=pl.col("time").min(), end=pl.col("time").max(), count=pl.len()
        )
        .filter(pl.col("count") >= 2)
        .select("start", "end", "count")
    )


def assign_tracers(steps, raw):
    """Tag plateaus contained between consecutive scans on one tracer stream."""
    labels = np.full(len(steps), "unresolved", dtype=object)
    for pattern, tag in [
        ("*EXPCONTROLE*.xlsx", "control tank"),
        ("*EXPO3*.xlsx", "ozone tank"),
        ("Sea2Cloud_PTRMS-VOC_Raw*.xlsx", "VOC candidate"),
    ]:
        (path,) = raw.glob(pattern)
        for start, end, _ in tracer_windows(path).iter_rows():
            mask = steps["first"].ge(start) & steps["last"].le(end)
            if (labels[mask.to_numpy()] != "unresolved").any():
                raise ValueError("Conflicting PTR-MS inlet labels")
            labels[mask.to_numpy()] = tag
    return steps.with_columns(inlet_evidence=pl.Series(labels.tolist()))


def pair_channels(steps, cpc):
    """Keep signed step differences and bounded nearest-minute CPC matches."""
    high = steps.filter(nominal_nm=1)
    low = steps.filter(nominal_nm=3).select("utc", "psm_cm3", "inlet_evidence")
    for direction in ("backward", "forward"):
        neighbor = low.rename({k: f"{direction}_{k}" for k in low.columns})
        high = high.join_asof(
            neighbor,
            left_on="utc",
            right_on=f"{direction}_utc",
            strategy=direction,
            tolerance="75s",
        )
    span = high["forward_utc"] - high["backward_utc"]
    weight = (
        high["utc"] - high["backward_utc"]
    ).dt.total_microseconds() / span.dt.total_microseconds()
    interp = high["backward_psm_cm3"] + weight * (
        high["forward_psm_cm3"] - high["backward_psm_cm3"]
    )
    label = pl.col("inlet_evidence")
    high = high.with_columns(
        step_difference_cm3=high["psm_cm3"] - interp,
        same_tracer_triplet=(
            (label != "unresolved")
            & (label == pl.col("backward_inlet_evidence"))
            & (label == pl.col("forward_inlet_evidence"))
        ).fill_null(False),
    )
    for shift, suffix in [(0, ""), (-60, "_early"), (60, "_late")]:
        # At a tie the original reconstruction selected the earlier minute.
        target = high["utc"] + timedelta(seconds=shift)
        left = pl.DataFrame({"target": target})
        before, after = [
            left.join_asof(
                cpc,
                left_on="target",
                right_on="cpc_utc",
                strategy=direction,
                tolerance="30s",
            )
            for direction in ("backward", "forward")
        ]
        choose_before = (
            after["cpc_utc"].is_null()
            | ((target - before["cpc_utc"]) <= (after["cpc_utc"] - target))
        ).fill_null(False)
        high = high.with_columns(
            before[k].zip_with(choose_before, after[k]).alias(k + suffix)
            for k in cpc.columns
        ).with_columns(
            (pl.col("psm_cm3") - pl.col("cpc_cm3" + suffix)).alias(
                "difference_cm3" + suffix
            )
        )
    high = high.with_columns(nominal_3_10_cm3=interp - high["cpc_cm3"])
    np.testing.assert_allclose(
        (high["step_difference_cm3"] + high["nominal_3_10_cm3"]).to_numpy(),
        np.where(
            interp.is_not_null(), high["difference_cm3"].to_numpy(), np.nan
        ),
        rtol=1e-10,
        atol=1e-9,
        equal_nan=True,
    )
    return high


def _clock_scan(steps, cpc, out):
    """Estimate relative clock lag on non-event days with clear CPC flags."""
    s = steps.filter(nominal_nm=3).select("utc", psm=pl.col("psm_cm3"))
    c = cpc.filter(flag="0x0").select(
        utc=pl.col("cpc_utc"), cpc=pl.col("cpc_cm3")
    )

    def reduce_clock(data, resolution):
        return (
            data.group_by(pl.col("utc").dt.truncate(f"{resolution}m"))
            .agg(pl.exclude("utc").median())
            .sort("utc")
        )

    def shift(data, minutes):
        return data.with_columns(pl.col("utc") + timedelta(minutes=minutes))

    def rho(data, channel):
        return data.select(pl.corr("psm", channel, method="spearman")).item()

    rows = []

    def score(resolution, offsets):
        psm = reduce_clock(s, resolution)
        counter = reduce_clock(c, resolution)
        for minutes in offsets:
            paired = psm.join(shift(counter, minutes), on="utc")
            day = pl.col("utc").dt.day()
            for name, days in [
                ("non-event", [20, 21, 23, 24, 25, 26]),
                ("event days", [19, 22]),
            ]:
                matched = paired.filter(day.is_in(days))
                rows.append(
                    dict(
                        minutes_added_to_cpc=minutes,
                        subset=name,
                        resolution_min=resolution,
                        n=len(matched),
                        rho=rho(matched, "cpc"),
                    )
                )

    score(5, range(-1440, 1441, 5))
    coarse = pl.DataFrame(rows).filter(subset="non-event")
    best = coarse["minutes_added_to_cpc"][coarse["rho"].arg_max()]
    score(1, range(best - 5, best + 6))
    scores = pl.DataFrame(rows)
    scores.write_csv(out / "clock-scan.csv", float_precision=6)
    fine = scores.filter(subset="non-event", resolution_min=1)
    lag = fine["minutes_added_to_cpc"][fine["rho"].arg_max()]
    # Shift before binning for common support, after binning for the scan.
    common = (
        reduce_clock(s, 5)
        .join(reduce_clock(c, 5), on="utc")
        .join(
            reduce_clock(shift(c, lag), 5).rename({"cpc": "aligned"}), on="utc"
        )
    )
    controls = (
        common.group_by(pl.col("utc").dt.day().alias("day"))
        .agg(
            n=pl.len(),
            raw_rho=pl.corr("psm", "cpc", method="spearman"),
            aligned_rho=pl.corr("psm", "aligned", method="spearman"),
        )
        .filter(pl.col("n") >= 10)
        .sort("day")
    )
    controls.write_csv(out / "clock-common-support.csv", float_precision=6)
    return timedelta(minutes=lag)


def report(raw, out, history):
    """Write matched observations, input provenance and the event comparison."""
    out.mkdir(parents=True, exist_ok=True)
    metadata, plates, counters = {}, [], []
    inputs = sorted(raw.glob("Sea2Cloud_ASIT-PSM_L0_*.dat"))
    if len(inputs) != 9:
        raise ValueError("Expected the nine March 19–27 PSM files")
    for path in inputs:
        block, metadata[path.name] = psm_steps(path)
        plates.append(block)
    for day, size in enumerate(CPC_BYTES, 19):
        (path,) = raw.glob(f"Sea2Cloud_ASIT-CPC_L0_2020-03-{day}T*H*M.csv")
        if path.stat().st_size != size:
            raise ValueError(f"Incomplete CPC file {path}")
        counter = read_cpc(path)
        metadata[path.name] = dict(
            rows=len(counter),
            flags=dict(counter["flag"].value_counts().iter_rows()),
        )
        counters.append(counter)
        inputs.append(path)
    steps = assign_tracers(pl.concat(plates), raw)
    cpc = pl.concat(counters)
    high = pair_channels(steps, cpc)
    lag = _clock_scan(steps, cpc, out)
    aligned = pair_channels(steps, cpc.with_columns(pl.col("cpc_utc") + lag))
    shifted_steps = assign_tracers(
        steps.with_columns(pl.col("utc", "first", "last") - lag), raw
    )
    other_anchor = pair_channels(shifted_steps, cpc)
    for label, data in [("cpc-shift", aligned), ("psm-shift", other_anchor)]:
        data.write_csv(out / f"{label}-pairs.csv", float_precision=6)
    for path in inputs + sorted(raw.glob("*VOC*.xlsx")):
        record = metadata.setdefault(path.name, {})
        record.update(
            bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    steps.write_csv(out / "psm-plateaus.csv", float_precision=6)
    high.write_csv(out / "psm-cpc-pairs.csv", float_precision=6)
    (out / "input-audit.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for label, data in [
        ("archive", high),
        ("cpc-shift", aligned),
        ("psm-shift", other_anchor),
    ]:
        event_report(data, out, history, label)

    _bundle(out, history)


def _bundle(out, history):
    """Package the observation tables with the precise model curves used."""
    source = json.loads(history.read_text())
    replay = dict(
        obs=source["obs"],
        acid=source["acid"],
        events=[
            dict(
                start=e["start"],
                end=e["end"],
                cases=[{k: e["cases"][0][k] for k in ("t", "local")}],
            )
            for e in source["events"]
        ],
    )
    with ZipFile(out / "tangaroa-counts.zip", "w", ZIP_DEFLATED) as bundle:
        names = [
            "psm-plateaus.csv",
            "input-audit.json",
            "clock-scan.csv",
            "clock-common-support.csv",
            "psm-cpc-pairs.csv",
            "cpc-shift-pairs.csv",
            "psm-shift-pairs.csv",
            "local-1-3-march-19.csv",
            "local-1-3-march-22.csv",
        ]
        for anchor in ["archive", "cpc-shift", "psm-shift"]:
            names.extend([f"{anchor}-events.png", f"{anchor}-comparison.csv"])
        for name in names:
            bundle.write(out / name, name)
        bundle.write(Path(__file__), "level_zero.py")
        bundle.writestr("ship-history.json", json.dumps(replay))
        bundle.writestr("READ-ME.txt", PACKET_NOTE)


def _ceiling(event_t, acid, n):
    """Integrate two hours of births in the absence of losses."""
    ages = (np.arange(n) + 0.5) * 2 / n
    times = event_t[:, None] - ages
    if times.min() < acid[0, 0] or times.max() > acid[-1, 0]:
        raise ValueError("Acid outside observed support")
    return (7200 / n) * (
        3.5e-37 * np.interp(times, acid[:, 0], acid[:, 1]) ** 4.807
    ).sum(axis=1)


def event_report(high, out, history, label_clock):
    """Compare the signed observations with published bins and model curves."""
    result = json.loads(history.read_text())
    obs = np.array(result["obs"])
    hours = (high["utc"] - EPOCH).dt.total_microseconds() / 3.6e9
    rows = []
    fig, panels = plt.subplots(
        2, 2, figsize=(11, 7.5), sharex="col", layout="constrained"
    )
    for i, event in enumerate(result["events"]):
        start, end = event["start"], event["end"]
        day = 19 + int(start // 24)
        view = hours.is_between(start - 12, end + 6)
        valid = high["flag"].eq("0x0")
        candidate = high["inlet_evidence"].eq("VOC candidate")
        ax, detail = panels[:, i]
        for mask, color, label in [
            (valid, "#9aabb2", "All inlets, CPC clear"),
            (
                candidate & high["flag"].eq("0x40"),
                "#d47a1b",
                "VOC window, liquid flag",
            ),
            (candidate & valid, "#137468", "VOC window, CPC clear"),
        ]:
            selected = view & mask
            ax.scatter(
                hours.filter(selected) - start,
                high["difference_cm3"].filter(selected),
                s=11,
                color=color,
                label=label,
                alpha=0.8,
            )
        o = obs[(obs[:, 0] >= start - 12) & (obs[:, 0] <= end + 6)]
        ax.vlines(o[:, 0] - start, o[:, 1], o[:, 2], color="#632393", lw=2)
        ax.scatter(
            o[:, 0] - start,
            o[:, 2],
            s=9,
            c="#632393",
            label="Figure 5a, bin maximum",
        )
        case = event["cases"][0]
        # Loss-free local births still inside the ideal 1–3 nm window at
        # 1 nm/h. Use five-second midpoint quadrature on the hourly acid field.
        # Keep the known model initialization and exclude unknown acid hours.
        event_t = np.arange(start, end + 1 / 120, 1 / 60)
        acid = np.array(result["acid"])

        bound = _ceiling(event_t, acid, 1440)
        np.testing.assert_allclose(
            bound, _ceiling(event_t, acid, 2880), rtol=1e-4
        )
        detail.plot(
            event_t - start,
            bound,
            color="#163d71",
            lw=2,
            label="Local formation ceiling",
        )
        pl.DataFrame(
            dict(hours_since_onset=event_t - start, local_1_3_ceiling_cm3=bound)
        ).with_columns(
            pl.all().map_elements("{:.8g}".format, return_dtype=pl.String)
        ).write_csv(out / f"local-1-3-march-{day}.csv")
        ax.plot(
            np.array(case["t"]) - start,
            case["local"],
            color="#163d71",
            label="Local formation, 1–10 nm",
        )
        ax.axhline(500, color="#444", ls="--", lw=0.8)
        for a in (detail, ax):
            a.axvspan(0, end - start, color="#efd8aa", alpha=0.30, zorder=0)
            a.axhline(0, color="#777", lw=0.5)
        sub = view & high["same_tracer_triplet"] & candidate
        detail.scatter(
            hours.filter(sub) - start,
            high["step_difference_cm3"].filter(sub),
            s=14,
            c="#137468",
        )
        ax.set_yscale("symlog", linthresh=10)
        detail.set_yscale("symlog", linthresh=5)
        ax.set_title(f"March {day}  ·  onset {int(start % 24):02d}:00 UTC")
        detail.set_xlabel("Hours from published onset")
        for period, a, b in [
            ("pre", start - 12, start),
            ("event", start, end),
            ("post", end, end + 6),
        ]:
            window = hours.ge(a) & hours.lt(b)
            for label, m in [
                ("all", high["utc"].is_not_null()),
                ("VOC candidate", candidate),
                ("control tank", high["inlet_evidence"].eq("control tank")),
                ("ozone tank", high["inlet_evidence"].eq("ozone tank")),
            ]:
                for flag in ["0x0", "0x40", "0x80", "0xc0"]:
                    mask = window & m & high["flag"].eq(flag)
                    data = high.filter(mask)
                    values = data["difference_cm3"]
                    robust = values.gt(500)
                    for suffix in ["_early", "_late"]:
                        robust &= data["flag" + suffix].eq(flag) & data[
                            "difference_cm3" + suffix
                        ].gt(500)
                    rows.append(
                        dict(
                            day=day,
                            period=period,
                            inlet=label,
                            cpc_flag=flag,
                            n=len(data),
                            above_500=int(values.gt(500).sum()),
                            timing_robust_above=int(robust.sum()),
                            median_cm3=values.median(),
                            max_cm3=values.max(),
                            max_utc=data["utc"][values.arg_max()]
                            if len(data)
                            else None,
                        )
                    )
    panels[0, 0].set_ylabel("1–10 nm difference (cm⁻³)")
    panels[1, 0].set_ylabel("1–3 nm step difference (cm⁻³)")
    handles, labels = panels[0, 1].get_legend_handles_labels()
    handles.append(panels[1, 1].get_legend_handles_labels()[0][0])
    labels.append("Local ceiling, 1–3 nm")
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=9)
    for a in panels.ravel():
        a.set_yticks(
            [
                v
                for v in [-1000, -100, -10, 0, 10, 100, 1000, 5000]
                if a.get_ylim()[0] <= v <= a.get_ylim()[1]
            ]
        )
        a.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:g}"))
    panels[1, 0].set_title("Matched VOC windows only")
    panels[1, 1].set_title("Matched VOC windows only")
    fig.suptitle(
        {
            "archive": "Archive clock labels",
            "cpc-shift": "CPC aligned to the PSM clock",
            "psm-shift": "PSM aligned to the CPC clock",
        }[label_clock]
    )
    fig.savefig(out / f"{label_clock}-events.png", dpi=175)
    plt.close(fig)
    pl.DataFrame(rows).write_csv(
        out / f"{label_clock}-comparison.csv", float_precision=6
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--history",
        type=Path,
        default=ROOT / "website/results/marine-history/data.json",
    )
    args = parser.parse_args()
    report(args.raw, args.out, args.history)
