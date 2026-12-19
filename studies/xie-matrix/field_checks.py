"""Diagnostics for timing, control tracers and pass selection in FIREX-AQ.

Only the raw, unshifted comparison was fixed before reading tracer returns.
Filtering, re-selection and all resampling are exploratory.
"""

import numpy as np
import polars as pl
from crossings import (
    FACTOR,
    MODEL,
    TARGETS,
    background,
    candidates,
    measure,
    scores,
)
from scipy.optimize import nnls
from sheridan import scale


def summarize(frame):
    """Keep zero or negative observations in errors. Ratios need positive high."""
    group = (
        frame.drop_nulls("low")
        .filter(pl.col("high") > 0)
        .group_by("field", maintain_order=True)
        .agg(
            (pl.col("low") / pl.col("high")).median().alias("median_ratio"),
            pl.col("liquid").median().alias("median_liquid"),
        )
    )
    return scores(frame).join(group, on="field").sort("field")


def spread_and_edges(flights):
    """Predict excess mass with a 3-tap response and fit empirical edge shapes."""
    rows = []
    edges = []
    for day, df in flights:
        t = df["Time_Start"].to_numpy()
        x = df["CO_DACOM"].to_numpy()
        matrix = np.stack([np.roll(x, k) for k in [-1, 0, 1]], axis=1)
        for m, u, v, a, b, co, temp, oa in candidates(df):
            for field in TARGETS:
                raw = df[field].to_numpy()
                for side, start, stop in [
                    ("entry", m["start_s"] - 10, m["start_s"] + 20),
                    ("exit", m["stop_s"] - 20, m["stop_s"] + 10),
                ]:
                    s = (
                        (t >= start)
                        & (t < stop)
                        & np.isfinite(matrix).all(axis=1)
                        & np.isfinite(raw)
                    )
                    if s.sum() < 12 or np.ptp(x[s]) < 100:
                        continue
                    design = matrix[s] - np.mean(matrix[s], axis=0)
                    response = raw[s] - np.mean(raw[s])
                    coeff, rsd = nnls(design, response)
                    if coeff.sum() == 0 or np.linalg.norm(response) == 0:
                        continue
                    r2 = 1 - (rsd / np.linalg.norm(response)) ** 2
                    if r2 < 0.7:
                        continue
                    lead, central, lag = coeff / coeff.sum()
                    edges.append(
                        dict(
                            day=day,
                            fire=m["fire"],
                            start=m["start_s"],
                            field=field,
                            side=side,
                            lead=lead,
                            central=central,
                            lag=lag,
                            r2=r2,
                        )
                    )
                y = (raw - background(t, raw, u, v)) * FACTOR[field]
                ok = np.isfinite(co + temp) & (oa > 0) & (co >= 0)
                s = ok & np.roll(ok, 1) & np.roll(ok, -1) & np.isfinite(y)
                left, right = a[s[a]], b[s[b]]
                if min(len(left), len(right)) < max(3, len(a) / 2):
                    continue
                low, high = [y[i].sum() / co[i].sum() for i in (left, right)]
                row = dict(day=day, **m, field=field, low=low, high=high)
                for key, (c, h) in MODEL.items():
                    f = np.divide(
                        oa,
                        oa + c * scale(temp, h),
                        where=ok,
                        out=np.zeros_like(co),
                    )
                    pred = co * f
                    neighbors = (np.roll(pred, 1) + np.roll(pred, -1)) / 2
                    for tag, idx in [("l", left), ("h", right)]:
                        row[key + tag + "0"] = pred[idx].sum() / co[idx].sum()
                        row[key + tag + "1"] = (
                            neighbors[idx].sum() / co[idx].sum()
                        )
                rows.append(row)
    return pl.DataFrame(rows), pl.DataFrame(edges)


def weights(spread):
    """Fixed masks for all spread weights, including weight zero."""
    results = []
    for w in np.arange(0, 51, 1) / 100:
        predictions = []
        for name in MODEL:
            lo, hi = [
                (1 - w) * pl.col(name + tag + "0")
                + w * pl.col(name + tag + "1")
                for tag in ["l", "h"]
            ]
            predictions.append((lo / hi).alias(name))
        frame = spread.with_columns(predictions).with_columns(
            *[
                (pl.col("low") - pl.col("high") * pl.col(name))
                .abs()
                .alias(name + "_error")
                for name in MODEL
            ]
        )
        results.append(summarize(frame).with_columns(pl.lit(w).alias("weight")))
    return pl.concat(results)


def align(flights, edges):
    """Apply a predictor kernel estimated using other fires only."""
    ref = (
        edges.group_by("fire", "field", maintain_order=True)
        .agg(pl.col("lead", "central", "lag").mean())
        .sort("fire", "field")
    )
    output = []
    for day, df in flights:
        x = df["CO_DACOM"].to_numpy()
        matrix = np.stack([np.roll(x, k) for k in [-1, 0, 1]], axis=1)
        for field in TARGETS:
            for fire in (
                df.drop_nulls("transect_number")["fire_id"].unique().sort()
            ):
                kernel = (
                    ref.filter(
                        (pl.col("field") == field) & (pl.col("fire") != fire)
                    )
                    .select("lead", "central", "lag")
                    .mean()
                    .to_numpy()
                    .ravel()
                )
                smooth = df.with_columns(
                    pl.Series("CO_DACOM", matrix @ kernel),
                    pl.when(pl.col("fire_id") == fire)
                    .then(pl.col("transect_number"))
                    .otherwise(None)
                    .alias("transect_number"),
                )
                for row in measure(smooth, day):
                    if row["field"] == field:
                        output.append(
                            dict(
                                **row,
                                lead=kernel[0],
                                central=kernel[1],
                                lag=kernel[2],
                            )
                        )
    return pl.DataFrame(output, infer_schema_length=None)


def simultaneous(flights):
    """Compare tracer and controls on identical seconds and passes."""
    rows = []
    for day, frame in flights:
        t = frame["Time_Start"].to_numpy()
        for m, u, v, a, b, co, _, _ in candidates(frame):
            y = frame["C6H10O5"].to_numpy()
            signal = y - background(t, y, u, v)
            for field in ["CO_DACOM", *TARGETS[1:], "OA_PM1_AMS"]:
                raw = frame[field].to_numpy()
                ctrl = raw - background(t, raw, u, v)
                s = np.isfinite(signal + ctrl)
                if min(s[a].sum(), s[b].sum()) < max(3, 0.5 * len(a)):
                    continue
                left, right = a[s[a]], b[s[b]]
                if (
                    min(
                        ctrl[left].sum(), ctrl[right].sum(), signal[right].sum()
                    )
                    <= 0
                ):
                    continue

                def ratio(w):
                    return (w[left].sum() / co[left].sum()) / (
                        w[right].sum() / co[right].sum()
                    )

                rows.append(
                    dict(
                        day=day,
                        **m,
                        control=field,
                        sugar=ratio(signal),
                        ctrl=ratio(ctrl),
                        relative=ratio(signal) / ratio(ctrl),
                    )
                )
    return pl.DataFrame(rows)


def paired_uncertainty(frame):
    """Bootstrap the paired score difference using whole fire IDs."""
    rng = np.random.default_rng(200819)
    rows = []
    for key in TARGETS:
        data = frame.filter(pl.col("field") == key).drop_nulls("low")
        means = (
            data.group_by("fire", maintain_order=True)
            .agg(
                (pl.col("liquid_error") - pl.col("relative_error"))
                .mean()
                .alias("gap")
            )
            .sort("fire")
        )
        gap = means["gap"].to_numpy()
        draws = rng.choice(gap, size=(10000, len(gap))).mean(axis=1)
        days = [
            data.filter(pl.col("day") != day)
            for day in sorted(data["day"].unique())
        ]
        deleted = [
            f.group_by("fire", maintain_order=True)
            .agg(
                (pl.col("liquid_error") - pl.col("relative_error"))
                .mean()
                .alias("gap")
            )["gap"]
            .mean()
            for f in days
        ]
        rows.append(
            dict(
                field=key,
                ids=len(gap),
                gap=gap.mean(),
                q025=np.quantile(draws, 0.025),
                q975=np.quantile(draws, 0.975),
                drop_min=min(deleted),
                drop_max=max(deleted),
            )
        )
    return pl.DataFrame(rows)


def screen(warm):
    """Run the initial prediction comparison followed by timing challenges."""
    flights = [
        (day, part.drop("day"))
        for (day,), part in warm.partition_by("day", as_dict=True).items()
    ]

    def run(**params):
        rows = [row for day, d in flights for row in measure(d, day, **params)]
        return pl.DataFrame(rows, infer_schema_length=None)

    initial = run()
    assert initial.height == 260
    spread, edges = spread_and_edges(flights)
    aligned = align(flights, edges)
    tests = {"original": initial, "edge": aligned}
    for kind in (1, 2, 3):
        tests[f"type{kind}"] = initial.filter(pl.col("kind") == kind)
    for day, _ in flights:
        tests[f"except_{day}"] = initial.filter(pl.col("day") != day)
    for lag in (-3, -2, -1, 1, 2, 3):
        tests[f"lag{lag}"] = run(lag=lag)
    for method in ("zero", "flat"):
        tests[method] = run(background_method=method)
    for m in (0.62, 1.38):
        tests[f"oa_{m}"] = run(oa_factor=m)
    table = pl.concat(
        [
            summarize(d).with_columns(pl.lit(tag).alias("test"))
            for tag, d in tests.items()
        ]
    )
    return {
        "passes": initial,
        "timing": weights(spread),
        "pass_summary": table,
        "matched_seconds": simultaneous(flights),
        "fire_bootstrap": paired_uncertainty(initial),
        "edge_passes": aligned,
        "edge_kernels": edges,
    }
