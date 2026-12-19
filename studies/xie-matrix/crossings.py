"""Apply the paired low- and high-CO comparison to separate FIREX-AQ crossings."""

from __future__ import annotations

import numpy as np
import polars as pl
from sheridan import scale

COV = "Time_Start Static_Air_Temp Static_Pressure Relative_Humidity fire_id Smoke_flag transect_number transect_type transect_plume_number CO_DACOM OA_PM1_AMS".split()
TARGETS = ["C6H10O5", "BC_mass_90_550_nm", "CH3CN_NOAAUIOPTR", "C2H6_CAMS"]


def background(time, raw, before, after):
    """Interpolate means from non-smoke seconds adjacent to a pass."""
    ix = before[np.isfinite(raw[before])]
    jx = after[np.isfinite(raw[after])]
    if min(len(ix), len(jx)) < 15:
        return np.full_like(time, np.nan, dtype=float)
    return np.interp(
        time,
        [time[ix].mean(), time[jx].mean()],
        [raw[ix].mean(), raw[jx].mean()],
    )


def candidates(df):
    """Determine eligibility before examining any tracer response."""
    t = df["Time_Start"].to_numpy()
    smoke = df["Smoke_flag"].to_numpy()
    key = "fire_id transect_plume_number transect_number transect_type".split()
    co = df["CO_DACOM"].to_numpy()
    temp = df["Static_Air_Temp"].to_numpy() + 273.15
    oa = (
        df["OA_PM1_AMS"].to_numpy()
        * df["Static_Pressure"].to_numpy()
        / 1013
        * 273
        / temp
    )
    assert np.all(np.diff(t) > 0)
    groups = (
        df.with_row_index("id")
        .filter(pl.col("Smoke_flag") == 1)
        .drop_nulls(key)
        .partition_by(key, as_dict=True)
    )
    for (fire, plume, transect, kind), v in groups.items():
        idx = v["id"].to_numpy().astype(int)
        a, b = t[idx[0]], t[idx[-1]] + 1
        if b - a != idx.size:
            continue
        before = np.flatnonzero((t >= a - 60) & (t < a) & ~np.isfinite(smoke))
        after = np.flatnonzero((t >= b) & (t < b + 60) & ~np.isfinite(smoke))
        bg = background(t, co, before, after)
        excess = co - bg
        ok = (excess >= 50) & (oa > 0) & np.isfinite(temp)
        valid = idx[ok[idx]]
        if len(valid) < 12:
            continue
        order = valid[np.argsort(excess[valid], kind="stable")]
        n = len(valid) // 3
        low, high = order[:n], order[-n:]
        if excess[high].mean() / excess[low].mean() < 2:
            continue
        if min(temp[low].mean(), temp[high].mean()) < 293:
            continue
        if abs(temp[low].mean() - temp[high].mean()) > 2:
            continue
        if abs(bg[idx[0]] - bg[idx[-1]]) > 0.25 * excess[low].mean():
            continue
        if oa[high].mean() / oa[low].mean() < 1.5:
            continue
        meta = dict(
            fire=fire,
            plume=plume,
            pass_id=transect,
            kind=int(kind),
            start_s=int(a),
            stop_s=int(b),
            arm_n=n,
        )
        yield meta, before, after, low, high, excess, temp, oa


def predict(ix, excess, temp, oa, c, h):
    """Conditional mean particulate fraction, weighted by excess CO."""
    return np.average(
        1 / (1 + c * scale(temp[ix], h) / oa[ix]), weights=excess[ix]
    )


MODEL = {
    "constant": (0.0, 101.0),
    "relative": (13 * 10 ** (2.70 - 4.07), 66.0),
    "liquid": (13.0, 101.0),
    "spruce": (10**1.8, 101.0),
}
FACTOR = dict(
    zip(TARGETS, [22.414 / 28.01, 22.414 / 28010.0, 1.0, 0.001], strict=True)
)


def measure(df, day, lag=0, oa_factor=1.0, background_method="linear"):
    """Score the low-excess arm conditionally on the measured high arm."""
    rows = []
    t = df["Time_Start"].to_numpy()
    for m, u, v, low, high, co, temp, oa in candidates(df):
        for field in TARGETS:
            raw = np.roll(df[field].to_numpy(), lag)
            bg = background(t, raw, u, v)
            if background_method == "zero":
                bg = bg * 0.0
            if background_method == "flat":
                bg = np.full_like(bg, np.mean(bg[np.r_[low, high]]))
            signal = (raw - bg) * FACTOR[field]
            a = low[np.isfinite(signal[low])]
            b = high[np.isfinite(signal[high])]
            counts = dict(n_low=len(a), n_high=len(b))
            values = {}
            if min(len(a), len(b)) >= max(3, m["arm_n"] / 2):
                values = dict(
                    low=signal[a].sum() / co[a].sum(),
                    high=signal[b].sum() / co[b].sum(),
                    co_low=co[a].mean(),
                    co_high=co[b].mean(),
                    temp_low=temp[a].mean(),
                    temp_high=temp[b].mean(),
                    oa_low=oa[a].mean(),
                    oa_high=oa[b].mean(),
                )
                for name, (c, h) in MODEL.items():
                    ratio = predict(
                        a, co, temp, oa * oa_factor, c, h
                    ) / predict(b, co, temp, oa * oa_factor, c, h)
                    values[name] = ratio
                    values[name + "_error"] = abs(
                        values["low"] - ratio * values["high"]
                    )
            rows.append(dict(day=day, field=field, **m, **counts, **values))
    return rows


def scores(frame):
    return (
        frame.filter(pl.col("low").is_not_null())
        .group_by("field", "fire", maintain_order=True)
        .agg(
            *[pl.col(k + "_error").mean() for k in MODEL],
            pl.len().alias("n"),
        )
        .group_by("field", maintain_order=True)
        .agg(
            pl.len().alias("fires"),
            pl.col("n").sum().alias("passes"),
            *[pl.col(k + "_error").mean() for k in MODEL],
        )
        .sort("field")
    )
