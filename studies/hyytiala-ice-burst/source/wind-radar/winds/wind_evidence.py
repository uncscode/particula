"""Recover the measured winds, then bound transfer of their time dependence aloft."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
import numpy as np
from netCDF4 import Dataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MINS = np.arange(870, 1020)
RADAR_ALT = 150.0
MIDS = MINS + 0.5
BASE = datetime(2024, 2, 16)


def clock(t):
    return (BASE + timedelta(minutes=float(t))).isoformat(timespec="seconds")


def field(d, k):
    return np.ma.filled(d[k][:].astype(float), np.nan)


def save_csv(path, header, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def vector(speed, windfrom):
    a = np.deg2rad(windfrom)
    return -speed * np.sin(a), -speed * np.cos(a)


def fmtload(path):
    x = np.genfromtxt(path, skip_header=1, usecols=(7, 8, 9), encoding="latin1")
    x = x[: np.nanargmax(x[:, -1]) + 1]
    return x[(np.diff(x[:, -1], prepend=-np.inf) > 0) & (x[:, -1] < 1800)]


def run(src, out, sonde_path, echo):
    with Dataset(src / "wind.nc") as d:
        tm = field(d, "time") * 60
        z = field(d, "height") - RADAR_ALT
        scans = (tm > 847) & (tm < 1043)
        tm = tm[scans]
        # The two nearest bracketing scans are included to interpolate the event edges.
        u, v, ur, vr = [
            field(d, k)[scans] for k in ("uwind", "vwind", "uwind_raw", "vwind_raw")
        ]
        keep = z <= 1000
        rows = (
            (clock(t), t, z[j], u[i, j], v[i, j], ur[i, j], vr[i, j])
            for i, t in enumerate(tm)
            for j in np.where(keep)[0]
        )
        save_csv(
            out / "wind-scans.csv",
            (
                "utc",
                "minute_utc",
                "height_agl_m",
                "screened_u",
                "screened_v",
                "unscreened_u",
                "unscreened_v",
            ),
            rows,
        )
    with Dataset(src / "met.nc") as d:
        tm_met = np.rint(field(d, "time") * 60).astype(int)
        su, sv = vector(*[field(d, k) for k in ["wind_speed", "wind_direction"]])
        surface = np.column_stack([su[MINS], sv[MINS]])
        assert np.array_equal(tm_met[MINS], MINS)
    mast = list(csv.DictReader((src / "mast.csv").open()))
    by_min = {int(r["Hour"]) * 60 + int(r["Minute"]) - 120: r for r in mast}
    hdr = [
        "utc",
        "minute_utc",
        "station_u",
        "station_v",
        "mast16_8_u",
        "mast16_8_v",
        "mast67_2_u",
        "mast67_2_v",
        "mast125_u",
        "mast125_v",
    ]
    obs = []
    for t, (a, b) in zip(MINS, surface, strict=True):
        winds = []
        for level in ["168", "672", "1250"]:
            r = by_min[t]
            winds.extend(
                vector(
                    float(r["HYY_META.WSU" + level]), float(r["HYY_META.WDU" + level])
                )
            )
        obs.append((clock(t), int(t), a, b, *winds))
    save_csv(out / "station-mast-minute.csv", hdr, obs)
    with Dataset(src / "class.nc") as d:
        class_min = field(d, "time") * 60
        class_z = field(d, "height") - RADAR_ALT
        k = np.argmin(abs(class_z - 405))
        classes = field(d, "target_classification")[:, k]
        event = (class_min >= 870) & (class_min < 1020)
        save_csv(
            out / "classification-409m.csv",
            ["utc", "minute_utc", "height_agl_m", "target_class"],
            (
                (clock(t), t, class_z[k], int(a))
                for t, a in zip(class_min[event], classes[event], strict=True)
            ),
        )
    with Dataset(src / "stare.nc") as d:
        tm_l = field(d, "time") * 60
        z_l = field(d, "height") - RADAR_ALT
        event = (tm_l >= 870) & (tm_l < 1020)
        tm_l = tm_l[event]
        k = np.argmin(abs(z_l - 409))
        fall = -field(d, "v")[event, k]
        beta = field(d, "beta")[event, k]
        depol = field(d, "depolarisation")[event, k]
        near = np.abs(class_min[None, :] - tm_l[:, None]).argmin(axis=1)
        assert np.max(np.abs(class_min[near] - tm_l)) <= 0.26
        cl = classes[near]
        save_csv(
            out / "stare-405m.csv",
            [
                "utc",
                "minute_utc",
                "height_agl_m",
                "downward_velocity_m_s",
                "attenuated_backscatter_m_inv_sr_inv",
                "depolarisation",
                "nearby_cloudnet_class",
            ],
            (
                (clock(t), t, z_l[k], a, b, c, int(e))
                for t, a, b, c, e in zip(tm_l, fall, beta, depol, cl, strict=True)
            ),
        )
    radar = np.load(echo)
    j = np.argmin(abs(radar["height_m"] - 409))
    radar_minutes = np.asarray(radar["minute"])
    pairs = []
    for m in MINS:
        i = np.flatnonzero(radar_minutes == m)[0]
        ix = (tm_l >= m) & (tm_l < m + 1) & np.isfinite(fall)
        pairs.append(
            (
                clock(m),
                m,
                ix.sum(),
                np.median(fall[ix]) if ix.any() else np.nan,
                radar["centroid"][i, j],
                radar["detected"][i, j],
            )
        )
    save_csv(
        out / "stare-radar-minute.csv",
        [
            "utc",
            "minute_utc",
            "valid_stares",
            "stare_median_down_m_s",
            "radar_slow_echo_down_m_s",
            "radar_slow_detected",
        ],
        pairs,
    )
    # Interpolate the common measured portion only. 7.5 m is identically zero.
    common = (z >= 22.5) & (z <= 187.5)
    assert np.isfinite(u[:, common]).all() and np.isfinite(v[:, common]).all()
    measured_z = np.r_[0, z[common]]
    heights = np.unique(np.r_[np.arange(0, 1001, 10), measured_z, 408.84942626953125])
    snd = fmtload(sonde_path)
    sfc_to_aloft = np.empty((len(MINS), len(heights), 2))
    fade_to_aloft = sfc_to_aloft.copy()
    for a, scan in enumerate([u, v]):
        son = np.interp(heights, snd[:, 2] - RADAR_ALT, snd[:, a])
        dat = np.array(
            [np.interp(MIDS, tm, scan[:, idx]) for idx in np.where(common)[0]]
        ).T
        lower = np.column_stack([surface[:, a], dat])
        for it, m in enumerate(MINS):
            in_lower = heights <= 187.5
            lower_interp = np.interp(heights, measured_z, lower[it])
            top = lower[it, -1] - np.interp(187.5, heights, son)
            all_z = son + top
            fade = son + top * np.clip(
                (408.84942626953125 - heights) / (408.84942626953125 - 187.5), 0, 1
            )
            sfc_to_aloft[it, :, a] = np.where(in_lower, lower_interp, all_z)
            fade_to_aloft[it, :, a] = np.where(in_lower, lower_interp, fade)
    np.savez_compressed(
        out / "hybrid-wind.npz",
        minute_utc=MIDS,
        height_agl_m=heights,
        lower_offset_held=sfc_to_aloft,
        lower_offset_fades=fade_to_aloft,
        sounding=np.column_stack(
            [np.interp(heights, snd[:, 2] - RADAR_ALT, snd[:, a]) for a in (0, 1)]
        ),
    )
    checks = []
    for k, model in [("held", sfc_to_aloft), ("fades", fade_to_aloft)]:
        kk = heights <= 408.85
        zl = heights[kk]
        uv = np.trapezoid(model[:, kk], x=zl, axis=1) / zl[-1]
        for i, vec in enumerate(uv):
            checks.append((k, clock(MIDS[i]), MIDS[i], *vec, np.linalg.norm(vec)))
    save_csv(
        out / "mean-wind-to-409m.csv",
        [
            "upper_assumption",
            "utc",
            "minute_utc",
            "mean_u",
            "mean_v",
            "resultant_speed",
        ],
        checks,
    )
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    for i, t in enumerate(tm):
        if t < 870 or t >= 1020:
            continue
        ii = (z >= 22.5) & (z < 420) & np.isfinite(u[i])
        ax[0].plot(
            np.hypot(u[i, ii], v[i, ii]), z[ii], ".-", label=clock(t)[11:16], ms=4
        )
    ax[0].plot(
        np.hypot(snd[:, 0], snd[:, 1]),
        snd[:, 2] - RADAR_ALT,
        "k--",
        label="16:18 sounding",
    )
    ax[0].set(
        xlabel="Horizontal speed (m/s)",
        ylabel="Height above site (m)",
        xlim=(0, 22),
        ylim=(0, 440),
    )
    ax[0].legend(fontsize=8)
    ax[0].axhline(409, ls=":", color="0.4")
    ax[0].text(0.4, 413, "409 m radar gate", fontsize=8)
    pp = np.array([r[2:] for r in pairs], dtype=float)
    ax[1].plot(
        MIDS - 900, pp[:, 1], ".", ms=5, color="#b4581a", label="405 m optical return"
    )
    ax[1].plot(
        MIDS - 900, pp[:, 2], ".", ms=4, color="#357b87", label="409 m slow radar echo"
    )
    ax[1].set(
        xlabel="Minutes after 15:00 UTC",
        ylabel="Downward speed (m/s), symmetric log scale",
        yscale="symlog",
    )
    ax[1].axhline(0, color=".6", lw=0.7)
    ax[1].legend(fontsize=8)
    fig.savefig(out / "measured-wind.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["sources", "output", "sonde_txt", "slow_echo_fields"]:
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.sources, a.output, a.sonde_txt, a.slow_echo_fields)
