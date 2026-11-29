"""Read HALO wind-profile rays and obtain a signal-screened horizontal vector."""

import argparse
import csv
from pathlib import Path

import numpy as np
from wind_evidence import clock, save_csv


def rays(path):
    header, data = path.read_text().split("****")
    assert "Range gate length (m):\t30.0" in header
    meta = []
    a = []
    for line in data.strip().splitlines():
        values = [float(x) for x in line.split()]
        if len(values) == 3:
            meta.append(values)
            a.append([])
        else:
            a[-1].append(values)
    return np.array(meta), np.array(a)


def projection(rays):
    az = np.deg2rad(rays[:, 1] + 251)
    el = np.deg2rad(rays[:, 2])
    return np.column_stack(
        [np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)]
    )


def main(src, out):
    rows = []
    for path in sorted(src.glob("Wind_Profile_46_*.hpl")):
        m, a = rays(path)
        ang = projection(m)
        assert len(a) == 3 and np.isclose(m[0, 2], 90) and np.allclose(m[1:, 2], 70)
        h = (a[:, :, 0] + 0.5) * 30 * ang[:, 2, None]
        for j, z in enumerate(h[1]):
            if not 22 <= z <= 750:
                continue
            ok = np.searchsorted(h[0], z)
            w = np.interp(z, h[0], a[0, :, 1])
            snr = min(a[0, ok - 1 : ok + 1, 2].min(), *a[1:, j, 2]) - 1
            u, v = np.linalg.solve(ang[1:, :2], a[1:, j, 1] - ang[1:, 2] * w)
            rows.append(
                (
                    clock(60 * np.mean(m[:, 0])),
                    60 * np.mean(m[:, 0]),
                    z,
                    snr,
                    u,
                    v,
                    w,
                    snr >= 0.01,
                    snr >= 0.02,
                    snr >= 0.03,
                )
            )
    save_csv(
        out / "three-beam-profiles.csv",
        [
            "utc",
            "minute_utc",
            "height_agl_m",
            "min_snr",
            "u",
            "v",
            "vertical_scatterer_velocity",
            "pass_001",
            "pass_002",
            "pass_003",
        ],
        rows,
    )
    # Reconstruct the independently archived operational VAD and compare the steeper scan.
    ref = list(csv.DictReader((out / "wind-scans.csv").open()))
    validation = []
    for scan in sorted(src.glob("User3_46_*.hpl")):
        m, a = rays(scan)
        time_exp = float(m[:, 0].mean() * 60)
        uvw = np.linalg.lstsq(projection(m), a[:, :, 1], rcond=None)[0]
        dif = []
        for r in ref:
            z = float(r["height_agl_m"])
            if abs(float(r["minute_utc"]) - time_exp) < 0.1 and 22.5 <= z <= 187.5:
                j = int(round(z / 15 - 0.5))
                dif.extend(
                    (
                        uvw[:2, j]
                        - np.array([float(r["screened_u"]), float(r["screened_v"])])
                    ).tolist()
                )
        assert len(dif) == 24 and np.max(abs(np.array(dif))) < 1e-4
        snr = a[:, 27, 2] - 1
        validation.append(
            (
                clock(time_exp),
                time_exp,
                len(snr),
                int((snr >= 0.01).sum()),
                np.max(snr),
                np.max(abs(np.array(dif))),
            )
        )
    save_csv(
        out / "vad-validation.csv",
        [
            "utc",
            "minute_utc",
            "beams_412_5m",
            "beams_above_snr_001",
            "max_beam_snr",
            "max_lower_uv_error_m_s",
        ],
        validation,
    )
    match = []
    for t in sorted(set(x[1] for x in rows)):
        if not 870 <= t < 1020:
            continue
        t_vad = min((float(r["minute_utc"]) for r in ref), key=lambda m: abs(m - t))
        vv = [r for r in ref if abs(float(r["minute_utc"]) - t_vad) < 1e-6]
        zz = [float(r["height_agl_m"]) for r in vv]
        ds = [r for r in rows if r[1] == t and 98 <= r[2] <= 190 and r[8]]
        dif = []
        for r in ds:
            uv = [
                np.interp(r[2], zz, [float(rr[k]) for rr in vv])
                for k in ("screened_u", "screened_v")
            ]
            dif.append(np.hypot(uv[0] - r[4], uv[1] - r[5]))
        good = [r[2] for r in rows if r[1] == t and r[8]]
        match.append(
            (
                clock(t),
                t,
                t_vad - t,
                len(dif),
                np.median(dif),
                min(dif),
                max(dif),
                max(good),
            )
        )
    save_csv(
        out / "steep-vad-check.csv",
        [
            "utc",
            "minute_utc",
            "scan_lag_min",
            "matched_heights",
            "median_vector_difference_m_s",
            "min_difference",
            "max_difference",
            "highest_passing_gate_m",
        ],
        match,
    )
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    t_event = sorted(t for t in {x[1] for x in rows} if 870 <= t < 1020)
    for i, t in enumerate(t_event):
        profile = [x for x in rows if x[1] == t and 80 < x[2] <= 525]
        h = np.array([x[2] for x in profile])
        snr = np.array([x[3] for x in profile])
        uv = np.array([[x[4], x[5]] for x in profile])
        good = snr >= 0.02
        color = plt.get_cmap("viridis")(0.08 + 0.18 * i)
        axs[0].plot(
            np.hypot(uv[good, 0], uv[good, 1]),
            h[good],
            ".-",
            color=color,
            label=clock(t)[11:16],
        )
        axs[1].plot(np.maximum(snr, 1e-4), h, ".-", color=color)
    axs[0].legend(title="UTC", fontsize=8)
    axs[0].set(
        xlabel="Horizontal speed (m/s)", ylabel="Height above site (m)", ylim=(80, 525)
    )
    axs[1].set(
        xscale="log",
        xlabel="Weakest contributing beam SNR",
        ylabel="Height above site (m)",
        ylim=(80, 525),
    )
    axs[1].axvline(0.02, ls="--", c="0.3", lw=1, label="0.02 screen")
    axs[1].legend(fontsize=8)
    for ax in axs:
        ax.axhline(408.77, ls=":", c=".5", lw=1)
    fig.savefig(out / "steep-scan.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    x = p.parse_args()
    main(x.input, x.output)
