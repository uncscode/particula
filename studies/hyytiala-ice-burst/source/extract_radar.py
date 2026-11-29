"""Summarize the 16 February Cloudnet profiles independently of VISSS."""

import argparse
import csv
import subprocess
import tempfile
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def field(path, name):
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "field.bin"
        subprocess.run(
            ["h5dump", "-d", name, "-b", "LE", "-o", str(dest), str(path)],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        a = np.fromfile(dest, "<f4").astype(float)
    a[a > 1e20] = np.nan
    return a


def summarize(path):
    t = field(path, "time") * 60
    z = field(path, "height") - field(path, "altitude")[0]
    keep = z <= 2010
    minute = np.arange(14 * 60, 18 * 60 + 10)
    data = {}
    for key in ["ldr", "v", "Zh"]:
        a = field(path, key).reshape(len(t), len(z))[:, keep]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            data[key] = np.array(
                [np.nanmedian(a[(t >= m) & (t < m + 1)], axis=0) for m in minute]
            )
    return minute, z[keep], data


def track(t, z, ldr, width=5):
    """Return interface contours in the lower radar echo. UTC minute centers."""
    rows = []
    for i, m in enumerate(t):
        row = {
            "utc_center": (
                datetime(2024, 2, 16) + timedelta(minutes=float(m) + 0.5)
            ).isoformat(),
            "minute_after_1430": m + 0.5 - 870,
        }
        low_half = width // 2
        p = np.nanmedian(
            ldr[max(i - low_half, 0) : min(i + low_half + 1, len(t))], axis=0
        )
        # In rain above the lower feature, near-spherical particles yield low depolarization.
        # Find the lowest radar return in a vertically smoothed profile, below the melting band.
        p = np.array(
            [np.nanmedian(p[max(j - 1, 0) : min(j + 2, len(z))]) for j in range(len(z))]
        )
        bg_gates = np.flatnonzero((z >= 500) & (z <= 1050))
        jb = bg_gates[np.nanargmin(p[bg_gates])]
        bg = p[jb]
        base = np.nanmedian(p[z < 190])
        contrast = base - bg
        row.update(near_ground_db=base, overlying_db=bg, contrast_db=contrast)
        identified = (870 <= m < 1020) and contrast >= 3
        row["interface_identified"] = int(identified)

        def cross(level):
            # Walk down from the liquid reference, taking the upper boundary of the lower echo.
            inds = np.flatnonzero(p[:jb] > level)
            if len(inds) == 0:
                return np.nan
            j = inds[-1]
            return np.interp(level, [p[j + 1], p[j]], [z[j + 1], z[j]])

        for key, f in [("low_m", 0.75), ("central_m", 0.5), ("high_m", 0.25)]:
            row[key] = cross(bg + f * contrast) if identified else np.nan
        row["fixed_minus26_db_m"] = (
            cross(-26) if identified and bg < -26 < base else np.nan
        )
        rows.append(row)
    return rows


def outputs(t, z, d, out):
    tracks = {s: track(t, z, d["ldr"], width=s) for s in (1, 5, 9)}
    rows = tracks[5]
    for r, a, b in zip(rows, tracks[1], tracks[9], strict=True):
        r["central_1min_m"] = a["central_m"]
        r["central_9min_m"] = b["central_m"]
    with (out / "radar-heights.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(figsize=(10, 4.7), layout="constrained")
    X = t + 0.5 - 840
    im = ax.pcolormesh(
        X, z, d["ldr"].T, shading="nearest", vmin=-30, vmax=-10, cmap="viridis"
    )
    fig.colorbar(im, ax=ax, label="Linear depolarization ratio (dB)")
    lo, ce, hi = ([r[k] for r in rows] for k in ("low_m", "central_m", "high_m"))
    ax.fill_between(
        X, lo, hi, color="white", alpha=0.32, label="25–75% of lower-echo contrast"
    )
    ax.plot(X, ce, color="white", linewidth=1.4, label="50% contour")
    for m in [30, 90, 180]:
        ax.axvline(m, color="white", ls=":", linewidth=1)
    ax.set_xticks(
        np.arange(0, 241, 30),
        [
            "14:00",
            "14:30",
            "15:00",
            "15:30",
            "16:00",
            "16:30",
            "17:00",
            "17:30",
            "18:00",
        ],
    )
    ax.set(
        xlim=(0, 240),
        ylim=(0, 1900),
        xlabel="16 February 2024 (UTC)",
        ylabel="Height above radar site (m)",
    )
    ax.text(156, 1570, "Melting layer", color="white", fontsize=9)
    ax.legend(loc="upper left", frameon=True, fontsize=8)
    fig.savefig(out / "radar-interface.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "radar", type=Path, help="Original radar.nc from the Pfeifer data archive"
    )
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    t, z, d = summarize(args.radar)
    np.savez_compressed(args.output / "radar-minute.npz", minute=t, height_agl_m=z, **d)
    outputs(t, z, d, args.output)
