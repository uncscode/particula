"""Test the presence of a polarimetric slow echo against a middle-speed background."""

import argparse
import csv
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def compute(
    d, threshold, noise, relative, window=(-0.5, 1.5), fields=False, min_bins=2
):
    v = d["vv"].astype(float)
    h = d["hh"].astype(float)
    w = d["downspeed_m_s"]
    mid = (w >= 2) & (w <= 4)
    with np.errstate(divide="ignore", invalid="ignore"):
        ref = h[:, :, mid].sum(axis=2) / v[:, :, mid].sum(axis=2)
        ldr = 10 * np.log10(h / v)
        ok = (h >= noise * d["noise_h"][:, :, None]) & (
            v >= noise * d["noise_v"][:, :, None]
        )
        ok &= (ldr >= threshold) & (ldr >= 10 * np.log10(ref[:, :, None]) + relative)
    ok &= (w >= window[0]) & (w <= window[1])
    # Require a pair of adjacent velocity intervals satisfying every criterion.
    runs = np.lib.stride_tricks.sliding_window_view(ok, min_bins, axis=-1).all(axis=-1)
    ok = np.logical_or.reduce(
        [np.pad(runs, ((0, 0), (0, 0), (j, min_bins - j - 1))) for j in range(min_bins)]
    )
    # Cross-power above what middle-speed scatterers would contribute at this co-power.
    mass = np.where(ok, np.maximum(h - v * ref[:, :, None], 0), 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        velocity = np.sum(mass * w, axis=2) / mass.sum(axis=2)
    if fields:
        noise_ok = (d["noise_h"] > 0) & (d["noise_v"] > 0)
        available = noise_ok & np.isfinite(ref) & (v[:, :, mid].sum(axis=2) > 0)
        band = (w >= window[0]) & (w <= window[1])
        total_h = h.sum(axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            raw_excess = np.maximum(
                h[:, :, band] - v[:, :, band] * ref[:, :, None], 0
            ).sum(axis=2)
            integrated = mass.sum(axis=2)
            return dict(
                available=available,
                detected=ok.any(axis=2) & available,
                excess_h=np.where(available, integrated, np.nan),
                raw_excess_h=np.where(available, raw_excess, np.nan),
                excess_h_fraction=np.where(available, integrated / total_h, np.nan),
                centroid=np.where(available, velocity, np.nan),
                slow_copolar_fraction=np.where(
                    available, v[:, :, band].sum(axis=2) / v.sum(axis=2), np.nan
                ),
            )
    return ok.any(axis=2), velocity, ldr


def five(d):
    """Report first 3-of-5 passing minutes, stamped at center of block."""
    for i in range(2, len(d) - 2):
        if d[i - 2 : i + 3].sum() >= 3:
            return i
    return np.nan


def analyse(src, out):
    d = np.load(src)
    w = d["downspeed_m_s"]
    t = d["minute"]
    z = d["height_m"]
    a, b, s = compute(d, -22, 2, 3)
    np.savez_compressed(
        out / "slow-echo-fields.npz",
        minute=t,
        height_m=z,
        **compute(d, -22, 2, 3, fields=True),
    )
    band0 = (t >= 15 * 60) & (t < 15 * 60 + 40)
    active = (t >= 15 * 60 + 30) & (t < 16 * 60 + 30)
    rows = []
    config = [
        ("reference", -22, 2, 3, (-0.5, 1.5)),
        ("low_noise", -22, 1, 3, (-0.5, 1.5)),
        ("high_noise", -22, 4, 3, (-0.5, 1.5)),
        ("loose_LDR", -24, 2, 2, (-0.5, 1.5)),
        ("strict_LDR", -20, 2, 4, (-0.5, 1.5)),
        ("wider_velocity", -22, 2, 3, (-1.0, 2.0)),
    ]
    profiles = []
    for name, thr, noise, rel, window in config:
        flags, vel, _ = compute(d, thr, noise, rel, window)
        for j, zz in enumerate(z):
            onset = five(flags[band0, j])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                q = np.nanpercentile(vel[active, j], [25, 50, 75])
            rows.append(
                dict(
                    case=name,
                    height_m=zz,
                    onset_utc_minute=onset + 900.5,
                    active_minutes=int(flags[active, j].sum()),
                    speed_q25=q[0],
                    speed_median=q[1],
                    speed_q75=q[2],
                )
            )
            if name == "reference":
                for i, m in enumerate(t):
                    profiles.append(
                        dict(
                            minute_utc=m + 0.5,
                            height_m=zz,
                            slow_detected=int(flags[i, j]),
                            speed_m_s=vel[i, j],
                        )
                    )
    for nm, data in [
        ("slow-echo-sensitivity.csv", rows),
        ("slow-echo-time-height.csv", profiles),
    ]:
        with (out / nm).open("w") as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
    ph = np.argsort(w)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7), layout="constrained")
    for ax, m in zip(axes[0], [14 * 60 + 50, 16 * 60], strict=True):
        i = np.where(t == m)[0][0]
        mask = (d["hh"][i] > 2 * d["noise_h"][i, :, None]) & (
            d["vv"][i] > 2 * d["noise_v"][i, :, None]
        )
        im = ax.pcolormesh(
            w[ph],
            z,
            np.where(mask, s[i], np.nan)[:, ph],
            vmin=-30,
            vmax=-15,
            cmap="viridis",
            shading="nearest",
        )
        ax.set(
            xlim=(-1.5, 9),
            ylim=(100, 1000),
            xlabel="Downward Doppler speed (m/s)",
            ylabel="Height (m)",
            title=f"{m // 60:02d}:{m % 60:02d} UTC",
        )
    fig.colorbar(im, ax=list(axes[0]), label="Spectral LDR (dB)")
    ax = axes[1, 0]
    mid = np.flatnonzero((t >= 14 * 60 + 50) & (t < 16 * 60 + 30))
    im = ax.pcolormesh(
        t[mid] - 900 + 0.5,
        z,
        b[mid].T,
        vmin=-0.25,
        vmax=1.3,
        cmap="magma",
        shading="nearest",
    )
    ax.set(
        xlabel="Minutes after 15:00 UTC",
        ylabel="Height (m)",
        title="Resolved slow echo",
        ylim=(100, 1000),
    )
    fig.colorbar(im, ax=ax, label="Downward speed (m/s)")
    ax = axes[1, 1]
    color = ["#4a3476", "#d47d2c", "#23827c"]
    for k, zz in enumerate([102, 409, 613]):
        j = np.argmin(abs(z - zz))
        # Density normalized to the strongest co-polar power bin at the same height.
        avg = d["vv"][active, j, :].mean(axis=0)
        with np.errstate(divide="ignore"):
            ax.plot(
                w[ph],
                10 * np.log10(avg[ph] / avg.max()),
                color=color[k],
                label=f"{z[j]:.0f} m",
            )
    ax.axvspan(-0.5, 1.5, color="#999999", alpha=0.15)
    ax.set(
        xlim=(-1.5, 8),
        ylim=(-35, 0),
        xlabel="Downward Doppler speed (m/s)",
        ylabel="Co-polar power (dB, relative to peak)",
        title="15:30–16:30 UTC",
    )
    ax.legend(frameon=False)
    fig.savefig(out / "slow-echo.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("compact", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    analyse(args.compact, args.output)
