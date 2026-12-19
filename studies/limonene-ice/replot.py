"""Render the graphical abstract and both chamber comparisons offline."""

from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import polars as pl
from particula.plotting.toc import add_toc_logo, save_toc_svg

root = Path(__file__).resolve().parents[2]
out = root / "docs/images/limonene-ice"
out.mkdir(parents=True, exist_ok=True)
archive = root / "website/public/study-data/limonene-ice/figure-data.zip"
with ZipFile(archive) as z, z.open("timing.csv") as f:
    data = pl.read_csv(f).sort("sec")

ink, teal, rust = "#203c43", "#006763", "#ae431d"
pairs = [
    ("observed", "Measured", teal, "o-"),
    ("mean_1024", "Particula", rust, "s--"),
]
plt.rcParams["svg.hashsalt"] = "limonene-ice"
with plt.style.context("particula.toc"):
    fig = plt.figure()
    fig.text(0.075, 0.879, "Limonene ice chamber", size=11.2, weight="bold")
    fig.text(0.075, 0.79, "Large particles per cm³", size=9.6)
    ax = fig.add_axes([0.16, 0.23, 0.485, 0.47])
    early = data[:6]
    for key, label, color, style in pairs:
        y = early[key].to_numpy()
        ax.plot(
            early["sec"] - early["sec"][0],
            y,
            style,
            color=color,
            lw=1.75,
            ms=4.4,
            mfc=color if key == "observed" else "#fbf2e3",
            markeredgewidth=1.3,
        )
        ax.text(
            5.35,
            y[-1],
            label,
            va="center",
            color=color,
            fontsize=8.6,
            weight="bold",
        )
    ax.set(
        xlim=(-0.2, 5.24),
        ylim=(30, 60),
        yticks=[30, 40, 50, 60],
        xticks=[0, 1, 2, 3, 4, 5],
    )
    ax.tick_params(labelsize=8.5, length=0)
    fig.text(0.075, 0.082, "Seconds from 16:19:58 UTC", size=9.3)
    add_toc_logo(fig, corner="top right")
    save_toc_svg(
        fig,
        out / "toc.svg",
        title="Measured and simulated counts in a limonene ice chamber",
        description=(
            "Over five seconds the measured concentration falls from "
            "55 to 35 particles per cubic centimeter while Particula rises "
            "from 43 to 49. The first six samples set the mean response."
        ),
    )
    plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(9, 3.85), sharey=True)
fig.subplots_adjust(left=0.09, right=0.977, bottom=0.2, top=0.72, wspace=0.22)
for ax, frame, title in zip(
    axes,
    [data[:6], data[6:11], data[11:]],
    ["First burst · fit", "Second burst", "Later dip"],
    strict=True,
):
    t = frame["sec"].to_numpy()
    for key, label, color, style in [
        *pairs,
        ("history", "Wall history fit", "#69528a", "^:"),
    ]:
        ax.plot(
            t - t[0],
            frame[key],
            style,
            color=color,
            label=label,
            lw=1.8,
            ms=5,
            mfc=color if key == "observed" else "white",
            mew=1.35,
        )
    ax.set(ylim=(0, 62), yticks=[0, 15, 30, 45, 60], xticks=t - t[0])
    ax.set_title(title, loc="left", weight="bold", color=ink, fontsize=11)
    start = datetime.fromtimestamp(int(t[0]), timezone.utc)
    ax.set_xlabel(f"Seconds from {start:%H:%M:%S} UTC", fontsize=9.5)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(length=0, pad=6)
axes[0].set_ylabel("Large particles per cm³")
fig.legend(
    *axes[0].get_legend_handles_labels(),
    ncol=3,
    loc="upper left",
    bbox_to_anchor=(0.076, 0.98),
    frameon=False,
)
fig.savefig(
    out / "timing.webp", dpi=165, pil_kwargs={"lossless": True, "method": 6}
)
plt.close(fig)

# Compare like-for-like time histories, then isolate the change across paths.
with ZipFile(archive) as z:
    with z.open("spatial.csv") as f:
        scans = pl.read_csv(f)
    with z.open("lanes.csv") as f:
        lanes = pl.read_csv(f)

fig, axes = plt.subplots(2, 2, figsize=(9.1, 6.15), height_ratios=[1.55, 1])
fig.subplots_adjust(
    left=0.097, right=0.97, bottom=0.105, top=0.84, wspace=0.17, hspace=0.62
)
for col, (day, start, span) in enumerate(
    [(23, 1708705198, 5), (28, 1709138222, 4)]
):
    ax, paths = axes[:, col]
    frame = scans.filter(
        (pl.col("day") == day)
        & pl.col("sec").is_between(start - 18, start + 22)
    ).sort("sec")
    x = frame["sec"].to_numpy() - start
    ax.axvspan(0, span, color="#e2e8e7")
    for key, name, color, style in [
        ("observed", "Measured", teal, "o-"),
        ("uniform", "Cold-spot mean", "#657488", "--"),
        ("spatial", "Spatial model", rust, "-"),
        ("sensor_fit", "Fitted exposure", "#7553a1", ":"),
    ]:
        ax.plot(x, frame[key], style, color=color, label=name, ms=3, lw=2)
    ax.set_title(f"{day} February", weight="bold", color=ink, loc="left")
    ax.set(
        xlim=(-18, 22),
        ylim=(0, 90),
        yticks=[0, 20, 40, 60, 80],
        xticks=[-15, -10, -5, 0, 5, 10, 15, 20],
    )
    anchor = datetime.fromtimestamp(start, timezone.utc)
    ax.set_xlabel(f"Seconds relative to {anchor:%H:%M:%S} UTC")
    if col == 0:
        ax.set_ylabel("Large particles per cm³")
        paths.set_ylabel("Change per cm³")
    measured = frame["observed"][18 + span] - frame["observed"][18]
    paths.axhline(0, color="#94a2a9", lw=1)
    paths.axhline(measured, color=teal, lw=2)
    group = lanes.filter(pl.col("day") == day).sort("position")
    base = group.filter(pl.col("layout") == "paths")
    limits = (
        group.group_by("position")
        .agg(
            (pl.col("last") - pl.col("first")).min().alias("low"),
            (pl.col("last") - pl.col("first")).max().alias("high"),
        )
        .sort("position")
    )
    paths.fill_between(
        limits["position"].to_numpy(),
        limits["low"].to_numpy(),
        limits["high"].to_numpy(),
        color="#f4d8c5",
    )
    paths.plot(base["position"], base["last"] - base["first"], color=rust, lw=2)
    paths.text(
        0.5,
        measured + 2.2,
        f"Measured  {measured:.1f}".replace("-", "−"),
        ha="center",
        va="bottom",
        color=teal,
        weight="bold",
        fontsize=9,
    )
    paths.set(
        xlim=(0, 1),
        ylim=(-46, 16),
        yticks=[-40, -20, 0, 10],
        xticks=[0, 0.5, 1],
        xticklabels=["C4 side", "Middle", "C5 side"],
    )
    paths.set_title(
        f"Change over {span} seconds by path",
        loc="left",
        weight="bold",
        fontsize=10,
        color=ink,
    )
    for axis in (ax, paths):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.22)
        axis.tick_params(length=0, pad=5, labelsize=9)
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    loc="upper center",
    frameon=False,
    ncol=4,
    bbox_to_anchor=(0.52, 0.987),
    fontsize=10,
    columnspacing=1.5,
)
fig.savefig(
    out / "spatial.webp", dpi=165, pil_kwargs={"lossless": True, "method": 6}
)
plt.close(fig)
