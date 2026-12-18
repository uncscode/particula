"""Render the graphical abstract and all three time windows offline."""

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
