"""Redraw the ragweed comparison from the published figure tables."""

from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from particula.plotting.toc import add_toc_logo, save_toc_svg

root = Path(__file__).resolve().parents[2]
out = root / "docs/images/ragweed-ccn"
out.mkdir(parents=True, exist_ok=True)
archive = root / "website/public/study-data/ragweed-ccn/figure-data.zip"
if not archive.exists():
    archive = Path("figure-data.zip")


def read(name):
    """Read one CSV directly from the offline archive."""
    with ZipFile(archive) as book, book.open(name + ".csv") as stream:
        return pl.read_csv(stream)


def save(fig, name):
    """Write the lossless figure and release its canvas."""
    fig.savefig(
        out / (name + ".webp"),
        dpi=165,
        pil_kwargs={"lossless": True, "method": 6},
    )
    plt.close(fig)


c = pl.col
t = read("trace")
o = read("optical")
z = read("native").filter((c("level") == 6) & (c("tag") > 0)).sort("tag")
d = read("delivery").filter(c("amount") <= 250).sort("amount")
ink, teal, rust = "#1b3741", "#006864", "#aa4424"
plt.rcParams["svg.hashsalt"] = "ragweed"
with plt.style.context("particula.toc"):
    fig = plt.figure()
    fig.text(0.075, 0.88, "Ragweed fragments", weight="bold", fontsize=12)
    fig.text(0.075, 0.79, "Modeled droplet increase", fontsize=10)
    a = fig.add_axes([0.16, 0.31, 0.78, 0.36])
    a.set(xlim=(0, 8.55), ylim=(-0.6, 1.6))
    a.set_axis_off()
    for i, (p, col) in enumerate(zip(z["pct"], [teal, rust], strict=True)):
        y = 1 - i
        a.barh(y, p, 0.49, color=col)
        a.text(
            -0.3,
            y,
            "AB"[i],
            ha="right",
            va="center",
            weight="bold",
            fontsize=11,
        )
        a.text(
            p + 0.13,
            y,
            f"{p:.1f}%",
            va="center",
            color=col,
            weight="bold",
            fontsize=10,
        )
    a.plot([0, 0], [-0.47, 1.47], color=ink, lw=1.0)
    a.plot([5, 5], [-0.52, 1.47], color=ink, lw=1.25, ls="--")
    a.text(5, 1.57, "5% test", ha="center", va="bottom", fontsize=9)
    fig.text(0.075, 0.203, "Same dry sizes and bulk κ", fontsize=9.2)
    fig.text(0.075, 0.118, "Clean air  ·  0.4 m/s ascent", fontsize=9.2)
    add_toc_logo(fig, corner="top right")
    save_toc_svg(
        fig,
        out / "toc.svg",
        title="Two possible droplet responses to giant ragweed",
        description=(
            "Given the assumed supply, two populations with the same dry "
            "sizes and bulk water uptake increase the modeled count by "
            "2.91 and 6.19 percent after a 100 metre ascent."
        ),
    )
    plt.close(fig)
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.edgecolor": ink,
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlesize": 11,
        "axes.titlepad": 11,
    }
)
fig, (a, b) = plt.subplots(
    1,
    2,
    figsize=(9.3, 3.65),
    layout="constrained",
    gridspec_kw={"width_ratios": [1.55, 1]},
)
x = t["hours"].to_numpy()
a.fill_between(
    x, t["low"].to_numpy(), t["high"].to_numpy(), color="#cbd9de", alpha=0.7
)
for start in [3, 9, 15]:
    a.axvspan(start, start + 3, color="#fcde90", alpha=0.35)
    a.text(start + 1.5, 46, "Fan on", fontsize=9, ha="center")
a.plot(x, np.where(t["visible"], t["green"], np.nan), color=teal, lw=1.1)
a.set(
    title="A   Outlet counts rise during fan periods",
    xticks=range(0, 19, 3),
    xlim=(0, 18),
    ylim=(0, 51),
    xlabel="Hours from start",
    ylabel="Counter concentration (cm⁻³)",
)
b.set(
    title="B   The optical share changes",
    xticks=[1, 2, 3],
    xlim=(0.55, 3.45),
    ylim=(0, 1.66),
    xlabel="Fan period",
    ylabel="Optical / counter mean (%)",
)
r = o["ratio"].to_numpy() * 100
b.errorbar(
    [1, 2, 3],
    r,
    yerr=[
        r - o["ratio_low"].to_numpy() * 100,
        o["ratio_high"].to_numpy() * 100 - r,
    ],
    fmt="s",
    ms=7,
    capsize=5,
    color=rust,
)
for j, v in enumerate(r):
    b.text(j + 1.13, v, f"{v:.2f}", fontsize=9, va="center")
b.set_ylim(0, 1.86)
save(fig, "chamber")
fig, (a, b) = plt.subplots(1, 2, figsize=(9.3, 3.7), layout="constrained")
for j, (color, m) in enumerate([(teal, "o"), (rust, "s")]):
    row = z.row(j, named=True)
    values = [row[f"eq{k}"] / 1000 for k in [20, 33, 50]]
    a.scatter(
        [0.2, 0.33, 0.5],
        values,
        s=90 if j == 0 else 35,
        marker=m,
        facecolor="none" if j == 0 else color,
        edgecolor=color,
        lw=1.8,
        label="Population " + "AB"[j],
    )
    a.text(0.341, values[1], f"{values[1]:.1f}", va="center", color=color)
    b.plot(
        d["amount"],
        d["pct" if not j else "pct_B"],
        marker=m,
        ms=4.5,
        lw=1.5,
        ls="-" if not j else "--",
        color=color,
        label="AB"[j],
    )
a.set(
    title="A   Two equal readings hide a gap",
    xticks=[0.20, 0.33, 0.50],
    xlim=(0.165, 0.543),
    ylim=(0, 122),
    xlabel="Supersaturation (%)",
    ylabel="Potential CCN (thousands per grain)",
)
a.text(0.21, 16, "Both 20.9", ha="left")
a.text(0.49, 111, "Both 107.8", ha="right")
a.legend(frameon=False, loc="upper left", fontsize=9)
b.axhline(5, ls=":", color=ink, lw=1.5)
b.text(244, 5.32, "5% test", ha="right")
b.axvline(100, lw=0.8, color=ink, alpha=0.42)
b.set(
    title="B   The required supply differs",
    ylim=(0, 16),
    xlim=(0, 257),
    xlabel="Delivered grain equivalents per m³",
    ylabel="Modeled droplet increase (%)",
)
b.legend(frameon=False, loc="upper left", ncol=2)
save(fig, "pair")

# Use the same axes to compare uncertainty in fragments and background.
dense = read("narrow").sort("w")
pause = dense.filter(c("path") == "pause")
center = pause.filter(c("variant") == "base")
steady = dense.filter((c("path") == "steady") & (c("variant") == "base"))
fig, (a, b) = plt.subplots(
    1, 2, figsize=(9.3, 4.05), layout="constrained", sharey=True
)
styles = [(teal, "-"), (rust, "--"), ("#5d469a", "-."), ("#866211", ":")]
for ax in (a, b):
    ax.axhline(5, ls=(0, (3, 3)), color=ink, lw=1, zorder=0)
    ax.axvline(0.4, color=ink, alpha=0.28, lw=0.9)
    ax.set(
        xlim=(0.298, 0.472),
        xticks=[0.30, 0.35, 0.40, 0.45, 0.47],
        xlabel="Mean ascent speed (m/s)",
    )
    ax.set_ylim(bottom=-0.3, top=6.25)
for style, tag in zip(styles, ["1000", "1005", "1010", "1250"], strict=True):
    a.plot(
        center["w"],
        center[tag],
        label=f"Pause, {int(tag) / 1000:.3f}",
        color=style[0],
        ls=style[1],
        lw=2,
    )
a.plot(
    steady["w"],
    steady["1000"],
    label="Steady, 1.000",
    color="#607986",
    marker="o",
    ms=2.8,
    lw=1,
)
a.set(
    title="A   Spread in fragment size", ylabel="Modeled droplet increase (%)"
)
a.legend(
    frameon=False,
    fontsize=8.7,
    loc="upper left",
    bbox_to_anchor=(0.0, 0.78),
)
for style, (key, name) in zip(
    styles[:2],
    [
        ("base", "CCN panel"),
        ("direct", "Size panel"),
    ],
    strict=True,
):
    series = pause.filter(c("variant") == key)
    b.plot(
        series["w"],
        series["1000"],
        color=style[0],
        ls=style[1],
        lw=1.7,
        marker="o" if key == "base" else "s",
        ms=3,
        label=name,
    )
b.set(title="B   Background with 100 nm fragments")
b.legend(
    frameon=False, fontsize=8.7, loc="upper left", bbox_to_anchor=(0.0, 0.78)
)
save(fig, "velocity")
