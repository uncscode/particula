"""Draw coverage, interval widths and the paired sampler comparison offline."""

from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import polars as pl

root = Path(__file__).resolve().parents[2]
out = root / "docs/images/partridge-inversion"
out.mkdir(exist_ok=True, parents=True)
archive = root / "website/public/study-data/partridge-inversion/figure-data.zip"


def read(name):
    with ZipFile(archive) as z, z.open(name + ".csv") as f:
        return pl.read_csv(f)


def save(fig, name):
    fig.savefig(
        out / (name + ".webp"),
        dpi=180,
        pil_kwargs={"lossless": True, "method": 6},
    )
    plt.close(fig)


ink = "#203b40"
teal = "#246967"
rust = "#b65330"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
d = read("intervals")
fig, axes = plt.subplots(
    1, 2, figsize=(7.6, 3.45), layout="constrained", sharey=True
)
for ax, field, title, limit in zip(
    axes,
    ["cover", "width"],
    ["Cases covered (%)", "Mean width (cm⁻³)"],
    [117, 255],
):
    for j, model in enumerate(["smooth", "zero", "wide"]):
        for k, (channel, color) in enumerate([("bulk", teal), ("size", rust)]):
            q = d.filter(model=model, channel=channel)
            y = 2 - j + 0.18 - 0.36 * k
            v = (
                100
                * q.filter(
                    pl.col("delta").is_between(pl.col("lo"), pl.col("hi"))
                ).height
                / 192
                if field == "cover"
                else (q["hi"] - q["lo"]).mean()
            )
            ax.barh(y, v, 0.29, color=color)
            ax.text(v + limit * 0.02, y, f"{v:.0f}", va="center")
    ax.set_yticks([2, 1, 0], ["Smooth", "Shifts off", "Shifts on"])
    ax.set(xlim=(0, limit), ylim=(-0.52, 2.6))
    ax.set_title(title, weight="bold", color=ink)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
axes[0].axvline(90, color=ink, ls=":", lw=1.2)
fig.legend(
    axes[0].patches[:2],
    ["Bulk readings", "Bulk + nitrate share below 145 nm"],
    loc="outside lower center",
    ncol=2,
    frameon=False,
)
save(fig, "coverage")
b = read("fixed")
fig, axes = plt.subplots(
    2, 2, figsize=(7.6, 5.5), sharex=True, sharey=True, layout="constrained"
)
for ax, c, title in zip(
    axes.flat,
    ["bulk", "size", "near", "both"],
    ["Bulk readings", "+ nitrate share", "+ CCN at 0.18%", "+ both readings"],
):
    ax.axhline(0, color=ink, lw=1)
    for method, marker, offset, color, label in [
        ("emulator", "o", -0.10, teal, "Gaussian process"),
        ("table", "s", 0.10, rust, "Direct weighting"),
    ]:
        rows = b.filter(channel=c, conventional=method).sort("n")
        v, lo, hi = rows.select("diff", "lo", "hi").to_numpy().T
        ax.errorbar(
            [i + offset for i in range(7)],
            v,
            yerr=[v - lo, hi - v],
            fmt=marker,
            ms=4,
            capsize=2,
            color=color,
            label=label,
        )
    ax.set_title(title, fontsize=11, weight="bold", color=ink)
    ax.set_xticks(range(7), rows["n"].to_list(), fontsize=9)
    ax.set_xlabel(
        "Paired histories per method" if c in ("near", "both") else ""
    )
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    loc="outside lower center",
    ncol=2,
    frameon=False,
)
fig.supylabel("Brier score difference\n(network − comparison method)", size=11)
save(fig, "budget")
