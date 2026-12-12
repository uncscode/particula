"""Plot the transfer of a C7-calibrated interaction across both salts."""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from tables import save_png, table


def main():
    """Score frozen C7 interaction fits against six C2 mixtures."""
    data = table("transfer")
    data = data.with_columns(
        pl.col("chain").str.strip_prefix("C").cast(pl.Int64)
    )
    observed = table("activation").rename({"v": "ovf"})
    data = data.join(observed, on=["host", "chain", "ovf"], validate="1:1")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), layout="constrained")
    models = [
        ("original", "Original", -0.18, "s", "#454d52"),
        ("primary", "70% C7 fit", 0, "^", "#007077"),
        ("joint", "Six-mixture C7 fit", 0.18, "D", "#a44630"),
    ]
    for ax, chain in zip(axes, [7, 2], strict=True):
        selected = data.filter(chain=chain).sort(["host", "ovf"])
        x = np.arange(len(selected))
        ax.axhline(0, color="#34424a", lw=0.8)
        ax.fill_between(
            [-0.5, 5.5],
            [-1, -1],
            [1, 1],
            color="#e3eee9",
            label="Within reported SD",
        )
        for col, label, offset, marker, color in models:
            ax.scatter(
                x + offset,
                (selected[col] - selected["target"]) / selected["sd"],
                marker=marker,
                color=color,
                label=label,
                s=30,
                zorder=3,
            )
        ax.set_xticks(
            x, labels=np.rint(selected["ovf"].to_numpy() * 100).astype(int)
        )
        ax.axvline(2.5, color="#a0abad", lw=0.8)
        ax.set_xlabel(
            "Sulfate                       NaCl\nOrganic dry volume (%)"
        )
        ax.set_title(
            "C7 calibration mixtures"
            if chain == 7
            else "C2 held out from both fits"
        )
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Prediction minus mean (reported SD)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncols=4,
        frameon=False,
        fontsize=8,
    )
    save_png(fig, "native-transfer.png", dpi=170)
    plt.close(fig)
