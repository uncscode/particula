"""Plot measured particle scaling and device occupancy for an extent sweep."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from particula import plotting


def plot_series(series_list, speed, memory):
    """Draw each independent sweep as its own series, without pooling trials."""
    colors = {
        "condensation": "teal",
        "coagulation": "rust",
        "coupled": "indigo",
    }
    for series in series_list:
        rows = series["points"]
        if not rows:
            continue
        gpu = series["backend"] == "cuda"
        workload = series["workload"]
        label = {"coupled": "Both"}.get(workload, workload.capitalize())
        color = plotting.COLORS[colors[workload]]
        sizes = [row["particles"] for row in rows]
        speed.plot(
            sizes,
            [1000 * r["complete"]["minimum_s"] for r in rows],
            color=color,
            marker="o" if gpu else "s",
            ls="-" if gpu else "--",
            markersize=3,
            label=f"{label} · {'GPU' if gpu else 'CPU'}",
        )
        if gpu:
            memory.plot(
                sizes,
                [
                    r["memory"]["observed_used_bytes"]
                    / r["memory"]["total_bytes"]
                    for r in rows
                ],
                color=color,
                ls="-",
                marker="o",
                markersize=3,
                label=label,
            )


@plt.style.context("particula.default")
def render(reports, destination):
    """Compare complete CPU/GPU steps and their measured device occupancy."""
    baseline = reports[0]["settings"]
    fields = ("layout", "fraction", "device", "repetitions")
    if baseline["layout"] == "boxes":
        fields += ("slots_per_box",)

    if any(r["settings"][k] != baseline[k] for r in reports for k in fields):
        raise ValueError(
            "plot together only matching layouts and timing settings"
        )
    points = [
        p
        for report in reports
        for series in report["series"]
        for p in series["points"]
    ]
    if not points:
        raise ValueError("no completed timing samples to plot")
    boards = {
        (p["memory"]["gpu"], p["memory"]["total_bytes"])
        for p in points
        if p["memory"]
    }
    if len(boards) > 1 or len({p["cpu"] for p in points}) > 1:
        raise ValueError(
            "plot reports from one hardware configuration together"
        )
    fig, (speed, memory) = plotting.subplots(1, 2)
    for values in reports:
        plot_series(values["series"], speed, memory)
    target = reports[0]["settings"]["fraction"]
    memory.axhline(
        target,
        ls=":",
        color="0.35",
        label="VRAM target",
    )
    memory.text(
        0.03,
        target + 0.015,
        f"{target:.0%} target",
        transform=memory.transAxes,
        color="0.35",
        fontsize=8,
    )
    memory.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    memory.set(
        title="Board VRAM occupied",
        xlabel="Initial particle count",
        xscale="log",
        ylim=(0, 1),
    )
    speed.set(
        title="Fastest complete step",
        xlabel="Initial particle count",
        ylabel="Elapsed time (ms)",
        xscale="log",
        yscale="log",
    )
    handles, labels = speed.get_legend_handles_labels()
    distinct = dict(zip(labels, handles, strict=True))
    fig.legend(
        distinct.values(),
        distinct.keys(),
        loc="outside upper center",
        ncol=3,
        fontsize=9,
        frameon=False,
    )
    plotting.fit(fig)
    fig.savefig(destination, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render([json.loads(path.read_text()) for path in args.input], args.output)
