"""Plot measured particle scaling and device occupancy for an extent sweep."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import (
    FuncFormatter,
    LogLocator,
    NullLocator,
    PercentFormatter,
)
from particula import plotting

COLORS = {
    "condensation": plotting.COLORS["teal"],
    "coagulation": plotting.COLORS["rust"],
    "coupled": plotting.COLORS["indigo"],
}


def matched_speedups(series_list):
    """Pair CPU and CUDA minima for identical workloads and box shapes."""
    gpu_times = {
        (s["workload"], p["boxes"], p["slots"]): p["complete"]["minimum_s"]
        for s in series_list
        if s["backend"] == "cuda"
        for p in s["points"]
    }
    for series in series_list:
        if series["backend"] == "cuda":
            continue
        workload = series["workload"]
        matches = []
        for row in series["points"]:
            gpu = gpu_times.get((workload, row["boxes"], row["slots"]))
            if gpu is not None:
                matches.append(
                    (row["particles"], row["complete"]["minimum_s"] / gpu)
                )
        if matches:
            yield workload, sorted(matches)


def plot_series(series_list, speed, memory):
    """Draw each independent sweep as its own series, without pooling trials."""
    for series in series_list:
        rows = series["points"]
        if not rows:
            continue
        gpu = series["backend"] == "cuda"
        workload = series["workload"]
        label = {"coupled": "Both"}.get(workload, workload.capitalize())
        color = COLORS[workload]
        sizes = [row["particles"] for row in rows]
        speed.plot(
            sizes,
            [r["complete"]["minimum_s"] for r in rows],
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
    ratios = [pair for r in reports for pair in matched_speedups(r["series"])]
    layout = [["time", "memory"]]
    if ratios:
        layout.append(["ratio", "ratio"])
    fig, axes = plt.subplot_mosaic(
        layout, figsize=(8, 7 if ratios else 4.5), layout="constrained"
    )
    speed, memory = axes["time"], axes["memory"]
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
        title="One 0.01 s simulation step",
        xlabel="Initial particle count",
        ylabel="Minimum wall time, including setup",
        xscale="log",
        yscale="log",
    )
    # Show minute and hour landmarks even for runs that finish in seconds.
    lower, upper = speed.get_ylim()
    upper = max(upper, 3600 * 1.12)
    ticks = [
        (value * seconds, f"{value} {unit}")
        for seconds, unit, values in (
            (1e-6, "µs", (1, 10, 100)),
            (1e-3, "ms", (1, 10, 100)),
            (1, "s", (1, 10)),
            (60, "min", (1, 10)),
            (3600, "h", (1, 3, 10, 24, 72)),
        )
        for value in values
        if lower <= value * seconds <= upper
    ]
    speed.set_yticks([t for t, _ in ticks], [label for _, label in ticks])
    speed.yaxis.set_minor_locator(NullLocator())
    speed.set_ylim(lower, upper)
    if ratios:
        ratio = axes["ratio"]
        for workload, matches in ratios:
            sizes, factors = zip(*matches, strict=True)
            ratio.plot(
                sizes,
                factors,
                color=COLORS[workload],
                ls="-",
                marker="o",
                markersize=4,
            )
        ratio.axhline(1, color="0.4", ls=":", lw=1)
        ratio.set(
            title="GPU speedup over CPU at matched sizes",
            xlabel="Initial particle count",
            ylabel="CPU time / GPU time",
            xscale="log",
            yscale="log",
            xlim=speed.get_xlim(),
        )
        ratio.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ratio.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}×"))
        ratio.yaxis.set_minor_locator(NullLocator())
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
    fig.savefig(destination, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render([json.loads(path.read_text()) for path in args.input], args.output)
