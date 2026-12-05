"""Plot fixed-work condensation timings from the archived RTX 5060 trials."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from particula import plotting


@plt.style.context("particula.default")
def render(report, destination):
    """Compare minimum times across slot counts and all trials at 2,048."""
    rows = sorted(
        (row for row in report["results"] if row["boxes"] == 1),
        key=lambda row: row["slots_per_box"],
    )
    fig, (scaling, trials) = plotting.subplots(1, 2)
    series = (
        ("serial", "GPU serial", "rust", "s", "--"),
        ("chunked", "GPU chunked", "teal", "o", "-"),
    )
    for mode, label, color, marker, line in series:
        slots, minima = [], []
        for row in rows:
            timing = next(t for t in row["timings"] if t["mode"] == mode)
            slots.append(row["slots_per_box"])
            minima.append(1000 * timing["minimum_s"])
            if row["slots_per_box"] == 2048:
                samples = sorted(1000 * s for s in timing["samples_s"])
                trials.plot(
                    range(1, len(samples) + 1),
                    samples,
                    color=plotting.COLORS[color],
                    linestyle=line,
                    marker=marker,
                    markersize=3,
                )
        scaling.plot(
            slots,
            minima,
            label=label,
            color=plotting.COLORS[color],
            marker=marker,
            linestyle=line,
            markersize=5,
        )
    cpu = sorted(
        report["native_cpu_reference_timing"]["results"],
        key=lambda row: row["slots"],
    )
    scaling.plot(
        [row["slots"] for row in cpu],
        [1000 * row["minimum_s"] for row in cpu],
        label="CPU (NumPy)",
        color="0.38",
        linestyle=":",
        marker="^",
        markersize=5,
    )
    scaling.set(
        xscale="log",
        yscale="log",
        title="Fastest complete run",
        xlabel="Particle slots in one box",
        ylabel="Elapsed time (ms)",
    )
    scaling.set_xticks([32, 128, 512, 2048, 16384])
    scaling.set_yticks([10, 30, 100, 300, 1000, 3000])
    for axis in (scaling.xaxis, scaling.yaxis):
        axis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value:,.0f}")
        )
    scaling.legend(loc="upper left", fontsize=10, frameon=False)
    trials.set(
        title=f"{report['repetitions']} runs at 2,048 slots",
        xlabel="Trial rank (fastest first)",
        ylabel="Elapsed time (ms)",
        ylim=(0, None),
    )
    trials.set_xticks([1, 8, 16, 24, 32])
    plotting.fit(fig)
    fig.savefig(destination, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    docs = Path(__file__).resolve().parents[2] / "docs"
    data = docs / "data/gpu/condensation-reductions-1828.json"
    render(
        json.loads(data.read_text()),
        docs / "images/gpu/condensation-reductions-1828.png",
    )
