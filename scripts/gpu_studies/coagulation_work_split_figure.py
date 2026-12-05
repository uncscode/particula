"""Plot measured pair-reduction work splits at a fixed capacity per box."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from particula import plotting
from scripts.gpu_studies.timing_reports import read_report


@plt.style.context("particula.default")
def render(report, destination):
    """Compare elapsed time for each split with one and four physical boxes."""
    fig, axes = plotting.subplots(1, 2, sharey=True)
    series = (
        ("coagulation", "auto", "Coagulation", "0.25", "o", "-"),
        (
            "condensation_then_coagulation",
            "serial",
            "Coupled · serial",
            plotting.COLORS["rust"],
            "s",
            "--",
        ),
        (
            "condensation_then_coagulation",
            "chunked",
            "Coupled · chunked",
            plotting.COLORS["teal"],
            "^",
            "-.",
        ),
    )
    caps = sorted(report["lane_caps"])
    for ax, boxes in zip(axes, (1, 4), strict=True):
        rows = {
            row["process"]: row["timings"]
            for row in report["results"]
            if row["boxes"] == boxes and row["slots_per_box"] == 2048
        }
        for process, mode, label, color, marker, line in series:
            points = sorted(
                (t["actual_lanes"], 1000 * t["minimum_s"])
                for t in rows[process]
                if t["condensation_reduction"] == mode
            )
            x, y = zip(*points, strict=True)
            ax.plot(x, y, color=color, ls=line, marker=marker, label=label)
        ax.set(
            xscale="log",
            xlabel="Pair-search lanes per box",
            title="One box" if boxes == 1 else "Four boxes",
        )
        ax.set_xticks(caps, [f"{n:,}" for n in caps], fontsize=9)
        ax.minorticks_off()
    axes[0].set_ylabel("Fastest complete run (ms)")
    axes[0].set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    plotting.fit(fig)
    fig.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    """Plot local campaign output or redraw the published figure."""
    docs = Path(__file__).resolve().parents[2] / "docs"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, help="Local coagulation sweep report"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Figure path (default: PNG beside local input)",
    )
    args = parser.parse_args()
    data = args.input or docs / "data/gpu/coagulation-work-splits-1830.json"
    destination = args.output or (
        data.with_suffix(".png")
        if args.input
        else docs / "images/gpu/coagulation-work-splits-1830.png"
    )
    render(read_report(data), destination)


if __name__ == "__main__":
    main()
