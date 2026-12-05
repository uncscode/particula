"""Plot complete-run condensation timings from a local or archived report."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
from particula import plotting
from scripts.gpu_studies.timing_reports import read_report


def timings_by_mode(report, boxes):
    """Index the requested box count in either a local or archived report."""
    series = {"serial": {}, "chunked": {}, "cpu": {}}
    for row in report["results"]:
        if row["boxes"] == boxes:
            for timing in row["timings"]:
                series[timing["mode"]][row["slots_per_box"]] = timing
    for row in report.get("native_cpu_reference_timing", {}).get("results", []):
        if row["boxes"] == boxes:
            series["cpu"][row["slots"]] = row
    return series


@plt.style.context("particula.default")
def render(report, destination, *, boxes=1, trial_slots=None):
    """Plot minima across sizes and all trials for one measured size."""
    series = timings_by_mode(report, boxes)
    sizes = sorted({size for timings in series.values() for size in timings})
    if not sizes:
        raise ValueError(f"no measurements for {boxes} box(es)")
    if trial_slots is None:
        trial_slots = 2048 if 2048 in sizes else sizes[-1]
    if trial_slots not in sizes:
        raise ValueError(
            f"choose --trial-slots from the measured sizes {sizes}"
        )

    fig, (scaling, trials) = plotting.subplots(1, 2)
    styles = (
        ("serial", "GPU serial", plotting.COLORS["rust"], "s", "--"),
        ("chunked", "GPU chunked", plotting.COLORS["teal"], "o", "-"),
        ("cpu", "CPU (NumPy)", "0.38", "^", ":"),
    )
    for mode, label, color, marker, line in styles:
        timings = series[mode]
        if not timings:
            continue
        slots = sorted(timings)
        style = dict(label=label, color=color, linestyle=line, marker=marker)
        scaling.plot(
            slots,
            [1000 * timings[n]["minimum_s"] for n in slots],
            markersize=5,
            **style,
        )
        if trial_slots in timings:
            samples = sorted(
                1000 * s for s in timings[trial_slots]["samples_s"]
            )
            trials.plot(
                range(1, len(samples) + 1), samples, markersize=3, **style
            )
    scaling.set(
        xscale="log",
        yscale="log",
        title="Fastest complete run",
        xlabel=f"Slots per box ({boxes} {'box' if boxes == 1 else 'boxes'})",
        ylabel="Elapsed time (ms)",
    )
    if len(sizes) <= 6 and all(
        b / a > 1.25 for a, b in zip(sizes, sizes[1:], strict=False)
    ):
        scaling.set_xticks(sizes)
        scaling.xaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v:,.0f}")
        )
        scaling.xaxis.set_minor_formatter(plt.NullFormatter())
    scaling.legend(loc="best", fontsize=10, frameon=False)
    trials.set(
        title=f"Trials at {trial_slots:,} slots/box",
        xlabel="Trial rank (fastest first)",
        ylabel="Elapsed time (ms)",
        ylim=(0, None),
    )
    trials.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    plotting.fit(fig)
    fig.savefig(destination, dpi=300)
    plt.close(fig)


def main():
    """Render a saved report without rerunning any simulation."""
    docs = Path(__file__).resolve().parents[2] / "docs"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        help="Timing report (default: published condensation measurements)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Figure path (default: PNG beside the input)",
    )
    parser.add_argument(
        "--boxes", type=int, default=1, help="Measured box count to display"
    )
    parser.add_argument(
        "--trial-slots", type=int, help="Size shown in the trial-rank panel"
    )
    args = parser.parse_args()
    data = args.input or docs / "data/gpu/condensation-reductions-1828.json"
    if (
        args.input is None
        and args.output is None
        and (args.boxes != 1 or args.trial_slots is not None)
    ):
        parser.error("choose --output for a custom plot of the archived report")
    destination = args.output or (
        data.with_suffix(".png")
        if args.input
        else docs / "images/gpu/condensation-reductions-1828.png"
    )
    try:
        render(
            read_report(data),
            destination,
            boxes=args.boxes,
            trial_slots=args.trial_slots,
        )
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
