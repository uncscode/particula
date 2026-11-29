"""Plot the open-boundary source comparison from its four published series."""

from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZipFile

import matplotlib as mpl
import numpy as np
from figures import IMAGES, ROOT, column, read, save, utc_axis
from matplotlib import pyplot as plt

ARCHIVE = (
    ROOT / "website/public/study-data/hyytiala-ice-burst/open-flow-plot.zip"
)


def draw(archive, output):
    """Show the crest and held-out flux at their respective scales."""
    with (
        ZipFile(archive) as z,
        plt.style.context("particula.default"),
        mpl.rc_context(
            {"svg.fonttype": "none", "svg.hashsalt": "hyytiala-open-flow"}
        ),
    ):
        flux = read(z, "open-flow-flux.csv")
        x = column(flux, "start_utc_min") + 2.5
        fig, (ax, late) = plt.subplots(
            1,
            2,
            figsize=(10, 4.1),
            gridspec_kw={"width_ratios": [1.35, 1]},
            layout="constrained",
        )
        for panel in (ax, late):
            for key, label, color, style in (
                ("camera", "Ground camera", "#19352d", "o-"),
                ("local", "Local yield pulse", "#b14919", "-"),
                ("patch", "Incoming ice patch", "#375cb3", "--"),
                ("constant", "Constant yield alone", "#777777", ":"),
            ):
                show = (x >= 890) if panel is ax else (x >= 1000)
                panel.plot(
                    x[show],
                    column(flux, key)[show],
                    style,
                    label=label,
                    color=color,
                    markersize=3,
                    linewidth=1.8,
                    zorder=3 if key == "camera" else 2,
                )
            panel.set_xlabel("Time on 16 February (UTC)")
        ax.set(
            title="Camera arrivals through the burst",
            ylabel="Crystal flux (m⁻² s⁻¹)",
            xlim=(890, 1075),
        )
        ax.axvspan(1000, 1075, color="#e5eceb", zorder=0)
        ax.axvline(1000, color="#536b66", lw=1)
        utc_axis(ax, [900, 930, 960, 990, 1020, 1050])
        ax.legend(loc="upper right", fontsize=8)
        late.set(
            title="Predictions after fitting ended",
            xlim=(1000, 1075),
            ylabel="Crystal flux (m⁻² s⁻¹)",
        )
        late.axvspan(1030, 1075, color="#e5eceb", zorder=0)
        late.set_yscale("symlog", linthresh=1)
        late.set_ylim(bottom=-0.03)
        ticks = np.array([0, 1, 10, 100, 1000, 10000])
        late.set_yticks(ticks[ticks <= late.get_ylim()[1]])
        late.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:g}"))
        utc_axis(late, [1000, 1020, 1040, 1060])
        output.parent.mkdir(parents=True, exist_ok=True)
        save(fig, output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=IMAGES / "open-flow.svg")
    args = parser.parse_args()
    draw(args.archive, args.output)
