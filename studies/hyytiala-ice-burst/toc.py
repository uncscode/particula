"""Render the Hyytiälä graphical abstract from the retained study results."""

import csv
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import (
    Ellipse,
    FancyArrowPatch,
    Polygon,
    Rectangle,
    Wedge,
)
from particula.plotting.toc import add_toc_logo, save_toc_svg

ROOT = Path(__file__).resolve().parents[2]
INK, TEAL, RUST, SLATE = "#243E43", "#135963", "#A44D21", "#617679"
PAPER, PALE = "#FBF2E3", "#CAD9D2"
ALT = (
    "At the camera burst, modeled crossings at 409 m were 10–13 km upwind "
    "for ice crystals and about 3 km upwind for pellet halves. Both reach the "
    "same camera. The measured crystal flux falls nearly to zero after the "
    "burst, while the constant-yield fall-time fit predicts later arrivals."
)


def crystal(ax, x, y):
    """Draw a faceted ice column at a representative crossing."""
    # A faceted column, consistent with the observed habit class.
    outline = np.array([[-7, -5], [-5, -8], [7, 2], [7, 6], [5, 8], [-7, -1]])
    ax.add_patch(
        Polygon(outline + [x, y], fc="#B5D3D0", ec=TEAL, lw=1.15, zorder=5)
    )
    ax.plot(
        [x - 7, x + 5, x + 7],
        [y - 5, y + 5, y + 6],
        color=TEAL,
        lw=0.7,
        zorder=6,
    )
    ax.plot([x + 5, x + 5], [y + 5, y + 8], color=TEAL, lw=0.7, zorder=6)


def draw(base=ROOT):
    """Render the graphical abstract from the archived plot values."""
    with ZipFile(
        base / "website/public/study-data/hyytiala-ice-burst/plot-data.zip"
    ) as archive:
        with archive.open("peak-distances.csv") as raw:
            tracks = list(csv.DictReader(TextIOWrapper(raw, encoding="utf-8")))
        with archive.open("ground-flux.csv") as raw:
            broad = list(csv.DictReader(TextIOWrapper(raw, encoding="utf-8")))
    crystal_ranges = [
        float(r["range_median_km"]) for r in tracks if r["population"] == "sip"
    ]
    median = {
        r["population"]: float(r["range_median_km"])
        for r in tracks
        if r["wind"] == "lower_offset_fades"
    }
    time = np.array([int(r["start_utc_min"]) - 870 + 2.5 for r in broad])
    measured = np.array([float(r["measured"]) for r in broad])
    fitted = np.array([float(r["constant_yield"]) for r in broad])
    with plt.style.context("particula.toc"):
        fig = plt.figure()
        scene = fig.add_axes(
            [0, 0, 1, 1], xlim=(0, 216), ylim=(0, 216), aspect="equal"
        )
        scene.set_axis_off()
        scene.text(
            12,
            200,
            "Modeled paths from 409 m",
            fontsize=10.3,
            weight="bold",
            color=INK,
        )
        add_toc_logo(fig, corner="top right")
        cam_x, floor, top = 190, 108, 156
        x_c = cam_x - 14 * median["sip"]
        x_p = cam_x - 14 * median["hemisphere"]
        scene.text(
            12, 183, "Ice crystals", color=TEAL, fontsize=10, weight="bold"
        )
        scene.text(
            12,
            172,
            f"{min(crystal_ranges):.0f}–{max(crystal_ranges):.0f} km upwind",
            color=INK,
            fontsize=8.4,
        )
        scene.text(
            119, 183, "Pellet halves", color=RUST, fontsize=10, weight="bold"
        )
        scene.text(119, 172, "≈3 km upwind", color=INK, fontsize=8.4)
        scene.plot([12, 199], [top, top], color=SLATE, lw=0.7, ls=(0, (2, 3)))
        # Lines illustrate connections between the inferred crossing points
        # and sampler. Vertical exaggeration keeps the small altitude legible.
        scene.plot([x_c, cam_x], [top, floor + 1], color=TEAL, lw=1.7)
        scene.plot(
            [x_p, cam_x], [top, floor + 1], color=RUST, lw=1.8, ls=(0, (3, 2))
        )
        crystal(scene, x_c, top)
        scene.add_patch(
            Wedge(
                (x_p, top + 1),
                6.4,
                177,
                357,
                fc="#DCB195",
                ec=RUST,
                lw=1,
                zorder=5,
            )
        )
        scene.add_patch(
            Ellipse(
                (x_p, top + 0.7),
                12.8,
                3.0,
                angle=-3,
                fc=PAPER,
                ec=RUST,
                lw=0.85,
                zorder=6,
            )
        )
        scene.text(13, 125, "Wind", fontsize=8, color=SLATE)
        scene.add_patch(
            FancyArrowPatch(
                (38, 128),
                (66, 128),
                arrowstyle="-|>",
                mutation_scale=8,
                color=SLATE,
                lw=1,
            )
        )
        scene.plot([12, 204], [floor - 6, floor - 6], color=SLATE, lw=0.7)
        scene.add_patch(
            Rectangle((cam_x - 4, floor - 3), 8, 5, fc=INK, ec=INK, lw=1)
        )
        scene.add_patch(
            Polygon(
                [
                    (cam_x - 4, floor + 0.3),
                    (cam_x - 8, floor + 2.2),
                    (cam_x - 8, floor - 2.5),
                    (cam_x - 4, floor - 0.8),
                ],
                closed=True,
                facecolor=INK,
            )
        )
        scene.plot([cam_x, cam_x], [floor - 3, floor - 6], color=INK, lw=1.5)
        scene.text(
            145, 105, "Ground camera", fontsize=8, color=INK, ha="center"
        )
        scene.text(
            12,
            87,
            "Ground crystal flux (m⁻² s⁻¹)",
            color=INK,
            fontsize=10,
            weight="bold",
        )
        ax = fig.add_axes([0.17, 0.180, 0.75, 0.185])
        ax.plot(time, measured, color=INK, lw=1.65, zorder=3)
        ax.plot(time, fitted, color=RUST, lw=1.25, ls=(0, (3, 2)), zorder=2)
        ax.set(
            xlim=(18, 205),
            ylim=(0, 4000),
            yticks=[0, 4000],
            yticklabels=["0", "4,000"],
            xticks=[30, 90, 150, 200],
            xticklabels=["15:00", "16:00", "17:00", "17:50"],
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color(SLATE)
        ax.tick_params(axis="both", length=2, pad=2, labelsize=7.6, colors=INK)
        scene.plot([13, 26], [9, 9], color=INK, lw=1.65)
        scene.text(30, 9, "Camera", va="center", color=INK, fontsize=8)
        scene.plot([77, 90], [9, 9], color=RUST, lw=1.35, ls=(0, (3, 2)))
        scene.text(
            94,
            9,
            "Constant-yield fall-time fit",
            va="center",
            color=INK,
            fontsize=8,
        )
        scene.text(
            119,
            21,
            "Time (UTC)",
            ha="center",
            va="center",
            color=SLATE,
            fontsize=7.3,
        )
        output = base / "docs/images/hyytiala-ice-burst/toc.svg"
        output.parent.mkdir(parents=True, exist_ok=True)
        save_toc_svg(
            fig,
            output,
            title="Different paths to the Hyytiälä ice burst",
            description=ALT,
        )
        plt.close(fig)


if __name__ == "__main__":
    draw()
