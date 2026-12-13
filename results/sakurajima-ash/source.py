# %% [markdown]
# # How much ash can a falling particle collect at Sakurajima?
#
# A particle falling 500 m can collect only the ash it encounters.
# Check the concentration peak, the three reconstructed exposures and
# the speed of a very loosely packed cluster. The offline example uses
# four tables from the study archive. The full simulation requires CUDA.

# %%
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.ticker import FuncFormatter

# %% [markdown]
# ## A particle can reach the ground by either route
#
# The two clusters at the bottom have identical silhouettes. The arrows
# illustrate possible histories. Neither instrument tracked a cluster.


# %%
def histories():
    """Draw a schematic of two formation histories."""
    ink = "#20394a"
    rust = "#a5512f"
    teal = "#096d68"
    paper = "#f9f7f0"
    fig = plt.figure(figsize=(10, 5.3), facecolor=paper)
    ax = fig.add_axes((0, 0, 1, 1), aspect="equal")
    ax.set(xlim=(0, 1000), ylim=(0, 530))
    ax.axis("off")

    def label(x, y, text, color=ink, size=16, weight="normal", align="center"):
        """Place a label at a schematic level."""
        ax.text(
            x,
            y,
            text,
            color=color,
            fontsize=size,
            weight=weight,
            va="center",
            ha=align,
        )

    def grain(x, y, radius, color):
        """Draw an irregular grain with an edge visible inside a cluster."""
        outline = [
            (-0.98, 0.12),
            (-0.58, 0.89),
            (0.14, 1),
            (0.78, 0.60),
            (1, -0.18),
            (0.49, -0.91),
            (-0.46, -0.82),
        ]
        vertices = [(x + radius * u, y + radius * v) for u, v in outline]
        ax.add_patch(Polygon(vertices, fc=color, ec=paper, lw=1.2, zorder=3))

    def cluster(x, y, color):
        """Use the same arrangement of grains for both schematic endpoints."""
        grain(x - 19, y + 10, 22, color)
        grain(x + 13, y + 14, 25, color)
        grain(x - 1, y - 15, 22, color)
        grain(x + 27, y - 14, 13, color)

    def fall(x, y, end_x, end_y, color):
        """Dashed arrows indicate hypothetical paths."""
        ax.add_patch(
            FancyArrowPatch(
                (x, y),
                (end_x, end_y),
                arrowstyle="-|>",
                mutation_scale=18,
                lw=2.0,
                linestyle=(0, (4, 4)),
                color=color,
                zorder=2,
            )
        )

    label(369, 484, "Already large aloft", rust, 19, "bold")
    label(780, 484, "Grows as it falls", teal, 19, "bold")
    ax.plot([25, 975], [441, 441], color="#cdcfc6", lw=1)
    ax.plot([25, 975], [61, 61], color="#a4ada4", lw=1.5)
    ax.plot([575, 575], [82, 420], color="#d9dcd3", lw=1)
    label(27, 379, "Aircraft", weight="bold", align="left")
    label(27, 350, "height", weight="bold", align="left")
    ax.annotate(
        "",
        (58, 130),
        (58, 311),
        arrowprops={"arrowstyle": "<->", "color": ink, "lw": 1.4},
    )
    label(75, 222, "500 m", align="left")
    label(27, 95, "Ground", weight="bold", align="left")

    cluster(369, 361, rust)
    fall(369, 307, 369, 165, rust)
    cluster(369, 110, rust)
    grain(694, 379, 22, teal)
    grain(837, 374, 25, teal)
    grain(747, 362, 22, teal)
    grain(874, 350, 13, teal)
    fall(696, 342, 743, 271, teal)
    fall(836, 335, 802, 277, teal)
    fall(751, 328, 767, 278, teal)
    fall(877, 325, 827, 247, teal)
    cluster(780, 222, teal)
    fall(780, 180, 780, 150, teal)
    cluster(780, 110, teal)
    label(
        500,
        30,
        "Both routes can deliver a large cluster to the ground.",
        size=16,
    )
    return fig


# %% [markdown]
# ## How much fine ash was available?
#
# The counter measured many short samples. Compare masses derived from
# the workbook and the upper edges of its size bins. The peak lies
# outside the aircraft collection window, shaded in green.


# %%
def aircraft(a):
    """Plot the two event A fine-ash reconstructions in Japan Standard Time."""
    teal, dark = "#007974", "#203f52"
    t = (a["local_s"].to_numpy() - 14 * 3600) / 60
    fig, ax = plt.subplots(figsize=(9.5, 2.9), layout="constrained")
    ax.spines[["right", "top"]].set_visible(False)
    ax.axvspan(49, 55, color="#ddeee9", label="Aircraft tape open")
    ax.plot(
        t,
        a["mass_upper_mg_m3"],
        color=teal,
        lw=1.2,
        label="Upper bin edges, 2700 kg/m³",
    )
    ax.plot(
        t,
        a["mass_lower_mg_m3"],
        color=dark,
        lw=0.8,
        label="Workbook masses, 2500 kg/m³",
    )
    ax.annotate(
        "One 22–25 µm grain supplies 96% of this peak",
        xy=(
            t[np.argmax(a["mass_upper_mg_m3"].to_numpy())],
            a["mass_upper_mg_m3"].max(),
        ),
        xytext=(50.2, 5.7),
        arrowprops=dict(arrowstyle="->", color=dark),
        fontsize=9,
    )
    ax.set(
        xlabel="Local time on 11 November 2023 (JST)",
        ylabel="Fine ash (mg/m³)",
        ylim=(0, 6.8),
        title="The largest sample preceded the aircraft tape exposure",
    )
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, pos: f"14:{int(round(x)):02d}")
    )
    ax.legend(
        frameon=False, loc="upper right", bbox_to_anchor=(1, 0.77), fontsize=8
    )
    return fig


# %% [markdown]
# ## Does the wide cluster fall fast enough?
#
# The four diamonds use the peak concentration for the entire descent.
# Calculate the middle 80% of measured speeds in the smaller size class
# from the paired observations. Compare that interval with the simulated
# speed near 297 µm.


# %%
def speed(ground, peaks):
    """Compare the size and speed of the same simulated particle."""
    ink, rust, teal = "#243e43", "#a44d21", "#135963"
    small = ground.filter(pl.col("diameter_um") < 300)
    lo, hi = np.quantile(small["velocity_ms"].to_numpy(), [0.1, 0.9])
    np.testing.assert_allclose([lo, hi], [1.27, 2.28])
    point = peaks.filter(pl.col("shell_kg_m3") == 10)
    x, y = point.select("diameter_um", "velocity_ms").row(0)
    if len(ground) != 121 or len(peaks) != 4:
        raise ValueError("Check event A time, diameter and exposure filters.")
    fig, ax = plt.subplots(figsize=(7.3, 4.3), layout="constrained")
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e0e7e4")
    ax.axvspan(250, 400, color="#eef4f1")
    ax.scatter(
        ground["diameter_um"],
        ground["velocity_ms"],
        s=25,
        color=teal,
        alpha=0.62,
        linewidths=0,
        label="Ground laser",
    )
    ax.plot(
        peaks["diameter_um"],
        peaks["velocity_ms"],
        "D--",
        color=rust,
        lw=1.3,
        ms=6,
        label="Simulated at sustained peak",
    )
    ax.set(
        xlim=(125, 466),
        ylim=(0, 3.55),
        xlabel="Diameter (µm)",
        ylabel="Fall speed (m/s)",
        xticks=[150, 200, 250, 300, 350, 400, 450],
    )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1),
        ncol=2,
        frameon=False,
        fontsize=11,
        borderaxespad=0,
    )
    ax.annotate(
        f"{x:.0f} µm at {y:.2f} m/s",
        (x, y),
        xytext=(324, 0.79),
        color=rust,
        weight="bold",
        fontsize=10,
        arrowprops={"arrowstyle": "->", "color": rust},
    )
    ax.text(144, 2.64, "Typical speed at\n250 to <300 µm", color=ink)
    ax.text(144, 2.34, f"{lo:.2f}–{hi:.2f} m/s", weight="bold", color=teal)
    ax.plot([244, 244], [lo, hi], color=teal, marker="_", ms=7)
    ax.tick_params(colors=ink)
    return fig


# %% [markdown]
# ## Were the samples taken in the same place?
#
# Convert median aircraft positions into distances east and north of
# Arimura. The separation matters because a change in wind can move ash
# past the detector. The diagram suggests how to compare inflow with
# ground arrivals in a future experiment.


# %%
def routes(gps):
    """Map the two aircraft samples relative to the ground station."""
    ink, blue, teal, rust = "#18303d", "#235d81", "#126959", "#984821"
    lat0, lon0 = 31.555204, 130.678855
    fig = plt.figure(figsize=(12.8, 6.75), facecolor="white")
    fig.text(
        0.04,
        0.945,
        "Where could the large ash have formed?",
        fontsize=23,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.04,
        0.896,
        "Sakurajima  ·  Dry event A  ·  11 November 2023  ·  Times in JST",
        fontsize=12,
        color=ink,
    )
    ax = fig.add_axes([0.07, 0.25, 0.30, 0.52])
    ax.set_facecolor("#f4f7f8")
    for prefix, label, offset in [
        ("early", "Earlier aircraft\n14:35–14:39", (12, -10)),
        ("late", "Later aircraft\n14:49–14:55", (-103, -8)),
        (None, "Arimura ground site\nTape 14:55–14:56", (-135, -5)),
    ]:
        lat = float(gps[prefix + "_lat_deg"]) if prefix else lat0
        lon = float(gps[prefix + "_lon_deg"]) if prefix else lon0
        x = np.deg2rad(lon - lon0) * 6371000 * np.cos(np.deg2rad(lat0))
        y = np.deg2rad(lat - lat0) * 6371000
        ax.scatter(
            x, y, s=70, color=blue, marker="o" if prefix else "s", zorder=3
        )
        ax.annotate(
            label,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=10,
            color=ink,
            va="center",
        )
    ax.set_aspect("equal")
    ax.set_xlim(-570, 170)
    ax.set_ylim(-110, 890)
    ax.set_xticks([-400, -200, 0])
    ax.set_yticks([0, 200, 400, 600, 800])
    ax.grid(color="white", linewidth=1.3)
    ax.tick_params(colors=ink, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("East of ground site (m)", color=ink)
    ax.set_ylabel("North of ground site (m)", color=ink)
    fig.text(
        0.04,
        0.817,
        "Observed sampling locations",
        weight="bold",
        fontsize=15,
        color=ink,
    )
    fig.text(
        0.04,
        0.065,
        "Aircraft tapes sampled near 584 m above sea level.\n"
        "The later flight also counted 0.35–40 µm grains,\n"
        "about 330 m horizontally from the ground site.",
        fontsize=10.5,
        color=ink,
        linespacing=1.45,
    )
    route = fig.add_axes([0.404, 0.115, 0.572, 0.73])
    route.set(xlim=(0, 1), ylim=(0, 1))
    route.axis("off")
    route.text(
        0.0,
        0.964,
        "Two histories can give the same ground crossing",
        fontsize=15,
        weight="bold",
        color=ink,
    )

    def box(x, y, w, h, title, body, color, bg):
        """Draw a history or instrument with its description."""
        route.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.012",
                facecolor=bg,
                edgecolor=color,
                lw=1,
            )
        )
        route.text(
            x + 0.012,
            y + h - 0.028,
            title,
            va="top",
            fontsize=11.4,
            weight="bold",
            color=color,
        )
        route.text(
            x + 0.012,
            y + h - 0.087,
            body,
            va="top",
            fontsize=10.4,
            color=ink,
            linespacing=1.34,
        )

    def arrow(x1, y1, x2, y2):
        """Connect a possible history to the downstream detector."""
        route.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>",
                lw=1.8,
                color="#586f7c",
                linestyle=(0, (3, 3)),
                mutation_scale=14,
            ),
        )

    box(
        0.015,
        0.682,
        0.453,
        0.203,
        "Already large on entry",
        "Arrives from above or the side.\nMay have aggregated earlier.",
        rust,
        "#fbf2ec",
    )
    box(
        0.518,
        0.682,
        0.457,
        0.203,
        "Grows during the last 500 m",
        "Smaller entrants collect ash or\nmerge and cross the size threshold.",
        teal,
        "#edf6f2",
    )
    arrow(0.24, 0.663, 0.40, 0.562)
    arrow(0.75, 0.663, 0.61, 0.562)
    box(
        0.147,
        0.375,
        0.703,
        0.172,
        "Ground at Arimura",
        "Laser disdrometer measures size and speed.\n"
        "Tape records footprints after impact.",
        blue,
        "#edf3f7",
    )
    route.text(
        0.015,
        0.307,
        "Proposed measurements along one moving fallout streak",
        fontsize=12.7,
        weight="bold",
        color=ink,
    )
    for y, name, detail in [
        (
            0.246,
            "Inflow",
            "Image intact coarse ash entering from above and the sides.",
        ),
        (
            0.164,
            "Transit",
            "Measure wind and travel time. Check loss and fragmentation.",
        ),
        (
            0.082,
            "Outflow",
            "Repeat calibrated size, speed and flux imaging at ground level.",
        ),
    ]:
        route.text(0.015, y, name, weight="bold", color=teal, fontsize=10.8)
        route.text(0.135, y, detail, color=ink, fontsize=10.4)
    fig.text(
        0.404,
        0.067,
        "Dashed arrows are possible histories. "
        "The aircraft and ground instruments sampled different particles.",
        color=ink,
        fontsize=8.7,
    )
    return fig


# %% [markdown]
# ## Compare the predicted growth with the 400 µm test size
#
# The seed starts at 125 µm. Subtract its initial diameter from each
# final diameter before rounding. Check the sustained peak separately
# since it represents an extreme assumption about the particle’s path.


# %%
def run_example(archive=None, output=None, *, vector=False):
    """Check the event A growth range and redraw the four figures."""
    if archive is None:
        archive = Path("analysis.zip")
        if not archive.exists():
            archive = (
                Path(__file__).resolve().parents[4]
                / "website/public/study-data/sakurajima-ash/analysis.zip"
            )
    with ZipFile(archive) as data:

        def table(name):
            with data.open(f"figures/{name}.csv") as stream:
                return pl.read_csv(stream)

        flight = table("flight")
        ends = table("endpoints")
        ground = table("ground")
        gps = table("locations").row(0, named=True)
    if (
        len(flight) != 446
        or len(ground.filter(pl.col("diameter_um") < 300)) != 95
    ):
        raise ValueError("Check the flight and ground windows.")
    np.testing.assert_allclose(
        flight["mass_upper_mg_m3"].max(), 6.114861, atol=1e-6
    )
    measured = ends.filter(pl.col("mode") != "peak").sort("mode")
    if measured["mode"].to_list() != ["ascent", "descent", "repeat"]:
        raise ValueError("Expected three reconstructed exposures.")
    diameters = measured["diameter_um"].to_numpy()
    np.testing.assert_allclose(
        diameters, [126.418934, 126.332734, 126.211956], atol=1e-6, rtol=0
    )
    print(
        f"Diameter gain over 500 m: {diameters.min() - 125:.1f}–{diameters.max() - 125:.1f} µm"
    )
    peaks = ends.filter(pl.col("mode") == "peak").sort("diameter_um")
    for draw, args in [
        (histories, ()),
        (aircraft, (flight,)),
        (speed, (ground, peaks)),
        (routes, (gps,)),
    ]:
        fig = draw(*args)
        if vector or output is not None:
            with plt.rc_context(
                {
                    "svg.hashsalt": draw.__name__,
                    "svg.fonttype": "none",
                    "font.sans-serif": ["DejaVu Sans", "Arial"],
                }
            ):
                stream = BytesIO()
                fig.savefig(stream, format="svg", metadata={"Date": None})
            plt.close(fig)
            if output is not None:
                output.mkdir(exist_ok=True, parents=True)
                (output / f"{draw.__name__}.svg").write_bytes(stream.getvalue())
            else:
                from IPython.display import SVG, display

                display(SVG(data=stream.getvalue().decode()))

        else:
            plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    run_example(opts.data, opts.output)

# %% [markdown]
# The measured fine ash produced a thin coating. Even the sustained
# peak needed very loose packing to approach 400 µm, and that made the
# particle settle slowly. To test collisions with coarser grains, use
# the archive’s full replay and compare both size and speed again.
