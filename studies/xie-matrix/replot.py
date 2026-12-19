"""Render the published figures with no simulation, fit or source downloads."""

from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import toc
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
INK, TEAL, RUST, GRAY, VIOLET = (
    "#19353e",
    "#076b68",
    "#a7431e",
    "#60737e",
    "#645491",
)
RULE = "#DADFD9"
STYLE = {
    "font.size": 11,
    "font.family": "DejaVu Sans",
    "text.color": INK,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.edgecolor": GRAY,
    "axes.labelcolor": INK,
    "axes.labelsize": 11.5,
    "axes.titleweight": "bold",
    "axes.titlesize": 12.5,
    "axes.titlepad": 12,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.axisbelow": True,
    "grid.color": RULE,
    "legend.frameon": False,
    "legend.fontsize": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.bbox": None,
    "lines.linewidth": 2.3,
}


def subset(df, **filters):
    """Select a series by physical labels rather than positions in a file."""
    return df.filter(*[pl.col(k) == v for k, v in filters.items()])


def series(df, *columns):
    """Use NumPy only at the plotting boundary."""
    return [df[key].to_numpy() for key in columns]


def pair(height=4.55, bottom=0.27):
    """Reserve the lower margin for a shared legend."""
    fig, axes = plt.subplots(1, 2, figsize=(9, height))
    fig.subplots_adjust(
        left=0.1, bottom=bottom, top=0.86, right=0.975, wspace=0.31
    )
    for ax in axes:
        ax.grid(axis="y", lw=0.7)
    return fig, axes


def key(fig, ax, ncol=2):
    """One legend below the axis titles."""
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        ncol=ncol,
        bbox_to_anchor=(0.51, 0.018),
        handlelength=2.9,
        columnspacing=1.45,
    )


def pulses(t):
    """The release and uptake signals use different starting phases."""
    fig, axes = pair()
    cases = [
        ("literal", "Lower K, fully mobile", TEAL, "-", 4.2),
        ("blocked", "Higher K, partly blocked", RUST, (0, (3, 3)), 2.0),
    ]
    for ax, column, heading in zip(
        axes,
        ("escape", "uptake"),
        ("a   Released from particles", "b   Taken up from vapor"),
        strict=True,
    ):
        for code, label, color, ls, lw in cases:
            df = subset(t["pulses"], sample="W1c", mass=5.0, model=code)
            seconds, f = series(
                df.filter(pl.col("t_s") <= 900).sort("t_s"), "t_s", column
            )
            ax.plot(
                seconds / 60, f * 100, ls=ls, lw=lw, color=color, label=label
            )
            if column == "escape" and code == "blocked":
                continue
            ax.text(
                15.7,
                f[-1] * 100,
                f"{f[-1]:.0%}",
                va="center",
                ha="left",
                weight="bold",
                color=INK if column == "escape" else color,
            )
        ax.set_title(heading, loc="left")
        ax.set(
            xlabel="Minutes after pulse",
            ylim=(0, 60),
            xlim=(0, 18.5),
            xticks=[0, 5, 10, 15],
            yticks=[0, 15, 30, 45, 60],
        )
    axes[0].set_ylabel("Fraction of starting dose (%)")
    axes[0].text(7.7, 35, "Same curve", ha="left", color=GRAY)
    key(fig, axes[0])
    return fig


def histories(t):
    """Normalize each trajectory by its own initial particulate concentration."""
    fig, axes = pair()
    for j, (initial, ax) in enumerate(zip((5.0, 50.0), axes, strict=True)):
        for name, label, color, style in [
            ("literal", "Lower K, fully mobile", TEAL, "-"),
            ("blocked", "Higher K, partly blocked", RUST, "--"),
        ]:
            df = subset(
                t["trajectories"], initial=initial, model=name, sample="W1c"
            ).sort("t_s")
            sec, p, mass = series(df, "t_s", "particle", "mass")
            ax.plot(sec / 3600, p * 100, color=color, ls=style, label=label)
            ax.scatter(3, p[-1] * 100, color=color, s=23)
            ax.text(
                3.12,
                p[-1] * 100,
                f"{100 * p[-1]:.1f}",
                va="center",
                ha="left",
                weight="bold",
                color=color,
            )
        ax.set(
            xlabel="Hours of dilution",
            xlim=(0, 3.81),
            xticks=[0, 1, 2, 3],
            ylim=(35, 103),
            yticks=[40, 55, 70, 85, 100],
        )
        ax.set_title(
            f"{'ab'[j]}   {initial:g} to {mass[-1]:.2f} µg/m³", loc="left"
        )
    axes[0].set_ylabel("Particle tracer remaining (%)")
    key(fig, axes[0])
    return fig


def flight(t):
    """Plot the field observable and the instrument response challenge."""
    fig, (a, b) = pair(4.9, 0.32)
    bins = t["sheridan_bins"]
    temp, obs = series(bins, "t_k", "nemr_g_g")
    for name, rule, label, color, ls in [
        ("liquid", "comparator", "Liquid", TEAL, "-"),
        ("W11", "relative", "Scaled W11", RUST, "--"),
    ]:
        model = subset(t["field_models"], rule=rule, sample=name).sort("bin_k")
        a.plot(
            temp,
            model["predicted_g_g"].to_numpy() * 1000,
            color=color,
            label=label,
            ls=ls,
        )
    a.scatter(
        temp,
        obs * 1000,
        marker="D",
        s=44,
        color=INK,
        label="Aircraft",
        zorder=6,
        edgecolor="white",
        linewidth=0.9,
    )
    a.set(
        xticks=[285, 289, 293, 297, 301],
        xlabel="Air temperature (K)",
        ylabel="Particle tracer / CO (mg/g)",
        ylim=(18, 33),
    )
    a.set_title("a   Sheridan descent", loc="left")
    a.legend(
        loc="lower left",
        bbox_to_anchor=(-0.09, -0.52),
        ncol=3,
        columnspacing=0.85,
        handlelength=1.4,
        handletextpad=0.4,
        fontsize=9.2,
    )
    df = subset(t["timing"], field="C6H10O5").sort("weight")
    for field, label, color, ls in [
        ("liquid", "Liquid", TEAL, "-"),
        ("relative", "Scaled W11", RUST, "--"),
        ("constant", "Constant", VIOLET, ":"),
    ]:
        b.plot(
            100 * df["weight"].to_numpy(),
            df[field + "_error"].to_numpy() * 1e3,
            color=color,
            label=label,
            ls=ls,
        )
    b.set(
        xlabel="Weight on adjacent seconds (%)",
        ylabel="Mean absolute error (mg/g)",
        xticks=np.arange(0, 51, 10),
        xlim=(0, 50),
    )
    b.set_title("b   Other warm passes", loc="left")
    b.legend(
        loc="lower left",
        bbox_to_anchor=(-0.09, -0.52),
        ncol=3,
        columnspacing=0.85,
        handlelength=1.5,
        handletextpad=0.4,
        fontsize=9.2,
    )
    return fig


def assay(t):
    """Compare table, plotted symbols and color-keyed thermal curves."""
    fig, (a, b) = pair(5.05, 0.28)
    df = t["panel_a"]
    a.scatter(
        df["log_c"],
        df["h_kj_mol"],
        color=TEAL,
        s=55,
        zorder=2,
        label="Dataset and pure mean",
    )
    a.scatter(
        df["from_x"],
        df["from_y"],
        facecolor="none",
        edgecolor=INK,
        s=116,
        marker="s",
        lw=1.25,
        label="Figure 2A",
    )
    for label, dx, dy in [
        ("pure", -25, -19),
        ("W1a", 6, -17),
        ("W1c", 11, 1),
        ("F11", -26, -1),
        ("W11", 9, -2),
        ("W1b", 6, 10),
    ]:
        x, y = subset(df, sample=label).select("log_c", "h_kj_mol").row(0)
        a.annotate(
            label,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=10,
        )
    a.set(
        xlabel="Apparent log₁₀ C* at 298 K",
        ylabel="Apparent enthalpy (kJ/mol)",
        ylim=(55, 116),
        xlim=(-0.62, 4.55),
    )
    a.set_title("a   Tabulated and plotted pairs", loc="left")
    order = ["W1a", "W1b", "W1c", "F11", "W11", "W13"]
    for j, label in enumerate(order):
        rows = subset(t["line_fits"], sample=label)
        fit = subset(rows, tolerance=12, upper_k=450).row(0, named=True)
        base, alt = fit["table_log"], fit["log_fit"]
        b.plot([base, alt], [j, j], color=GRAY, lw=1.5)
        b.scatter(base, j, color=TEAL, s=63, zorder=4)
        b.scatter(
            alt,
            j,
            marker="D",
            s=56,
            color=RUST,
            edgecolor="white",
            lw=0.7,
            zorder=5,
        )
    b.axvline(np.log10(11.0), color=GRAY, ls=":", lw=1.3, zorder=1)
    b.set(
        xlim=(-0.55, 3.1),
        ylim=(5.55, -0.55),
        yticks=range(6),
        yticklabels=order,
        xlabel="Apparent log₁₀ C* at 298 K",
    )
    b.set_title("b   Reading the Figure 2B key", loc="left")
    handles, labels = a.get_legend_handles_labels()
    handles.append(Line2D([], [], marker="D", ls="none", color=RUST))
    fig.legend(
        handles,
        labels + ["Figure 2B color fit"],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.026),
        ncol=3,
        handletextpad=0.55,
    )
    return fig


def calibration(t):
    """Direct check on a common calibration against the heating ramp."""
    fig, (a, b) = pair(5.7, 0.24)
    fig.subplots_adjust(left=0.115, right=0.943, wspace=0.43)
    df = t["peak_temperatures"].sort("t_peak")
    y = np.arange(df.height)
    a.grid(False)
    a.axvspan(623.0, 670.0, color="#fbe8db")
    a.axvline(623.0, color=RUST, ls="--", lw=1.5)
    a.text(618, 2.6, "623 K", ha="right", color=RUST, weight="bold")
    for j, row in enumerate(df.iter_rows(named=True)):
        a.plot([row["half_phi"], row["t_peak"]], [j, j], color=GRAY, lw=1)
    a.scatter(
        df["half_phi"],
        y,
        s=32,
        facecolor="white",
        edgecolor=TEAL,
        lw=1.3,
        zorder=4,
    )
    a.scatter(df["t_peak"], y, s=38, marker="o", color=INK, zorder=5)
    a.set(
        yticks=y,
        yticklabels=df["sample"].to_list(),
        ylim=(len(y) - 0.35, -0.7),
        xlim=(450, 670),
        xlabel="Implied peak (K)",
        xticks=[460, 510, 560, 610, 660],
    )
    a.set_title("a   C₆H₁₀O₅ in 13 deposits", loc="left")
    b.grid(False)
    for j, (panel, lo, hi) in enumerate([("b", 0, 1), ("e", 2, 3)]):
        q = subset(t["maxima"], panel=panel)
        for band, col, w in [(25, "#c4dcd7", 14), (6, TEAL, 7)]:
            row = subset(q, band=band).row(0, named=True)
            b.plot(
                [row["cool"], row["hot"]],
                [lo, lo],
                color=col,
                linewidth=w,
                solid_capstyle="butt",
            )
        labels = ["B1", "B2"] if j == 0 else ["W1a", "W1b", "W1c"]
        for i, label in enumerate(labels):
            tpeak = subset(df, sample=label)["t_peak"].item()
            ypoint = hi - 0.1 + i * 0.33
            b.scatter(tpeak, ypoint, s=41, color=INK)
            b.text(
                tpeak + 3.3, ypoint, label, va="center", ha="left", fontsize=10
            )
        b.text(
            423,
            lo - 0.33,
            "Pyrolysis oils" if j == 0 else "Douglas fir",
            weight="bold",
        )
    b.axhline(1.49, color=RULE, lw=1.0)
    b.set(
        xlim=(420, 567),
        ylim=(3.98, -0.7),
        yticks=[],
        xlabel="Temperature (K)",
        xticks=[430, 460, 490, 520, 550],
    )
    b.set_title("b   Strongest visible signals", loc="left")
    fig.legend(
        handles=[
            Line2D(
                [], [], marker="o", color=INK, ls="none", label="Full reference"
            ),
            Line2D(
                [],
                [],
                marker="o",
                mfc="white",
                color=TEAL,
                ls="none",
                label="Half reference",
            ),
            Patch(facecolor=TEAL, label="Within 6 px of top"),
            Patch(facecolor="#c4dcd7", label="Within 25 px"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.51, 0.038),
        ncol=4,
        columnspacing=1.35,
        fontsize=9.8,
        handlelength=1.35,
        handletextpad=0.5,
    )
    b.spines["left"].set_visible(False)
    return fig


def precision(t):
    """Show the physical assay and operating characteristics on separate axes."""
    fig, (a, b) = pair(5.0, 0.31)
    fig.subplots_adjust(wspace=0.39)
    a.axhline(0, color=INK, lw=1.0)
    order = ["W1a", "W1b", "W1c", "F11"]
    for source, label, marker, color, shift in [
        ("workbook", "Workbook", "o", TEAL, -0.1),
        ("legend", "Color fit", "D", RUST, 0.1),
    ]:
        df = subset(t["choices"], model="native", source=source)
        s = np.array(
            [subset(df, sample=name)["score"].item() for name in order]
        )
        a.scatter(
            np.arange(4) + shift,
            s * 100,
            color=color,
            s=70,
            marker=marker,
            label=label,
        )
    a.set(
        xticks=np.arange(4),
        xticklabels=order,
        xlim=(-0.5, 3.5),
        ylabel="Particle minus gas (% of dose)",
        xlabel="Thermal input scenario",
    )
    a.set_title("a   Predicted mean difference", loc="left")
    a.legend(loc="lower center", bbox_to_anchor=(0.5, -0.49), ncol=2)
    b.axhline(80, color=GRAY, ls=":", lw=1.7)
    b.text(8.2, 78, "80% target", ha="left", va="top", fontsize=9.5, color=GRAY)
    for sample, color, shape in [("W1c", TEAL, "o"), ("F11", RUST, "s")]:
        for err, ls in [(0.01, "-"), (0.02, "--")]:
            df = subset(t["power"], sample=sample, shared=err).sort("n")
            n, p, left, right = series(df, "n", "power", "lower", "upper")
            b.errorbar(
                n,
                100 * p,
                yerr=100 * np.array([p - left, right - p]),
                marker=shape,
                color=color,
                ls=ls,
                capsize=3,
                label=f"{sample} · {err:.0%}",
            )
    b.set(
        xlabel="Independent preparations",
        ylabel="Conditional power (%)",
        xticks=[8, 12, 16],
        xlim=(7.4, 16.6),
        ylim=(40, 102),
    )
    b.set_title("b   Shared calibration error", loc="left")
    b.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.54),
        ncol=2,
        handletextpad=0.55,
        columnspacing=1.1,
    )
    return fig


def choice(t):
    """Select a chemical target and an organic loading separately."""
    fig, (a, b) = pair(5.0, 0.31)
    for name, label, color, style in [
        ("C7H6O4", "C₇H₆O₄", TEAL, "-"),
        ("C16H14O4", "C₁₆H₁₄O₄", RUST, "--"),
        ("C9H6O4", "C₉H₆O₄", VIOLET, "-."),
        ("C6H10O5", "C₆H₁₀O₅", INK, ":"),
    ]:
        x, y = series(subset(t["gaps"], formula=name), "log_factor", "gap")
        a.plot(x, 100 * y, color=color, label=label, ls=style)
    values = t["loading_curves"]
    for m, col, style in zip(
        sorted(values["mass"].unique()),
        [TEAL, VIOLET, RUST],
        ["-", "-.", "--"],
        strict=True,
    ):
        x, y = series(subset(values, mass=m), "log_factor", "gap")
        b.plot(x, 100 * y, color=col, ls=style, label=f"{m:.3g} µg/m³")
    b.axhline(75.27072919, color=GRAY, lw=1.2, ls=":")
    b.text(
        -1.65,
        70.5,
        "75.3 points",
        ha="center",
        va="top",
        color=GRAY,
        fontsize=10,
    )
    for ax, name in [
        (a, "a   Four formulas at 1.38 µg/m³"),
        (b, "b   One formula, C₇H₆O₄"),
    ]:
        ax.set_title(name, loc="left")
        ax.set(
            xticks=[-3, -2, -1, 0],
            xticklabels=["0.001", "0.01", "0.1", "1"],
            ylim=(-3, 102),
            xlim=(-3, 0),
            xlabel="Multiplier on both thermal values",
        )
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, -0.55),
            ncol=2,
            handlelength=2.1,
            columnspacing=1.2,
        )
    a.set_ylabel("Particle fraction gap (points)")
    return fig


def residue(t):
    """Show the selected points and the information lost to missing records."""
    fig, (a, b) = pair(5.2, 0.32)
    fig.subplots_adjust(wspace=0.36)
    d = t["oil_points"]
    a.axhline(0, color=INK, lw=0.9)
    for within, high, col, marker, label in [
        (False, None, GRAY, "x", "Outside ramp"),
        (True, False, RUST, "^", "Weak start"),
        (True, True, TEAL, "o", "Stronger start"),
    ]:
        part = subset(d, within=within)
        if high is not None:
            part = subset(part, high=high)
        x, y = series(part, "log_c623", "change")
        a.scatter(x, y, color=col, s=37, marker=marker, label=label)
    a.set(
        xlabel="B1 extrapolated log₁₀ C* at 623 K",
        ylabel="Log₁₀ signal fraction ratio (B2 / B1)",
    )
    a.set_title("a   Shared formulas", loc="left")
    b.axhline(0, color=INK, lw=1.0)
    for case, col, label, offset in [
        ("unfiltered", GRAY, "All 50", -0.14),
        ("initial", TEAL, "Screened 24", 0),
        ("matched", RUST, "Matched 20", 0.14),
    ]:
        part = subset(t["rank_bounds"], subset=case, exponent=0.0).sort("temp")
        temp, lo, hi = series(part, "temp", "low", "high")
        x = np.arange(4) + offset
        if case == "matched":
            b.scatter(x, lo, color=col, label=label, marker="D", s=39, zorder=4)
        else:
            b.errorbar(
                x,
                (lo + hi) / 2,
                yerr=(hi - lo) / 2,
                fmt="none",
                ecolor=col,
                elinewidth=2,
                capsize=4,
                label=label,
            )
    b.set(
        xticks=np.arange(4),
        xticklabels=temp,
        ylim=(-0.65, 0.65),
        xlim=(-0.5, 3.5),
        ylabel="Kendall rank correlation",
        xlabel="Extrapolation temperature (K)",
    )
    b.set_title("b   Allowing all missing ranks", loc="left")
    for ax in (a, b):
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.50, -0.57),
            ncol=2,
            columnspacing=0.82,
            handlelength=1.35,
        )
    return fig


def access(t):
    """Two populations changing mobility after identical tracer initialization."""
    fig, axes = pair()
    for ax, code, title in zip(
        axes,
        ["dry", "late"],
        ["a   Slow diffusion throughout", "b   Faster diffusion after 2 h"],
        strict=True,
    ):
        if code == "late":
            ax.axvspan(2, 3, color="#eaf3f0", zorder=-2)
            ax.axvline(2, color=GRAY, lw=1.0, ls=":")
        for low, color, ls, label in [
            (True, TEAL, "-", "K = 4.79 µg/m³"),
            (False, RUST, "--", "K = 13 µg/m³"),
        ]:
            q = subset(t["switch_curves"], low=low, case=code).sort("hours")
            x, y = series(q, "hours", "particle")
            ax.plot(x, 100 * y, color=color, ls=ls, label=label)
            ax.scatter(3, 100 * y[-1], s=22, color=color, zorder=4)
            adjust = (2.5 if low else -2.5) if code == "dry" else 0.0
            ax.text(
                3.11,
                100 * y[-1] + adjust,
                f"{100 * y[-1]:.1f}",
                va="center",
                weight="bold",
                color=color,
            )
        ax.set_title(title, loc="left")
        ax.set(
            xticks=[0, 1, 2, 3],
            xlabel="Hours of dilution",
            xlim=(0, 3.8),
            ylim=(10, 104),
            yticks=[20, 40, 60, 80, 100],
        )
    axes[0].set_ylabel("Particle tracer remaining (%)")
    key(fig, axes[0])
    return fig


def moisture(t):
    """Two distinct null hypotheses respond differently to water and calibration."""
    fig, (a, b) = pair(4.95, 0.29)
    fig.subplots_adjust(left=0.10, right=0.971, wspace=0.4)
    model = t["growth"].filter(
        (pl.col("sample") == "W1c")
        & (pl.col("alpha") == 1)
        & (pl.col("diffusivity") == 1e-5)
        & (pl.col("rh") > 0.01)
    )
    x = np.arange(3)
    for name, offset, c, legend in [
        ("ideal", -0.17, TEAL, "Ideal water"),
        ("organic", 0.17, RUST, "κ = 0.04"),
    ]:
        vals = 100 * subset(model, case=name).sort("rh")["score"].to_numpy()
        a.bar(x + offset, vals, 0.31, color=c, label=legend)
    smoke = model.filter(pl.col("case").str.starts_with("dry"))
    for i, rh in enumerate((0.05, 0.5, 0.6)):
        s = subset(smoke, rh=rh)["score"].to_numpy() * 100
        a.vlines(i + 0.17, s.min(), s.max(), colors=INK, lw=1.8, zorder=4)
        a.scatter(
            [i + 0.17] * 2,
            [s.min(), s.max()],
            marker="_",
            s=70,
            color=INK,
            zorder=5,
        )
    a.axhline(0, color=GRAY, lw=1.0)
    a.set(
        xticks=x,
        xticklabels=["5", "50", "60"],
        ylim=(-10, 24),
        yticks=[-10, -5, 0, 5, 10, 15, 20],
        xlabel="Relative humidity (%)",
        ylabel="Particle minus gas (% of dose)",
    )
    a.set_title("a   Water as a solvent", loc="left")
    a.legend(loc="upper left", frameon=False)
    cap = t["capacity"]
    for label, c in [("W1c", TEAL), ("F11", RUST)]:
        for infinite, ls in [(False, "-"), (True, "--")]:
            sub = subset(cap, case="curve", sample=label).filter(
                pl.col("n").is_null() == infinite
            )
            b.plot(
                sub["cap"].to_numpy(),
                sub["power"].to_numpy() * 100,
                color=c,
                ls=ls,
                lw=2.3,
                label=label + (", infinite runs" if infinite else ", 16 runs"),
            )
            dot = subset(cap, case="solvent", sample=label).filter(
                pl.col("n").is_null() == infinite
            )
            b.scatter(
                dot["cap"],
                100 * dot["power"],
                s=42,
                color=c,
                edgecolor="white",
                zorder=5,
            )
    b.set(
        xlim=(0.997, 1.303),
        ylim=(0, 104),
        xticks=[1, 1.1, 1.2, 1.3],
        xlabel="Capacity ceiling, c",
        ylabel="Conditional power (%)",
    )
    b.set_title("b   Cost of a wider limit", loc="left")
    b.axhline(80, color=GRAY, lw=1.0, ls=":")
    b.axvline(
        subset(cap, case="solvent")["cap"][0],
        color=GRAY,
        lw=1.0,
        ls=":",
        zorder=1,
    )
    key(fig, b)
    return fig


def main():
    """All plots depend only on named members of the two bundled archives."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "website/public/study-data/xie-matrix",
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "docs/images/xie-matrix"
    )
    parser.add_argument("--compare-png", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    matplotlib.use("Agg")
    tables = {}
    needed = "pulses trajectories sheridan_bins field_models timing panel_a line_fits peak_temperatures maxima choices power gaps loading_curves oil_points rank_bounds switch_curves growth capacity".split()
    for name in ("source-data", "figure-data"):
        with ZipFile(args.data / (name + ".zip")) as z:
            for key in needed:
                if key + ".csv" in z.namelist():
                    with z.open(key + ".csv") as f:
                        tables[key] = pl.read_csv(f, infer_schema_length=None)
    for draw in (
        pulses,
        histories,
        flight,
        assay,
        calibration,
        precision,
        choice,
        residue,
        access,
        moisture,
    ):
        with plt.rc_context(STYLE):
            fig = draw(tables)
            path = args.out / (draw.__name__ + ".webp")
            fig.savefig(
                path, dpi=200, pil_kwargs={"lossless": True, "method": 6}
            )
            if args.compare_png:
                from PIL import Image

                png = path.with_suffix(".png")
                fig.savefig(png, dpi=200, pil_kwargs={"optimize": True})
                with Image.open(png) as a, Image.open(path) as b:
                    assert np.array_equal(
                        np.asarray(a.convert("RGBA")),
                        np.asarray(b.convert("RGBA")),
                    )
                print(path.name, path.stat().st_size, png.stat().st_size)
            plt.close(fig)
    toc.main(args.data / "figure-data.zip", args.out / "toc.svg")


if __name__ == "__main__":
    main()
