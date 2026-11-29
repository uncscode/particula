"""Compare modeled wet spectra and lidar to the two-layer seed-growth model."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fit import DATA, WORK, chamber_grid, model
from joint import CASES, Instruments, gate_signal, paired_response
from matplotlib.colors import AsinhNorm
from scripts.pi_chamber_lidar.data import FIGURE_DATA, member
from water import calibrate


def summarize(data, out):
    """Score seed growth and both prescribed-flow source treatments."""
    inst = Instruments(data)
    checks = pd.read_csv(out / "water_refinement.csv")
    sel = checks[checks.nz == 32].sort_values("joint_fit_with_water").iloc[0]

    def selected(name):
        table = pd.read_csv(out / name)
        return table[table.idx == sel.idx].copy()

    chosen = sel.to_dict()
    settings = dict(
        flow=asdict(model(chosen)),
        diffusivity_m2_s=float(sel.K),
        tracer_lifetime_s=float(sel.tau),
        fit_row=int(sel.idx),
    )
    (out / "selected-flow.json").write_text(
        json.dumps(settings, indent=2) + "\n"
    )
    spec = selected("water_spectra.csv")
    lidar = selected("water_profiles.csv")
    source = selected("water_sources.csv")
    source.to_csv(out / "selected-wet-sources.csv", index=False)
    old_s = pd.read_csv(member(data, "reference/optics-spectra.csv"))
    old_l = pd.read_csv(member(data, "reference/optics-markers.csv"))
    # Old published text tables round particle diameters and model outputs.
    for case in CASES:
        g = spec["case"] == case
        q = old_s[old_s["case"] == case]
        np.testing.assert_allclose(
            q.diameter_um, spec.loc[g, "diameter_um"], rtol=2e-8
        )
        np.testing.assert_allclose(
            q.observed_cm3, spec.loc[g, "observed_cm3"], rtol=1e-8
        )
        spec.loc[g, "earlier_cm3"] = q.model_cm3.to_numpy()
        h = lidar["case"] == case
        earlier = old_l[old_l["case"] == case]
        np.testing.assert_allclose(earlier.height_m, lidar.loc[h, "height_m"])
        np.testing.assert_allclose(
            earlier.observed_signal_m2, lidar.loc[h, "observed_m2"]
        )
        lidar.loc[h, "earlier_m2"] = earlier.model_signal_m2.to_numpy()

    responses = paired_response(inst, chosen, 48, 36, 0.0)
    for ei, (column, local, _) in enumerate(responses):
        for i in [ei, 2 + ei]:
            case = CASES[i]
            g = spec["case"] == case
            b = source[source["case"] == CASES[i - ei]]
            target = b.effective_source_cm3_s.to_numpy() * sel.renewal
            spec.loc[g, "background_source_cm3"] = local * target
            optical = (column * target) @ inst.areas
            lidar.loc[lidar["case"] == case, "background_source_m2"] = (
                b.gain.iloc[0] * gate_signal(*optical.T, inst.z[i])
            )
            if ei == 0:
                np.testing.assert_allclose(
                    local * target,
                    spec.loc[g, "predicted_cm3"],
                    rtol=1e-7,
                    atol=1e-9,
                )
    spec.to_csv(out / "comparison_spectra.csv", index=False)
    lidar.to_csv(out / "comparison_lidar.csv", index=False)
    water_mass = np.pi * 998.2e-6 / 6 * (inst.d**3 - 0.130**3)
    rows = []
    for case in CASES:
        s = spec[spec["case"] == case]
        profile = lidar[lidar["case"] == case]
        cloud = s.diameter_um >= 2
        for name in ["observed", "earlier", "predicted", "background_source"]:
            n = s[name + "_cm3"].to_numpy()
            light = profile[name + "_m2"]
            visible = n.sum()
            # Differential peak per logarithmic wet-diameter interval.
            per_decade = n / np.diff(np.log10(inst.edges))
            mode = s.loc[cloud, "diameter_um"].to_numpy()[
                np.argmax(per_decade[cloud])
            ]
            hold_s, hold_l = ~s.fit, ~profile.fit
            rows.append(
                dict(
                    case=case,
                    model=name,
                    haze_cm3=n[~cloud].sum(),
                    cloud_cm3=n[cloud].sum(),
                    visible_cm3=visible,
                    mode_um=mode,
                    liquid_mg_m3=n @ water_mass,
                    check_size=abs(n[hold_s] - s.observed_cm3[hold_s]).sum()
                    / s.observed_cm3[hold_s].sum(),
                    check_lidar=np.sqrt(
                        np.mean(
                            (light[hold_l] - profile.observed_m2[hold_l]) ** 2
                        )
                    )
                    / profile.observed_m2[hold_l].mean(),
                )
            )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "comparison_metrics.csv", index=False)
    compare_water(
        inst,
        data,
        out,
        chosen,
        metrics,
        selected("joint_spectra.csv"),
        water_mass,
    )
    plot(inst, spec, lidar, out)
    plot_flows(checks, pd.read_csv(out / "counter_placement.csv"), out)


def compare_water(inst, data, out, chosen, metrics, first_fit, water_mass):
    """Isolate the water constraint at fixed flow and tail flexibility."""
    table = (
        metrics.pivot(index="case", columns="model", values="liquid_mg_m3")[
            ["earlier", "predicted"]
        ]
        .rename(columns={"predicted": "with_water_and_tail"})
        .loc[list(CASES)]
    )
    table["figure_1"] = (
        pd.read_csv(member(data, "observations/microphysics.csv"))
        .set_index("case")
        .liquid_water_mg_m3
    )
    for case, group in first_fit.groupby("case"):
        group = group.sort_values("diameter_um")
        np.testing.assert_allclose(group.diameter_um, inst.d)
        table.loc[case, "without_water_or_tail"] = (
            group.predicted_cm3 @ water_mass
        )

    # Repeat the selected calibration with exactly the same free parameters,
    # then evaluate at the reporting resolution with those parameters frozen.
    values = table.figure_1.to_numpy()
    _, params, _, _ = calibrate(inst, values, chosen, 32, 22, fit_water=False)
    control, _, local, _ = calibrate(
        inst, values, chosen, 48, 36, frozen=params
    )
    table["tail_without_water"] = local @ water_mass
    table.to_csv(out / "liquid_water_comparison.csv")
    final = metrics[metrics.model == "predicted"]
    scores = []
    for include, sizes, lidar, column in [
        (
            False,
            control["joint_check_size"],
            control["joint_check_lidar"],
            "tail_without_water",
        ),
        (
            True,
            np.sqrt(np.mean(final.check_size**2)),
            np.sqrt(np.mean(final.check_lidar**2)),
            "with_water_and_tail",
        ),
    ]:
        scores.append(
            dict(
                water_in_fit=include,
                relative_water_rms=np.sqrt(
                    np.mean((table[column] / table.figure_1 - 1) ** 2)
                ),
                reserved_size_error=sizes,
                reserved_lidar_error=lidar,
            )
        )
    pd.DataFrame(scores).to_csv(
        out / "water_constraint_scores.csv", index=False
    )


def plot(inst, spec, lidar, out):
    """Draw the paired instrument comparison and the selected flow section."""
    colors = dict(
        observed="#242c36",
        predicted="#006d77",
        earlier="#a16946",
        background_source="#74549c",
    )
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.1), layout="constrained")
    for i, case in enumerate(CASES):
        s, profile = spec[spec["case"] == case], lidar[lidar["case"] == case]
        ax, al = axes[:, i]
        for name, label, style in [
            ("observed", "Measured", "-"),
            ("earlier", "Two-layer seed growth", "--"),
            ("predicted", "Prescribed flow · fitted wet supply", "-"),
            (
                "background_source",
                "Prescribed flow · background wet supply",
                ":",
            ),
        ]:
            if name == "background_source" and case.endswith("B"):
                continue
            ax.plot(
                inst.d,
                s[name + "_cm3"] / np.diff(np.log10(inst.edges)),
                style,
                c=colors[name],
                lw=1.7,
                label=label,
            )
            if name == "observed":
                al.scatter(
                    profile.observed_m2 / 1000,
                    profile.height_m,
                    s=8,
                    facecolors="none",
                    edgecolors=colors[name],
                    linewidths=0.7,
                )
            else:
                al.plot(
                    profile[name + "_m2"] / 1000,
                    profile.height_m,
                    style,
                    c=colors[name],
                    lw=1.7,
                )
        ax.set(
            xscale="log",
            xlim=(0.583, 40.679),
            xlabel="Wet diameter (µm)",
            title=case.replace("-B", " background")
            .replace("-E", " entrained")
            .capitalize(),
            ylim=(0, None),
        )
        al.set(xlabel="Lidar return (10³ m²)", ylim=(0, 1), xlim=(0, None))
        ax.set_xticks(
            [1, 2, 5, 10, 20, 40], labels=["1", "2", "5", "10", "20", "40"]
        )
        for panel in [ax, al]:
            panel.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("dN/dlog₁₀D (cm⁻³)")
    axes[1, 0].set_ylabel("Height (m)")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside lower center", ncols=2, frameon=False
    )
    fig.savefig(out / "spectrum-lidar.png", dpi=165)
    plt.close(fig)


def plot_flows(checks, placement, out):
    """Show one entrained velocity field per family on a common speed scale."""
    families = [
        "inlet only",
        "single roll",
        "central updraft",
        "central downdraft",
    ]
    offset = 0.135
    # Represent each family by its lowest calibration score at this offset.
    scores = (
        placement.loc[placement.counter_x_m == offset]
        .sort_values("fit_score")
        .drop_duplicates("family")
        .set_index("family")
        .loc[families]
    )
    finalists = (
        checks.loc[checks.nz == 32]
        .set_index("idx")
        .loc[scores.idx]
        .set_index("family", drop=False)
        .loc[families]
    )
    grid = chamber_grid(60)
    x, _, z = grid.edges
    fields = []
    for row in finalists.to_dict("records"):
        replay = model(row).replay(
            60, 1.0, row["K"], temperature=293.15, pressure=101325.0, vapor=0.01
        )
        wind = replay.frames[0].speed.reshape(*grid.shape, 3)[:, 0]
        speed_cm_s = 100 * np.linalg.norm(wind, axis=-1)
        fields.append((wind, speed_cm_s))

    # A shared nonlinear scale shows the weak inlet flow alongside the rolls.
    norm = AsinhNorm(
        linear_width=0.05, vmin=0, vmax=max(s.max() for _, s in fields)
    )
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10.4, 6.6),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for ax, family, (wind, speed) in zip(
        axes.flat, families, fields, strict=True
    ):
        colors = ax.pcolormesh(
            x, z, speed.T, shading="flat", cmap="YlGnBu", norm=norm
        )
        ax.streamplot(
            (x[1:] + x[:-1]) / 2,
            (z[1:] + z[:-1]) / 2,
            wind[:, :, 0].T,
            wind[:, :, 2].T,
            color="#586270" if family == "inlet only" else "#f8f4de",
            density=0.65,
            linewidth=0.8,
            arrowsize=1.0,
        )
        ax.axvline(0, color="#d15726", ls="--", lw=1.4, label="Lidar beam")
        ax.scatter(
            offset,
            0.65,
            marker="D",
            s=32,
            c="white",
            edgecolors="#242c36",
            zorder=5,
            label="Counter at assumed 13.5 cm offset",
        )
        roll = 100 * finalists.loc[family, "speed"]
        label = {
            "inlet only": "Roof inlet only",
            "single roll": "Roof inlet + one roll",
            "central updraft": "Roof inlet + two rolls, center rises",
            "central downdraft": "Roof inlet + two rolls, center sinks",
        }[family]
        if roll:
            label += f" · {abs(roll):g} cm/s"
        ax.set(
            title=(
                f"{label}\n"
                f"Spectrum {scores.loc[family, 'reserved_size_error']:.1%}"
                f"   ·   Lidar {scores.loc[family, 'reserved_lidar_error']:.1%}"
                f"   ·   Water {scores.loc[family, 'water_error']:.1%}"
            ),
            aspect="equal",
            xlim=(-1, 1),
            ylim=(0, 1),
            xticks=[-1, -0.5, 0, 0.5, 1],
            yticks=[0, 0.5, 1],
        )
    for ax in axes[:, 0]:
        ax.set_ylabel("Height above floor (m)")
    for ax in axes[-1]:
        ax.set_xlabel("Distance from chamber axis (m)")
    fig.colorbar(
        colors,
        ax=axes,
        label="Air speed (cm/s)",
        shrink=0.84,
        ticks=[0, 0.03, 0.1, 0.3, 1, 3, 5],
        format="%g",
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncols=2,
        frameon=False,
        title=(
            "Errors across four clouds. Spectrum and lidar use reserved data. "
            "Water was fitted."
        ),
    )
    fig.savefig(out / "chamber-flow.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=WORK)
    parser.add_argument(
        "--replot",
        type=Path,
        metavar="ZIP",
        nargs="?",
        const=FIGURE_DATA,
        help="Render published figures directly from the figure data archive.",
    )
    args = parser.parse_args()
    if args.replot is None:
        summarize(args.data, args.out)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        plot(
            Instruments(args.data),
            pd.read_csv(member(args.replot, "comparison_spectra.csv")),
            pd.read_csv(member(args.replot, "comparison_lidar.csv")),
            args.out,
        )
        plot_flows(
            pd.read_csv(member(args.replot, "water_refinement.csv")),
            pd.read_csv(member(args.replot, "counter_placement.csv")),
            args.out,
        )
