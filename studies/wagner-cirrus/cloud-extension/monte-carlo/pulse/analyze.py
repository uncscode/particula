# %% Score the optical crossover and check the independent endpoint.
# ruff: noqa: S101 -- these assertions check the scientific output.
"""Check size-resolved pulse budgets and plot paired light transmission."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CLOUD = HERE.parents[1]


def main():
    """Score the curves and reproduce the report figure."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "results")
    out = ap.parse_args().out
    frame = pd.read_csv(out / "series.csv")
    nominal = frame[(frame.dt_s == 0.5) & (frame.scenario != "cuda_literals")]
    p = nominal.pivot(
        index=["scenario", "time_s"],
        columns="coating",
        values=[
            "direct_fraction",
            "tau804",
            "IWC_mg_m3",
            "ice_L",
            "projected_area_m2_m3",
        ],
    )
    diffs = pd.DataFrame(
        {
            name: factor * (p[col]["dried"] - p[col]["compact"])
            for name, col, factor in [
                ("transmission_delta_pp", "direct_fraction", 100),
                ("tau_delta", "tau804", 1),
                ("IWC_delta_mg_m3", "IWC_mg_m3", 1),
                ("number_delta_L", "ice_L", 1),
                ("area_delta_m2_m3", "projected_area_m2_m3", 1),
            ]
        }
    )
    diffs.to_csv(out / "paired.csv", float_format="%.13g")
    summary = []
    for scen, f in diffs.groupby(level="scenario"):
        t = f.index.get_level_values("time_s").to_numpy()
        x = f.transmission_delta_pp.to_numpy()
        crossings = np.flatnonzero(x[:-1] * x[1:] < 0)
        first = int(t[crossings[0]]) if len(crossings) else None
        summary.append(
            dict(
                scenario=scen,
                start_delta_pp=x[0],
                final_delta_pp=x[-1],
                crossings_at_30s=len(crossings),
                first_change_bracket_s=(
                    [first, first + 30] if first is not None else []
                ),
                most_negative_pp=x.min(),
                most_positive_pp=x.max(),
            )
        )
    final = frame[frame.time_s == 1200]
    field = [
        ("ice_L", "ice_L"),
        ("IWC_mg_m3", "iwc_mg_m3"),
        ("Sice", "Sice"),
        ("T_K", "T_K"),
        ("area", "tau_area"),
    ]
    gpu = pd.read_csv(CLOUD / "results/states.csv").query(
        'case=="mass_57" and stage=="mixed" and bins==256'
    )
    f = final.query('dt_s==.5 and scenario=="cuda_literals"').copy()
    f["area"] = 2 * 500 * f.projected_area_m2_m3
    paired = f.merge(gpu, on="coating", suffixes=("_cpu", "_gpu"))
    gate = {}
    for cpu, gcol in field:
        left = paired[cpu + "_cpu" if cpu in gpu.columns else cpu]
        right = paired[gcol + "_gpu" if gcol in f.columns else gcol]
        err = abs(left - right).max()
        gate[cpu] = float(err)
        assert np.allclose(left, right, rtol=1e-6, atol=2e-9), (cpu, err)
    gpuopt = (
        pd.read_csv(CLOUD / "optics/results/properties.csv")
        .query('case=="mass_57" and stage=="mixed" and wave_um==.804')
        .set_index("coating")
    )
    err = abs(f.set_index("coating").tau804 - gpuopt.tau).max()
    assert err < 1e-8
    gate["tau804"] = float(err)
    ff = final[final.scenario != "cuda_literals"].pivot(
        index=["scenario", "coating"], columns="dt_s", values="direct_fraction"
    )
    xt = 100 * (ff[0.5] - ff[0.25]).unstack("coating")
    refmax = abs(xt.dried - xt.compact).max()
    groups = pd.read_csv(out / "size_groups.csv")
    for kind, col in [("instantaneous", "tau804"), ("initial_cohort", "ice_L")]:
        aggregate = (
            groups[groups.grouping == kind]
            .groupby(["scenario", "coating", "time_s"])[col]
            .sum()
        )
        reference = nominal.set_index(["scenario", "coating", "time_s"])[col]
        assert np.allclose(
            aggregate.sort_index(),
            reference.sort_index(),
            rtol=1e-9,
            atol=1e-12,
        )
    refined = frame.query("scenario=='dry' and dt_s==.25").pivot(
        index="time_s",
        columns="coating",
        values=["IWC_mg_m3", "projected_area_m2_m3", "direct_fraction"],
    )
    timing = {}
    for metric in ["IWC_mg_m3", "projected_area_m2_m3", "direct_fraction"]:
        x = refined[metric].dried - refined[metric].compact
        flips = np.flatnonzero(x.to_numpy()[:-1] * x.to_numpy()[1:] < 0)
        assert len(flips) == 1
        j = flips[0]
        timing[metric] = [int(x.index[j]), int(x.index[j + 1])]
        assert timing[metric][1] - timing[metric][0] == 2
    output = dict(
        paired=summary,
        refined_dry_crossing_brackets_s=timing,
        matched_gpu_max_abs=gate,
        max_paired_endpoint_timestep_shift_pp=float(refmax),
        max_conservation_error_kg_kg=float(
            pd.read_csv(out / "closure.csv").max_mass_error_kg_kg.max()
        ),
    )
    (out / "checks.json").write_text(json.dumps(output, indent=2) + "\n")
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.6), constrained_layout=True)
    color = {
        "dry": "#126280",
        "saturated": "#6f527a",
        "no_settling": "#c37716",
        "intermittent": "#49905b",
    }
    label = {
        "dry": "Dry, steady",
        "saturated": "Ice-saturated inflow",
        "no_settling": "Dry, no settling",
        "intermittent": "Dry, pulsed",
    }
    for scenario in ["dry", "no_settling", "intermittent", "saturated"]:
        cs = diffs.loc[scenario]
        axs[0].plot(
            cs.index / 60,
            cs.transmission_delta_pp,
            label=label[scenario],
            color=color[scenario],
            lw=2,
        )
    axs[0].axhline(0, color=".35", lw=0.8)
    axs[0].set(
        xlabel="Time in cloud edge (min)",
        ylabel="Transmission difference (pp)",
        title="Freeze-dried minus re-compacted",
    )
    axs[0].legend(fontsize=8, frameon=False)
    for coating, col in [("dried", "#126280"), ("compact", "#ae4f30")]:
        f = nominal[(nominal.coating == coating) & (nominal.scenario == "dry")]
        axs[1].semilogy(
            f.time_s / 60,
            f.tau804,
            color=col,
            lw=2,
            label="Freeze-dried" if coating == "dried" else "Re-compacted",
        )
    axs[1].set(
        xlabel="Time in cloud edge (min)",
        ylabel="804 nm optical depth",
        title="Steady dry-air replacement",
    )
    axs[1].legend(frameon=False, fontsize=8)
    for ax in axs:
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "pulse.png", dpi=160, metadata={"Software": "Matplotlib"})
    plt.close(fig)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
