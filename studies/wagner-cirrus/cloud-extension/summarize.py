"""Verify cloud outputs and draw the two matched-mass edge trajectories."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
out = root / "results"
s = pd.read_csv(out / "states.csv")
fine = s[s.bins == 256]
h = pd.read_csv(out / "history.csv.gz")
spectra = pd.read_csv(out / "spectra.csv")
kin = pd.read_csv(out / "exposure.csv")
old = kin[kin.model == "threshold"].merge(
    fine[fine.case.isin(["inherited", "reference"])],
    on=["coating", "stage", "old_L"],
    suffixes=("_cpu", "_gpu"),
)
assert len(old) == 8
cpu_delta = np.max(abs(old.tau_area_cpu - old.tau_area_gpu))
assert cpu_delta < 0.00001
assert fine.budget_error_kg_kg.abs().max() < 1e-11
for (case, stage, coating), g in spectra.groupby(["case", "stage", "coating"]):
    tau = np.sum(1e6 * np.pi * g.number_L * (g.radius_um * 1e-6) ** 2)
    actual = fine[
        (fine.case == case) & (fine.stage == stage) & (fine.coating == coating)
    ].iloc[0]
    assert np.isclose(tau, actual.tau_area, rtol=1e-7, atol=1e-13)
scan = fine[fine.case.str.startswith("edge_scan")]
inits = scan[scan.stage == "peak"].pivot(
    index=["equal_iwc", "entrained", "coating"],
    columns="edge_settling",
    values="tau_area",
)
assert np.allclose(inits[0], inits[1], rtol=0, atol=1e-12)
curve = scan[scan.stage == "mixed"].pivot(
    index=["equal_iwc", "entrained", "edge_settling"],
    columns="coating",
    values="tau_area",
)
curve["dried_minus_compact"] = curve.dried - curve.compact
curve.to_csv(out / "equal-mass-grid.csv")
fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.25), layout="constrained")
for ax, case, title in zip(
    axes,
    ["reference", "mass_57"],
    ["Free growth during ascent", "Equal initial ice mass, drier edge"],
):
    for coat, label, color in [
        ("dried", "Freeze-dried", "#17627c"),
        ("compact", "Re-compacted", "#a34c28"),
    ]:
        sub = h[(h.case == case) & (h.coating == coat)].iloc[39:]
        ax.plot(
            sub.mix_seconds / 60, sub.tau_area, color=color, label=label, lw=2.8
        )
    ax.set(
        yscale="log",
        xlabel="Time since dry mixing began (minutes)",
        title=title,
        ylim=(1e-5, 0.04),
        xlim=(0, 20),
    )
    ax.grid(axis="y", which="major", alpha=0.25)
    ax.spines[["right", "top"]].set_visible(False)
axes[0].set_ylabel("500 m optical depth from projected ice area")
axes[0].legend(loc="lower right", frameon=False)
axes[1].axvline(18, lw=1, color="#555555", ls=":")
axes[1].annotate(
    "Ordering reverses",
    xy=(18, 0.00024),
    xytext=(5, 0.000065),
    arrowprops=dict(arrowstyle="->", color="#555555"),
    fontsize=9,
)
fig.savefig(out / "cloud-edge.png", dpi=175)
refine = s.pivot(
    index=["case", "coating", "stage"], columns="bins", values="tau_area"
)
compare = refine.loc[
    ["reference", "fixed_mass", "inherited", "mass_57", "mass_59", "sweep_38"]
]
summary = dict(
    water_budget_max_kg_kg=float(s.budget_error_kg_kg.abs().max()),
    independent_threshold_max_tau_difference=float(cpu_delta),
    refinement_max_abs_tau_128_to_256=float(
        (refine[128] - refine[256]).abs().max()
    ),
    focal_refinement_max_abs_tau_128_to_256=float(
        (compare[128] - compare[256]).abs().max()
    ),
    geometric_crossovers_edge_settling_on=int(
        (curve.xs(1, level="edge_settling").dried_minus_compact < 0).sum()
    ),
    geometric_crossovers_edge_settling_off=int(
        (curve.xs(0, level="edge_settling").dried_minus_compact < 0).sum()
    ),
    kinetic_trajectories=int(len(kin[kin.model == "kinetic"]) // 2),
    independent_threshold_trajectories=int(len(old) // 2),
)
(out / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")
print(summary)
