"""Extract chemistry inventories and render CASS exchange examples."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
BLUE, GREEN = "#174d70", "#007367"


def chemistry_values(root):
    """Extract domain B inventories and the first host-transported pulse."""
    frames = sorted((root / "state-chem").glob("split-*.npz"))
    if len(frames) != 6:
        raise ValueError("expected six chemistry callbacks")
    rows = []
    uptake = 0.0
    for i, path in enumerate(frames):
        with np.load(path) as f:
            uptake += float(f["gain"].sum())
            aerosol = float(f["count"] @ f["mass"])
            if i == 0:
                seed = aerosol
            np.testing.assert_allclose(
                aerosol - seed, uptake, atol=1e-11, rtol=0
            )
            rows.append(
                [i * float(f["dt"]), float(f["b_out"].sum()), aerosol - seed]
            )
    first, second = sorted((root / "state-prescribed").glob("split-*.npz"))[:2]
    with np.load(first) as release, np.load(second) as received:
        x, y, _ = release["cell"].tolist()
        inventory = (received["b_in"] * received["air"]).sum(axis=-1)
        fraction = inventory / inventory.sum()
    verified = json.loads((HERE / "wet-results.json").read_text())
    expected = verified["prescribed"][1]["gas_pulse_fraction_in_other_columns"]
    np.testing.assert_allclose(1 - fraction[x, y], expected, atol=1e-14)
    return dict(
        columns=["seconds_since_release", "gaseous_B_kg", "condensed_B_kg"],
        chemistry=rows,
        source_xy=[x, y],
        pulse_fraction_yx=fraction.T.tolist(),
    )


def chemistry_figure(data):
    """Plot gas formation, particle gain and native transport controls."""
    t, gas, solid = np.array(data["chemistry"]).T
    fig, axes = plt.subplots(1, 3, figsize=(9.3, 3.15), layout="constrained")
    for ax, ys, title, unit, color in zip(
        axes[:2],
        [gas, solid],
        ["B in host gas", "B on particles"],
        ["Domain mass (kg)", "Domain gain (kg)"],
        [BLUE, GREEN],
        strict=True,
    ):
        ax.plot(t, ys, "o-", color=color, ms=4)
        ax.set(
            title=title,
            ylabel=unit,
            xlabel="Seconds since release",
            ylim=(0, None),
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    ax = axes[2]
    values = np.array(data["pulse_fraction_yx"]) * 100
    im = ax.imshow(
        values,
        origin="lower",
        extent=[0, 50, 0, 50],
        norm=PowerNorm(0.5, vmin=0, vmax=55),
        cmap="Blues",
        interpolation="nearest",
    )
    x, y = data["source_xy"]
    ax.add_patch(
        Rectangle((x * 5, y * 5), 5, 5, fill=False, edgecolor="#c74819", lw=1.8)
    )
    ax.set(title="B pulse after 100 s", xlabel="East (km)", ylabel="North (km)")
    bar = fig.colorbar(im, ax=ax, shrink=0.8, ticks=[0, 5, 20, 50])
    bar.set_label("Pulse in column (%)", fontsize=8)
    for ax in axes:
        ax.title.set_fontsize(11)
        ax.tick_params(labelsize=8)
    fig.savefig(HERE / "chemistry-exchange.png", dpi=190)
    plt.close(fig)


def water_figure():
    """Plot the prescribed uptake, carried liquid and local latent heat."""
    steps = json.loads((HERE / "wet-results.json").read_text())["prescribed"]
    x = np.arange(len(steps))
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3), layout="constrained")
    for col, color, offset, label in (
        (4, BLUE, -0.18, "West column"),
        (5, GREEN, 0.18, "East column"),
    ):
        liquid = [s["liquid_kg"] if s["cell"][0] == col else 0.0 for s in steps]
        heat = [
            s["transfer_kg"] * 2.501 if s["cell"][0] == col else 0.0
            for s in steps
        ]
        for ax, val in zip(axes, (liquid, heat), strict=True):
            ax.bar(x + offset, val, width=0.34, color=color, label=label)
    axes[0].set(
        title="Liquid carried by particles", ylabel="Represented water (kg)"
    )
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set(
        title="Heat delivered to the air", ylabel="Signed latent heat (MJ)"
    )
    for ax in axes:
        ax.axhline(0, color="#424d52", lw=0.7)
        ax.set_xticks(
            x, ["Release", "Condense", "Cross", "Evaporate", "End"], fontsize=8
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.savefig(HERE / "water-transfer.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case-root",
        type=Path,
        help="refresh the compact gas series and pulse map",
    )
    args = parser.parse_args()
    path = HERE / "chemistry-example.json"
    if args.case_root:
        path.write_text(
            json.dumps(
                chemistry_values(args.case_root), indent=2, allow_nan=False
            )
            + "\n"
        )
    chemistry_figure(json.loads(path.read_text()))
    water_figure()
