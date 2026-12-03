"""Plot absolute dispersion, pair separation and compact plume radius."""

import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    """Draw ensemble means with approximate 95% Monte Carlo error bars."""
    base = Path(__file__).parent
    data = json.loads((base / "capability-results.json").read_text())
    runs = data["horizontal"]["runs"]
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.65), sharex=True)
    series = (
        ("fine12800", "Fine-grid reference", "#172554", "-"),
        ("resolved", "Resolved wind only", "#64748b", "--"),
        ("independent", "Independent kicks", "#b45309", "-."),
        ("correlated", "Correlated motion", "#0f766e", ":"),
    )
    fields = (
        ("absolute_rms_m", "Displacement from mean wind"),
        ("pair_rms_m", "Separation of 2 m pairs"),
        ("plume_rms_radius_m", "Radius of a compact plume"),
    )
    for j, (ax, (key, title)) in enumerate(zip(axes, fields, strict=True)):
        for mode, label, color, style in series:
            rows = runs[mode]
            t = [int(k) for k in rows]
            ax.errorbar(
                t,
                [r[key] for r in rows.values()],
                yerr=[
                    1.96 * r["ensemble_standard_errors_m"][j]
                    for r in rows.values()
                ],
                ls=style,
                marker="o",
                ms=3,
                capsize=2,
                color=color,
                label=label,
            )
        ax.set(title=title, xlabel="Time (s)", xticks=[10, 120, 300])
        ax.set_ylim(bottom=-3)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Root mean square (m)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(base / "capability-dispersion.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
