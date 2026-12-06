"""Plot the two inferred size populations, angular response and measured CAS channels."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
optics = root / "pulse/optics"
sizes = pd.read_csv(optics / "matched-figure-data.csv")
curve = pd.read_csv(optics / "scattering-figure.csv")
cuts = pd.read_csv(optics / "thresholds.csv")
threshold = cuts.query("calibration == 'water' and edge_um == 2").signal_um2.item()
hits = pd.read_csv(optics / "crossings.csv").query("calibration == 'water' and label_um == 2")
hist = pd.read_csv(optics / "refined-channels.csv").query("criterion == 'equal native channels'")
masses = pd.read_csv(optics / "refined-profiles.csv").query("criterion == 'equal native channels'").set_index("extremum")
fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.0), layout="constrained")
for name, color, style in [("low", "#087e83", "-"), ("high", "#9e4c15", "--")]:
    shape = sizes[sizes.mass_bound == name]
    channels = hist[hist.extremum == name]
    edges = np.r_[channels.lower_um, channels.upper_um.iloc[-1]]
    label = f"{masses.loc[name, 'mass_kg_per_kg']:.2f} kg ice"
    axes[0].stairs(shape.broad_count_fraction, np.r_[shape.left_um, shape.right_um.iloc[-1]],
                   label=label, color=color, linestyle=style, lw=2)
    if name == "low":
        axes[2].stairs(channels.target_empirical, edges, label="Flight measurement",
                       color="#262c35", lw=4, alpha=.48)
    axes[2].stairs(channels.refined, edges, label=label, color=color, linestyle=style, lw=1.7)
axes[1].plot(curve.diameter_um, curve.ice_collected_um2, color="#254b62", lw=2)
axes[1].axhline(threshold, color="#97583b", ls="--", label="Modeled 2 µm cut")
axes[1].scatter(hits.physical_crossing_um, np.full(len(hits), threshold), color="#97583b", zorder=3)
axes[0].set(xlabel="Physical ice diameter (µm)", ylabel="Share per 0.05 µm interval")
axes[1].set(xlabel="Physical ice diameter (µm)", ylabel="Collected scattering area (µm²)", xlim=(1, 3.4))
axes[2].set(xlabel="Reported channel diameter (µm)", ylabel="Share per reported channel", xscale="log", xlim=(.49, 50))
axes[2].set_xticks([.5, 1, 2, 5, 10, 20, 50], [".5", "1", "2", "5", "10", "20", "50"])
for ax, title in zip(axes, ["Crystals in the broad channel", "Light reaching the detector", "What the chase aircraft reports"]):
    ax.set_title(title, fontsize=12, loc="left", weight="bold", pad=10)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.16)
    ax.legend(frameon=False,fontsize=9,loc="upper left" if ax is axes[1] else "upper right")
for ax in (axes[0],axes[2]):
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.set_ylim(bottom=-.015)
fig.savefig(root / "matched-optical-populations.png", dpi=200)
