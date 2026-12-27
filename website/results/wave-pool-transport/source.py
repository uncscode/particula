# %% [markdown]
# # Does the airborne magnesium share change as spray settles?
#
# Follow two mixtures of sea spray for 10 km downwind.
# Both fit the wave-pool measurements at 153.7 cm in the first plume
# setting with constant mixing.
# In the first mixture, all sizes contain the same fraction of magnesium.
# A residual on the collectors accounts for the excess in the deposit.
# In the second, a band of faster-falling drops carries extra magnesium.
#
# Read the occupied size bins from `example.csv` in the figure archive.
# Each bin gives the airborne solids concentration, magnesium mass
# fraction, and effective settling speed.
# Splash and the collector residual stay at the pool.

# %%
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl


def archive_path():
    """Find the data in the checkout or the extracted example."""
    starts = [Path.cwd()]
    if "__file__" in globals():
        starts.append(Path(__file__).resolve().parent)
    for start in starts:
        for parent in (start, *start.parents):
            for folder in ("website/public/study-data/wave-pool", "."):
                path = parent / folder / "figure-data.zip"
                if path.is_file():
                    return path
    raise FileNotFoundError("Extract the example with figure-data.zip.")


with ZipFile(archive_path()) as archive, archive.open("example.csv") as stream:
    bins = pl.read_csv(stream)

# %% [markdown]
# At 5 m/s, the spray travels 10 km in 2,000 s.
# In a well-mixed layer, the fractional loss rate for each size is its
# settling speed divided by the layer depth.
# Apply the same survival fraction to the solids and magnesium in each bin.
# Compare the loss of magnesium in µg/m³ with the relative change in
# its share of the remaining solids.

# %%
depth_m = 50
travel_s = 10_000 / 5
for model in ("residual", "interval"):
    sizes = bins.filter(pl.col("model") == model).sort("radius_um")
    salt = sizes["tds_ug_m3"].to_numpy()
    fraction = sizes["mg_fraction"].to_numpy()
    speed = sizes["speed_m_s"].to_numpy()
    remaining = salt * np.exp(-speed * travel_s / depth_m)
    initial = (salt @ fraction) / salt.sum()
    final = (remaining @ fraction) / remaining.sum()
    loss = (salt - remaining) @ fraction
    print(
        f"{model}: Mg loss {loss:.3f} µg/m³, "
        f"relative change in share {100 * (final / initial - 1):.2f}%"
    )

# %% [markdown]
# Both mixtures lose magnesium.
# With uniform composition, magnesium and total solids fall by the same
# proportion, so the magnesium share stays constant.
# With enriched drops, the share falls by 3.08% in this 50 m layer.
# Try depths of 10 and 200 m and compare the changes with the
# [study medians across 192 cases](index.md).
# Size-separated filters could test which mixture better describes the
# spray leaving the pool.
