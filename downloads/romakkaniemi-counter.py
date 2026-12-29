# %% [markdown]
# # What survives a common counter calibration?
#
# Start with the dry inlet diameter at which half the particles count as
# droplets. Romakkaniemi et al. measured this threshold at eight settings.
# Compare their evaporation model with those measurements before testing
# two simulated inlet paths.

# %%
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl


def load(name):
    """Read a table from a checkout or extracted example download."""
    path = Path("website/public/study-data/romakkaniemi-counter/counter.zip")
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for root in (start, *start.parents):
            if (root / path).is_file():
                with (
                    ZipFile(root / path) as archive,
                    archive.open(name) as file,
                ):
                    return pl.read_csv(file)
    raise FileNotFoundError("Extract the example bundle before running.")


observed = load("observations.csv")
error = observed["blue_log_nm"] - observed["observed_nm"]
print(f"Evaporation model minus measurement, mean {error.mean():+.2f} nm")

# %% [markdown]
# Each path receives the same offset from a frozen-mass run. Subtract it
# first, then compare 0.1 with 3 ppb of each gas. Each row represents a
# chosen parameter set at 0.404% water supersaturation.

# %%
pairs = load("pairs.csv")
for both, label in [(False, "Sample only"), (True, "Sample and sheath")]:
    rows = pairs.filter(both=both)
    offset = rows["common_offset_nm"]
    gap = (rows["trace_nm"] - offset) - (rows["dose_nm"] - offset)
    np.testing.assert_allclose(gap, rows["trace_nm"] - rows["dose_nm"])
    np.testing.assert_allclose(gap, rows["corrected_delta_nm"])
    print(
        f"{label}: median {gap.median():.2f} nm, "
        f"range {gap.min():.2f}–{gap.max():.2f} nm, "
        f"{(gap > 2).sum()} of {len(gap)} cases above 2 nm"
    )

# %% [markdown]
# Does requiring agreement with both published reference series change the
# conclusion? Calculate each case's error over all eight water settings.
# The observed and modeled shifts share the same fixed-mass baseline.

# %%
screen = load("screen.csv").join(
    observed, on="s_pct", how="left", validate="m:1"
)
estimate = pl.col("trace_nm") - pl.col("off_nm") + pl.col("red_log_nm")
scores = screen.group_by("id").agg(
    ((estimate - pl.col("blue_log_nm")) ** 2).mean().sqrt().alias("model"),
    ((estimate - pl.col("observed_nm")) ** 2).mean().sqrt().alias("measured"),
)
model = pl.col("model") <= 2
measured = pl.col("measured") <= 2
paired = pairs.filter(both=True).join(
    pairs.filter(both=False).select(
        "case", pl.col("corrected_delta_nm").alias("sample")
    ),
    on="case",
    validate="1:1",
)
np.testing.assert_array_equal(
    paired["case"].sort(), scores.filter(model | measured)["id"].sort()
)
for label, rule in [
    ("Either", model | measured),
    ("Measurements only", measured & ~model),
    ("Model only", model & ~measured),
    ("Both", model & measured),
]:
    subset = paired.filter(
        pl.col("case").is_in(scores.filter(rule)["id"].implode())
    )
    two = subset["corrected_delta_nm"]
    extra = two - subset["sample"]
    print(
        f"{label}: paired increase (nm) min {extra.min():.2f}, "
        f"median {extra.median():.2f}, max {extra.max():.2f}. "
        f"Two-stream gap above 2 nm in {(two > 2).sum()} of {len(two)}."
    )
