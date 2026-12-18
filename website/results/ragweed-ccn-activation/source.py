# %% [markdown]
# # Count the droplets added by ragweed fragments
#
# How many extra droplets remain after growing fragments compete with
# background particles for water? Compare two populations with identical
# dry sizes and bulk water uptake using the saved Particula results.

# %%
from pathlib import Path
from zipfile import ZipFile

import polars as pl


def archive_path():
    """Find the figure archive alongside the download or in the checkout."""
    relative = Path("website/public/study-data/ragweed-ccn/figure-data.zip")
    for start in (Path(__file__).resolve().parent, Path.cwd()):
        for parent in (start, *start.parents):
            for name in (relative, Path("figure-data.zip")):
                if (parent / name).is_file():
                    return parent / name
    raise FileNotFoundError("Extract the example with its figure archive.")


with ZipFile(archive_path()) as tables:
    with tables.open("native.csv") as stream:
        steady = pl.read_csv(stream).filter(pl.col("level") == 6)
    with tables.open("checks.csv") as stream:
        varied = pl.read_csv(stream).filter(pl.col("path") != "pause")

# %% [markdown]
# Each clean parcel rises 100 m in 250 seconds. We count droplets with
# wet radii of at least 2 µm per cubic centimetre of final air. Start
# with steady ascent at 0.4 m/s. The control has no pollen fragments.
# Each remaining run receives the modeled fragments of 100 grains/m³.

# %%
control = steady.filter(pl.col("tag") == -1)["background"].item()
print(f"Control: {control:.2f} droplets/cm³")
for tag, label in [(1024, "A"), (1025, "B")]:
    row = steady.filter(pl.col("tag") == tag).row(0, named=True)
    displaced = control - row["background"]
    gain = row["frag"] - displaced
    print(
        f"{label}: {row['frag']:.2f} on fragments − {displaced:.2f} displaced"
        f" = {gain:.2f} extra droplets/cm³ ({100 * gain / control:.2f}%)"
    )

# %% [markdown]
# Only B clears the chosen 5% line. Does that conclusion survive a
# change in timing? Try 0.8 m/s for the first or last third of the time
# and 0.2 m/s otherwise. Each motion has its own control.

# %%
for row in varied.iter_rows(named=True):
    added = row["c_bg"] + row["c_frag"] - row["b_N"]
    print(
        f"Fastest {row['path']}, {row['label']}: "
        f"{added:.2f} extra droplets/cm³ "
        f"({100 * added / row['b_N']:.2f}%)"
    )

# %% [markdown]
# Both populations cross 5% when the fastest ascent comes first. Both
# fall short when it comes last. This comparison assumes the reported
# chamber yield reaches the parcel. The chamber study did not measure
# this delivered dose or the resulting cloud droplet count.
