# %% [markdown]
# # Can one nucleus per droplet explain the Helmos activation midpoint?
#
# The summit inlet can miss droplets and their nuclei. Could one nucleus
# per drop bring the activation midpoint down to the modeled cloud peak?
# Assume every missing nucleus activates by the peak supersaturation
# predicted with aerosol from the lower station.
# Read the six windows from the figure archive in UTC order.

# %%
from pathlib import Path
from zipfile import ZipFile

import polars as pl


def archive_path():
    """Find the figure tables in either the example ZIP or the checkout."""
    relative = Path(
        "website/public/study-data/helmos-activation/figure-data.zip"
    )
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for parent in (start, *start.parents):
            for name in (relative, Path("figure-data.zip")):
                if (parent / name).is_file():
                    return parent / name
    raise FileNotFoundError("Extract the example with its figure archive.")


with ZipFile(archive_path()) as tables, tables.open("bounds.csv") as stream:
    windows = pl.read_csv(stream, try_parse_dates=True)

# %% [markdown]
# At the modeled peak, the fitted counter response is **count** and its
# upper limit is **plateau**. Let **D** be the probe estimate of droplets
# per cm³. Restoring one nucleus per drop adds D to both counts.
# To reach half activation, twice the restored active count must equal
# the restored total. Subtract twice the restored active count from the
# restored total to find the shortfall in nuclei per cm³.

# %%
assert windows.height == windows["time"].n_unique() == 6
for row in windows.sort("time").iter_rows(named=True):
    active, total, drops = row["count"], row["plateau"], row["D"]
    fraction = (active + drops) / (total + drops)
    shortage = total - 2 * active - drops
    assert abs(shortage - row["short"]) < 1e-9
    print(
        f"{row['time']:%d %b %H:%M} UTC   {fraction:.1%}   {shortage:.2f}/cm³ short"
    )

# %% [markdown]
# All six fractions fall below half. At 05:29 UTC on 22 November the
# fraction reaches 35.5%. How much does extrapolation matter? Replace
# the plateau with **top**, the fitted count at the highest setting (1%),
# and compare both denominators at the reported concentrations.

# %%
for field in ("plateau", "top"):
    needed = windows[field] - 2 * windows["count"]
    print(f"{field}: {(needed > windows['D']).sum()} of 6 windows short")

# %% [markdown]
# Both choices leave all six windows short at the reported concentrations.
# The final setting marks the end of the scan. The fitted plateau estimates
# the total count at high supersaturation. Neither measures the cloud peak.
# To test a different air volume, multiply both counter values by the same
# factor before adding the retrieved drops.
