# %% [markdown]
# # Compare ice production from two fits to the same filter
#
# Both fits pass through seven freezing measurements. Does either fit
# consistently predict more primary ice? Use the saved cloud simulations
# to compare two July soundings at 0.8 m/s with prior wetting.

# %%
from pathlib import Path
from zipfile import ZipFile

import polars as pl


def archive_path():
    """Locate the archive in the download or a Particula checkout."""
    relative = Path("website/public/study-data/svalbard-inp/figure-data.zip")
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for parent in (start, *start.parents):
            for name in (relative, Path("figure-data.zip")):
                if (parent / name).is_file():
                    return parent / name
    raise FileNotFoundError("Extract the example with its figure archive.")


with ZipFile(archive_path()) as tables:
    with tables.open("mixed.csv") as stream:
        runs = pl.read_csv(stream)
    with tables.open("curves.csv") as stream:
        curves = pl.read_csv(stream)

# %% [markdown]
# Check the fits every 2.5 °C. The archive records a value every 0.01 °C,
# so every 250th row corresponds to one reconstructed measurement.

# %%
anchors = curves.gather_every(250)
assert anchors.height == 7
for column in ("mixed_log", "direct_linear", "mixed_linear"):
    assert (anchors[column] - anchors["direct_log"]).abs().max() < 1e-10
print("All four curves agree at seven temperatures.")

# %% [markdown]
# Subtract the direct fit from the mixed fit. Multiply by 1,000 to report
# first freezing events per 1,000 standard litres of air. The errors
# describe sampling across simulation blocks.

# %%
selected = runs.filter(w=0.8, history=True, q=0.14)
for day in (15, 16):
    for law in ("log", "linear"):
        row = selected.filter(day=day, law=law).row(0, named=True)
        change = 1000 * (row["freeze_mix"] - row["freeze"])
        error = 1000 * row["freeze_se"]
        print(f"{day} July  {law:6}  {change:+.2f} ± {error:.2f}")

# %% [markdown]
# The mixed fit produces fewer crystals for both rules on 15 July.
# Only the 16 July layer gives opposite signs. Change the ascent speed
# to 0.2 m/s or set history to False to try first wetting at entry.
