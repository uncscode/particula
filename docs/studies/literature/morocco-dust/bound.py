# %% [markdown]
# # How many drops could the largest dust grains freeze?
#
# Suppose the grains carrying 17% of the dust surface also supplied 17%
# of the primary ice. Would there be enough grains to freeze that many
# separate drops? Use the cold endpoints of AIDA runs 5 and 16.
# The input table pairs the published site density with the initial
# surface area and the large-grain share read from Figure 13e.

# %%
from math import pi
from pathlib import Path
from zipfile import ZipFile

import polars as pl


def archive_path():
    """Locate the chamber inputs in the download or the checkout."""
    relative = Path("website/public/study-data/morocco-dust/source-data.zip")
    starts = [Path.cwd()]
    if "__file__" in globals():
        starts.append(Path(__file__).resolve().parent)
    for start in starts:
        for parent in (start, *start.parents):
            for name in (relative, Path("source-data.zip")):
                if (parent / name).is_file():
                    return parent / name
    raise FileNotFoundError("Extract the example with source-data.zip.")


with ZipFile(archive_path()) as archive, archive.open("chamber.csv") as stream:
    chamber = pl.read_csv(stream)

# %% [markdown]
# A sphere has the smallest surface for its volume. A grain with the
# volume of a 10 µm sphere therefore needs at least π × 10² µm².
# Divide the class area per cm³ by that minimum. To infer the ice count,
# convert the total surface from µm² to m² before multiplying by the
# published site density per m².

# %%
for row in chamber.iter_rows(named=True):
    area = row["area_um2_cm3"]
    ice = row["ns_m2inv"] * area * 1e-12
    grains = row["bar"] * area / (pi * 10**2)
    proportional = row["bar"] * ice
    print(
        f"Run {row['run']} at {row['K']:.2f} K, per cm³\n"
        f"  {ice:.3f} inferred ice particles\n"
        f"  {grains:.3f} large grains at most\n"
        f"  {proportional:.3f} frozen drops if ice scales with area\n"
        f"  {proportional / grains:.2f} drops required per large grain"
    )

# %% [markdown]
# In run 16 the proportional allocation needs 3.76 frozen drops per
# grain, even at the largest possible grain count. An intact grain
# can initiate only one primary event. Try the lower end of the plotted
# uncertainty range by replacing the central ice count with 2.67 per cm³.

# %%
sample = chamber.filter(pl.col("run") == 16).row(0, named=True)
maximum = sample["bar"] * sample["area_um2_cm3"] / (pi * 10**2)
for total in (sample["ns_m2inv"] * sample["area_um2_cm3"] * 1e-12, 2.67):
    print(
        f"At {total:.2f} ice particles/cm³ the ceiling is {maximum / total:.1%}."
    )

# %% [markdown]
# The ceiling rises from about 4.5% to 15.1% as the inferred count
# falls. Both use the same area reading. Neither calculation tells us
# which grains actually entered a drop.
