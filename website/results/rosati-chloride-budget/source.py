# %% [markdown]
# # Check the chloride budget at fixed sodium
#
# How much of the water uptake change could the published OH reaction
# explain if bicarbonate replaced chloride? Track the sodium in particles
# that pass each dry size selector at the end of the experiment. Give the
# reaction three hours at one million OH radicals per cubic centimetre and
# let all the molecular chlorine escape. These are conditional calculations.

# %%
from pathlib import Path
from zipfile import ZipFile

import polars as pl


def archive_path():
    """Find the figure tables in the source download or repository."""
    relative = Path("website/public/study-data/rosati-salt/figure-data.zip")
    for start in (Path(__file__).resolve().parent, Path.cwd()):
        for parent in (start, *start.parents):
            for name in (relative, Path("figure-data.zip")):
                if (parent / name).is_file():
                    return parent / name
    raise FileNotFoundError("Extract the example with its figure tables.")


with ZipFile(archive_path()) as archive:
    with archive.open("chlorine/endpoint/parents.csv") as table:
        parents = pl.read_csv(table)

# %% [markdown]
# Use the dry volume fitted to activation and assume saturation during
# the obscured early interval. Subtract the fraction replaced before
# lamp onset from the final fraction. Compare this additional loss with
# the surface reaction at its recommended rate and at a tenth and ten times that rate.

# %%
cases = parents.filter(mode="porous", fill=1, law="evaluated").sort(
    "d", "factor"
)
print("Chlorides per 100 sodium ions after lamp onset")
for row in cases.iter_rows(named=True):
    required = 100 * (row["goal"] - row["q0"])
    supplied = 100 * row["delivered"]
    print(
        f"{row['d']:3d} nm  rate ×{row['factor']:3g}  "
        f"required {required:.2f}  supplied {supplied:.3f}  "
        f"share {100 * supplied / required:.2f}%"
    )

# %% [markdown]
# At the recommended rate, less than 1% of the required chloride loss
# occurs at either size. The measured growth alone cannot establish how
# much chloride left the particles.
