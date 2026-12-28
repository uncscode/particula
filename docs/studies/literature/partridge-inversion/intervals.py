# %% [markdown]
# # How often does the droplet interval contain the answer?
#
# A simulation gives us something a field inversion rarely has. We know
# the change in droplet count for every hidden salt allocation. Count
# droplets wider than 2 µm after rising 100 m at 1 m/s, then subtract
# the count when salt follows dry particle volume. In each of 192
# cases, compare the change with the limits assigned by a model
# that assumes salt varies smoothly with dry size.

# %%
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import polars as pl


def read_intervals():
    """Read the extracted example or the repository's study archive."""
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for parent in (start, *start.parents):
            for relative in (
                "figure-data.zip",
                "website/public/study-data/partridge-inversion/figure-data.zip",
            ):
                path = parent / relative
                if path.is_file():
                    with ZipFile(path) as archive:
                        with archive.open("intervals.csv") as stream:
                            return pl.read_csv(stream)
    raise FileNotFoundError("Extract the example with its figure-data.zip")


smooth = read_intervals().filter(model="smooth").sort("case")

# %% [markdown]
# Count a success when the simulated change falls between the 5th and
# 95th percentiles, including both endpoints. Keep the original precision.
# The bulk readings are the fraction of available nitrate retained and the count of cloud condensation
# nuclei at 0.10% supersaturation. The extra reading is the fraction of
# nitrate below 145 nm dry diameter.

# %%
covered = pl.col("delta").is_between(pl.col("lo"), pl.col("hi"))
for channel in ("bulk", "size"):
    rows = smooth.filter(channel=channel)
    assert rows["case"].to_list() == list(range(192))
    hits = rows.filter(covered).height
    width = (rows["hi"] - rows["lo"]).mean()
    print(f"{channel}: {hits}/192 covered, mean width {width:.1f} cm⁻³")

# %% [markdown]
# Sort cases by the magnitude of the true change to see where intervals
# fail. Each bar covers 48 cases. When a case falls on a boundary between
# groups, use its original case number to break ties.

# %%
fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
for offset, channel, label, color in (
    (-0.18, "bulk", "Bulk", "#246967"),
    (0.18, "size", "With nitrate share", "#b65330"),
):
    ordered = smooth.filter(channel=channel).sort(pl.col("delta").abs(), "case")
    rates = [
        100 * ordered[i : i + 48].filter(covered).height / 48
        for i in range(0, 192, 48)
    ]
    ax.bar(
        [x + offset for x in range(4)], rates, 0.35, label=label, color=color
    )
ax.axhline(90, ls=":", color="black")
ax.set_xticks(range(4), ["Smallest", "2nd", "3rd", "Largest"])
ax.set(
    xlabel="Absolute droplet change by quarter",
    ylabel="Cases covered (%)",
    ylim=(0, 105),
)
ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
plt.show()

# %% [markdown]
# The dotted line marks nominal coverage over the whole population.
# Adding the share reduced coverage in every group. Among the 48 smallest
# changes, coverage fell from 48 to 25 cases. Among the 48 largest, it fell
# from 12 to 4. To repeat the comparison with shifts allowed, change
# the model filter from “smooth” to “wide” and keep both channels.
