# %% [markdown]
# # Which droplet losses would a screen discard?
#
# A screen sends a predicted decrease to a detailed parcel simulation.
# To see what it overlooks, start with every case where cloud condensation
# nuclei increased at 0.02% supersaturation. Compare each predicted change
# with the 513-class change in droplets wider than 2 µm at 100 m.
# All changes are treatment minus control in counts per cubic centimeter.

# %%
from pathlib import Path
from zipfile import ZipFile

import polars as pl


def cases():
    """Read the ordered design from a checkout or extracted example."""
    name = Path("website/public/study-data/silva-emulator/figure-data.zip")
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for folder in (start, *start.parents):
            if (folder / name).is_file():
                with (
                    ZipFile(folder / name) as archive,
                    archive.open("cases.csv") as stream,
                ):
                    data = pl.read_csv(stream)
                assert (
                    data.group_by("block", "dose", "speed", "center", "weight")
                    .len()["len"]
                    .max()
                    == 1
                )
                assert (
                    data["block"].to_list()
                    == ["onset"] * 660 + ["early"] * 23 + ["later"] * 284
                )
                return data
    raise FileNotFoundError("Extract the example download first.")


# %% [markdown]
# Keep the first 23 early-uptake cases in development. The next 284
# cases test the choice of 65 classes. Lower the loss threshold from
# 100 to 50 and then zero while holding the screening rule fixed.


# %%
def score(data):
    """Count exclusions and the number of detailed treatment runs requested."""
    for block, group in [
        ("At saturation", data[:660]),
        ("Development", data[:683]),
        ("Later", data[683:]),
    ]:
        for limit in (100, 50, 0):
            loss = (group["ccn"] > 0) & (group["reference"] < -limit)
            print(f"{block}, loss > {limit}/cm³ ({loss.sum()} cases)")
            for model in ("ordinary", "guided", "p65"):
                keep = group[model] < 0
                print(
                    f"  {model:8} missed {(loss & ~keep).sum():3}, recheck {keep.sum():3}"
                )


if __name__ == "__main__":
    data = cases()
    score(data)

# %% [markdown]
# Guided ridge misses six later decreases, all below 100 droplets/cm³.
# Did the model improve, or did the large losses change? Match the same
# nominal doses, speeds, priorities, and weights across uptake settings.
# Round only dose here to remove tiny inventory differences.


# %%
def match_settings(data):
    """Compare later cases with their saturation-onset counterparts."""
    keys = ["dose", "speed", "center", "weight"]
    tagged = data.with_columns(
        pl.col("dose").round(3),
        ((pl.col("ccn") > 0) & (pl.col("reference") < -100)).alias("large"),
    )
    pairs = tagged[:660].join(
        tagged[683:], on=keys, how="inner", validate="1:1", suffix="_later"
    )
    if len(pairs) != 284:
        raise ValueError("Incomplete design match")
    missed = pairs.filter(pl.col("large") & (pl.col("guided") >= 0))
    print(
        pairs.group_by("large", "large_later")
        .len()
        .sort("large", "large_later")
    )
    print(
        f"Missed at onset: {len(missed)}, still large: {missed['large_later'].sum()}"
    )


if __name__ == "__main__":
    match_settings(data)

# %% [markdown]
# Of 87 large losses at saturation in this subset, 58 stayed large.
# All six that guided ridge missed dropped out of the large-loss group.
# Now round the smaller parcel's predicted change to a tenth of a droplet
# per cm³ before deciding whether to run the detailed model.
# Keep the reference at full precision throughout.


# %%
def precision(data):
    """Compare strict decreases with a rule that also checks rounded ties."""
    for name, rows in [("Development", data[:683]), ("Later", data[683:])]:
        large = (rows["ccn"] > 0) & (rows["reference"] < -100)
        predicted = rows["p65"]
        rounded = predicted.round(1)
        for rule, keep in [
            ("Full precision", predicted < 0),
            ("Rounded", rounded < 0),
            ("Rounded including ties", rounded <= 0),
        ]:
            print(
                f"{name}, {rule}: recheck {keep.sum()}, "
                f"miss {(large & ~keep).sum()} large losses"
            )


if __name__ == "__main__":
    precision(data)

# %% [markdown]
# Discarding rounded ties misses two large losses in development and six
# in the later block. Checking ties recovers all eight. Compared with the
# original rule, this adds one later run. Test that tradeoff on independent
# populations before using a rounded prediction to skip a simulation.
