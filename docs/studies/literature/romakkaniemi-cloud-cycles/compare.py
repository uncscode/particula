# %% [markdown]
# # How does the denominator change the count of reversals?
#
# Each row follows one simulated air parcel twice. The two runs start
# with identical particles. Only the second starts with nitric acid.
# Read both droplet concentrations and the total surviving particle
# concentrations at the fourth cloud top.

# %%
from pathlib import Path
from zipfile import ZipFile

import polars as pl


def read_pairs():
    """Find the bundled data in the checkout or extracted download."""
    relative = Path(
        "website/public/study-data/romakkaniemi-cloud-cycles/figure-data.zip"
    )
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for directory in (start, *start.parents):
            path = directory / relative
            if path.is_file():
                with ZipFile(path) as archive, archive.open("broad.csv") as f:
                    return pl.read_csv(f)
    raise FileNotFoundError("Extract the complete example download.")


# %% [markdown]
# First compare the counts per starting volume. Then divide each count
# by the surviving population in its own run. Both comparisons use
# the acid-free partner as the reference. Vary the minimum loss to see
# how small changes near zero affect the result.


# %%
def compare(pairs, percent):
    """Count paired declines exceeding the given percentage."""
    control = pairs["n4_0"]
    acid = pairs["n4_1"]
    threshold = 1 - percent / 100
    losses = acid < threshold * control
    fractions = acid / pairs["tot4_1"] < threshold * control / pairs["tot4_0"]
    print(f"Loss over {percent}% in {pairs.height} pairs")
    print(f"  Droplet concentration   {losses.sum()}")
    print(f"  Fraction of survivors   {fractions.sum()}")
    if losses.any():
        print(
            f"  Largest speed ratio for a count loss   {pairs['ratio'].filter(losses).max():.3f}"
        )


if __name__ == "__main__":
    sample = read_pairs()
    for minimum in (0, 3):
        compare(sample, minimum)

# %% [markdown]
# With the 3% rule the count falls in 66 pairs, while the fraction
# falls in 79. Collisions change how many particles remain available.
# A smaller fraction can therefore coexist with more droplets.
# Compare the same counts with collisions disabled to test whether
# the loss requires particle removal.
