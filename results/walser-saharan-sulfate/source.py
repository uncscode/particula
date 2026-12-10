# %% [markdown]
# # Check the sulfate inventory and the size-specific source test
#
# How can a size band carrying little sulfate account for so many cloud
# condensation nuclei? Use the archived Barbados reconstruction to compare the
# share of sulfate mass and active particles, then check the Monte Carlo
# decision against the held-out null and alternative campaigns.
# [Read the literature analysis](index.md).

# %%
import csv
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile


def locate_archive():
    """Locate the compact study tables beside the download or in a checkout."""
    relative = Path(
        "website/public/study-data/walser-saharan-sulfate/analysis.zip"
    )
    for start in (
        Path.cwd(),
        Path(globals().get("__file__", ".")).resolve().parent,
    ):
        for parent in (start, *start.parents):
            for path in (parent / "analysis.zip", parent / relative):
                if path.is_file():
                    return path
    raise FileNotFoundError("Place analysis.zip beside the downloaded example.")


def records(name):
    """Read a named UTF-8 CSV table in the compact study archive."""
    with ZipFile(locate_archive()) as bundle, bundle.open(name) as stream:
        return list(csv.DictReader(TextIOWrapper(stream, encoding="utf-8")))


# %% [markdown]
# ## Compare mass and number in the original 75–100 nm band
#
# Use the nominal 3,200-cell-per-decade reconstruction for the 10 July
# interval. Divide the number of activating grains in the band by the number
# activating across the full size spectrum at 0.2% supersaturation.

# %%
band = next(
    r
    for r in records("bounds/local.csv")
    if r["model"] == "central" and (r["lo"], r["hi"]) == ("75", "100")
)
cases = {
    r["policy"]: r
    for r in records("optics/removal.csv")
    if float(r["margin"]) == 1
}
initial = float(cases["large2"]["initial"])
print(f"Share of sulfate mass: {100 * float(band['salt_share']):.1f}%")
print(
    f"Share of active particles: {100 * float(band['initial']) / initial:.1f}%"
)
for label, policy in [
    ("Preferentially larger grains", "large2"),
    ("Preferentially smaller grains", "small2"),
]:
    print(
        f"{label}: {initial - float(cases[policy]['after']):.1f} CCN/cm³ lost"
    )

# %% [markdown]
# ## Recover the physical threshold and the detection probability
#
# The highest zero-loss threshold among flight-compatible populations
# gives a conservative boundary. Estimate power from fresh simulated
# campaigns at a true 62% local share and false positives at a true 52%.

# %%
limit = max(float(r["cap"]) for r in records("uncertainty/uncertainty.csv"))
fresh = next(
    r for r in records("power-validation/rates.csv") if r["samples"] == "12"
)
print(f"Highest fossil share allowing zero loss: {100 * limit:.1f}%")
for label, key in [("Power", "tp"), ("False positives", "fp")]:
    print(f"{label}: {100 * int(fresh[key]) / int(fresh['trials']):.1f}%")

# %% [markdown]
# This probability applies to 12 independent samples of 256 particles each
# and a shared bias bounded by two percentage points. A field test would need
# independently measured source-tag bias and sample variability.
