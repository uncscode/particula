# %% [markdown]
# # Test how dilution separates two explanations for a heated residue
#
# Two simulated mixtures enter a heater with equal particle counts and
# leave the same three mass readings. Can we separate them by changing
# only the inlet concentration of 400 nm particles? Use the saved hot
# outlet masses to make a prediction without refitting either mixture.

# %%
from pathlib import Path
from zipfile import ZipFile

import polars as pl


def figure_archive():
    """Locate the data in a study download or a Particula checkout."""
    folder = Path("website/public/study-data/sharpe-graphitization")
    for start in (Path(__file__).resolve().parent, Path.cwd()):
        for parent in (start, *start.parents):
            for candidate in (parent / folder, parent):
                path = candidate / "figure-data.zip"
                if path.is_file():
                    return path
    raise FileNotFoundError("Extract the example with figure-data.zip.")


with ZipFile(figure_archive()) as archive, archive.open("number.csv") as stream:
    runs = pl.read_csv(stream).filter(
        (pl.col("wall") == 0) & ~pl.col("equal_mass")
    )

# %% [markdown]
# At equal density a 400 nm sphere contains eight times the mass of a
# 200 nm sphere. The original runs use the same particle count for both
# sizes. Compare the stable fraction at entry with the fraction of all
# inlet mass retained in the particles after heating.

# %%
for name in ("evaporation", "conversion"):
    base = runs.filter((pl.col("path") == name) & (pl.col("multiple") == 1))
    stable = base["inert"].unique().item()
    print(f"With {name}, {100 * stable:.1f}% was stable at entry.")
    for row in base.sort(["diameter_nm", "seconds"]).iter_rows(named=True):
        print(
            f"{row['diameter_nm']:.0f} nm at {row['loading'] / 1000:.3f} mg/m³,"
            f" {row['seconds']:.1f} s leaves {100 * row['mass']:.2f}%"
        )

# %% [markdown]
# Lower the 400 nm particle count eightfold. This keeps its size fixed
# and matches the original 200 nm mass per cubic metre. For each time,
# subtract the evaporation prediction from the conversion prediction.

# %%
diluted = runs.filter(
    (pl.col("multiple") == 1 / 8) & (pl.col("diameter_nm") == 400)
)
for seconds in (0.9, 9.4):
    pair = diluted.filter(pl.col("seconds") == seconds)
    evaporated = pair.filter(pl.col("path") == "evaporation")["mass"].item()
    converted = pair.filter(pl.col("path") == "conversion")["mass"].item()
    print(
        f"After {seconds:.1f} s, {100 * evaporated:.2f}% versus "
        f"{100 * converted:.2f}% retained, "
        f"a gap of {100 * (converted - evaporated):.2f} percentage points."
    )

# %% [markdown]
# The shorter run separates the two fitted mixtures more clearly.
# Dilution leaves less vapor available to return to each particle.
# These predictions refer to separate, initially vapor-free parcels.
# A real heater could also remove vapor at its walls. The outlet mass
# alone cannot tell us whether the residue contains newly formed soot.
#
# ## What does the detector see after cooling?
#
# In a second test, halve the 400 nm feed once more. Allow 0.45 seconds
# for cooling in the short run and 4.7 seconds in the long one. Refit
# evaporation alone to match the two cooled readings. Then remove 99%
# of the vapor just before the long run cools, keeping the short run
# unchanged. How much mass can return to the large particles?

# %%
with ZipFile(figure_archive()) as archive, archive.open("cooled.csv") as stream:
    cooled = pl.read_csv(stream).filter(
        (pl.col("ratio") == 0.5) & (pl.col("wall") == 0)
    )

for model in ("refitted", "conversion"):
    selected = cooled.filter(pl.col("model") == model)
    same = selected.filter(pl.col("capture") == 0).row(0, named=True)
    stripped = selected.filter(pl.col("capture") == 0.99)["long"].item()
    label = "Evaporation refit" if model == "refitted" else "Conversion model"
    print(
        f"{label} retains {100 * same['small']:.2f}% and "
        f"{100 * same['long']:.2f}% before the intervention. "
        f"With vapor removal the long run retains {100 * stripped:.2f}%."
    )

# %% [markdown]
# The difference between the models grows to 27.7 percentage points.
# This calculation assumes the separator leaves particles intact.
# A different evaporation fit can match even that last reading if the
# 400 nm feed starts with more stable material than the 200 nm feed.
#
# ## Would the hotter run still leave more from one feed?
#
# Keep only the 400 nm feed and use the same 9.4-second heating time
# for both runs. Compare 235 °C with vapor retained against 300 °C
# with 99% of vapor removed before cooling. Does the direction of the
# change survive a lower yield or a different activation energy?

# %%
with ZipFile(figure_archive()) as archive, archive.open("split.csv") as stream:
    split = pl.read_csv(stream)

for case, label in [
    ("conversion", "Conversion"),
    ("two_feeds", "Evaporation with the 400 nm fit"),
    ("yield_80", "Conversion at 80% yield"),
    ("equal_energy", "Conversion at 100 kJ/mol"),
]:
    pair = split.filter(pl.col("case") == case).row(0, named=True)
    difference = 100 * (pair["hotter"] - pair["cooler"])
    print(
        f"{label} goes from {100 * pair['cooler']:.2f}% to "
        f"{100 * pair['hotter']:.2f}% ({difference:+.2f} points)."
    )

# %% [markdown]
# A stronger temperature dependence for conversion can make the hotter
# tube leave more residue. Giving the two processes equal activation
# energies almost erases that increase. Now raise only the enthalpy
# of vaporization. Can the hotter tube leave less residue even while
# making most of it?

# %%
with ZipFile(figure_archive()) as archive, archive.open("sign.csv") as stream:
    cells = pl.read_csv(stream)
reference_energy = runs.filter(pl.col("path") == "conversion")["activation"][0]
falling = cells.filter(
    (pl.col("seconds") == 9.4)
    & (pl.col("enthalpy") == 140000)
    & (pl.col("activation") == reference_energy)
    & (pl.col("multiple") == 1)
    & (pl.col("alpha") == 0.01)
).row(0, named=True)
print(
    f"At 140 kJ/mol the change is {100 * falling['difference']:+.2f} "
    f"points. Conversion made {100 * falling['share']:.1f}% of the "
    "residue in the hotter run."
)

# %% [markdown]
# A fall cannot exclude conversion. In the laboratory, count the
# particles at both ends. Losing the lightest particles can raise the
# average mass of the survivors even as the total falls.
