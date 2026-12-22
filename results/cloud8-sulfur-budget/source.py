# %% [markdown]
# # How much growth can the initial SO₂ supply in each CLOUD8 run?
#
# [Hoyle et al. (2016)](https://doi.org/10.5194/acp-16-1693-2016) supplied
# SO₂ throughout each chamber run. How much of the measured dry volume gain
# could the initial supply alone explain? Check the four warm expansions in
# the [CLOUD8 study](index.md).
#
# Each row of the source table pairs the values in Tables 4 and 5 with the
# pixel coordinates for the same run in Figure 10. Read the run number as
# text so 1306.20 retains its final zero.

# %%
from pathlib import Path
from zipfile import ZipFile

import polars as pl


def source_archive():
    """Use the downloaded archive or the repository copy."""
    name = Path("source-data.zip")
    for root in (Path(__file__).resolve().parent, Path.cwd()):
        for folder in (root, *root.parents):
            for path in (
                name,
                Path("website/public/study-data/cloud8-sulfur") / name,
            ):
                if (folder / path).is_file():
                    return folder / path
    raise FileNotFoundError("Place source-data.zip beside the script.")


with ZipFile(source_archive()) as archive, archive.open("stages.csv") as stream:
    stages = pl.read_csv(stream, schema_overrides={"stage": pl.String})
assert stages["stage"].to_list() == ["1249.03", "1249.09", "1306.20", "1306.27"]

# %% [markdown]
# The two panels have slightly different logarithmic axes.
# At 1 µm³/cm³ the measured panel has pixel row 290 and the model panel
# has row 284. Moving up one decade takes 183.25 and 183.75 pixels,
# respectively. Compare measured gain divided by modeled gain with the
# ratios in Table 4 to check the transcription.

# %%
col = pl.col
stages = stages.with_columns(
    gain=10 ** ((290 - col("yobs")) / 183.25),
    modeled=10 ** ((284 - col("ymod")) / 183.75),
)
error = (stages["gain"] / stages["modeled"] / stages["ratio"] - 1).abs()
print(f"Largest relative difference from Table 4: {error.max():.2%}")
assert error.max() < 0.017

# %% [markdown]
# Divide the modeled gas ammonia concentration (mol/cm³) by its mole
# fraction to estimate moles of air per cm³. Multiply by the SO₂ mole
# fraction to obtain moles of SO₂ per cm³ of air. With complete oxidation
# and neutralization, each mole of SO₂ yields one mole of ammonium sulfate.
# Use its molar mass (132.14 g/mol) and density (1.77 g/cm³) to find the
# salt volume. Multiply by 10¹² to convert cm³ to µm³.
#
# If particles disappear uniformly across sizes after growth, the count
# correction leaves the mean gain per particle unchanged. Divide the salt
# volume by the measured gain to find the fraction the initial SO₂ could
# supply under that assumption.

# %%
air = col("gasNH3") / (col("nh3ppt") * 1e-12)
salt = air * col("so2") * 1e-9 * (132.14 / 1.77) * 1e12
stages = stages.with_columns(capacity=salt)
for row in stages.iter_rows(named=True):
    fraction = row["capacity"] / row["gain"]
    print(
        f"{row['stage']}   {row['capacity']:.2f} / {row['gain']:.2f} µm³/cm³"
        f"   {fraction:.1%} of the gain"
    )

# %% [markdown]
# The starting gas falls short in runs 1249.03 and 1249.09. In runs
# 1306.20 and 1306.27, the potential yield slightly exceeds the measured
# gain. A ratio above 100% means some starting sulfur could remain unused.
#
# What if particles disappear before uptake while SO₂ stays in the air?
# First let the pressure drop remove the same fraction of gas and particles.
# Then remove half the remaining particles uniformly across sizes. Half as
# many particles now share the same sulfur supply. The count correction
# doubles the apparent gain.

# %%
survival = 0.5
for row in stages.head(2).iter_rows(named=True):
    gap = row["gain"] - row["capacity"] / survival
    print(f"{row['stage']}   measured minus available: {gap:+.2f} µm³/cm³")

# %% [markdown]
# With half the particles remaining, the initial SO₂ still falls short in
# run 1249.03 but could cover the gain in run 1249.09.
# This is a test of the assumed sequence. The final particle number alone
# cannot tell us whether loss preceded sulfate formation.
