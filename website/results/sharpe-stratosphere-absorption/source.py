# %% [markdown]
# # Recompute two soot absorption gaps
#
# We use compact 40–300 nm elemental carbon (EC) cores at 550 nm.
# Each pair of modeled populations shares EC mass by host size. In the
# second pair, the populations also have the same mass-weighted mean core
# diameter. We can recover the absorption difference from independent
# multiple-sphere T-matrix efficiencies without solving the inverse problem.

# %%
from math import pi
from pathlib import Path
from zipfile import ZipFile

import polars as pl


def load_table(archive, table):
    """Read a saved table in either the example download or a checkout."""
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for folder in (start, *start.parents):
            for location in (
                folder,
                folder / "website/public/study-data/sharpe-stratosphere",
            ):
                if (location / archive).is_file():
                    with (
                        ZipFile(location / archive) as z,
                        z.open(table + ".csv") as src,
                    ):
                        return pl.read_csv(src, infer_schema_length=None)
    raise FileNotFoundError(f"Extract the example download including {archive}")


states = load_table("figure-data.zip", "populations")
efficiencies = load_table("digitizations.zip", "mstm_witness")
keys = ["d_nm", "core_nm", "u"]
paired = states.join(efficiencies, on=keys, validate="m:1")
assert paired.height == states.height

# %% [markdown]
# We weight each host cross section by its share of the carriers. Multiplying
# the geometric area in nm² by 10⁻¹⁸ gives m². The core density is 1.8 g/cm³,
# and 1 nm³ is 10⁻²¹ cm³. The ratio of the weighted sums is MAC in m²/g EC.

# %%
weight = pl.col("carrier_share")
area = pi / 4 * pl.col("d_nm") ** 2 * 1e-18 * pl.col("qabs")
mass = 1.8 * pi / 6 * pl.col("core_nm") ** 3 * 1e-21
for test in ("mass", "mass_d43"):
    selected = paired.filter(test=test)
    totals = (
        selected.group_by("side")
        .agg(
            mac=(weight * area).sum() / (weight * mass).sum(),
            d43=(weight * mass * pl.col("core_nm")).sum()
            / (weight * mass).sum(),
            original=pl.sum("mac_share"),
        )
        .sort("side")
    )
    high, low = totals["mac"]
    a, b = totals["d43"]
    gap = high - low
    saved = totals["original"][0] - totals["original"][1]
    assert abs(gap - saved) < 0.001
    print(f"{test}  D43 {a:.1f} and {b:.1f} nm, MAC gap {gap:.3f} m²/g EC")

# %% [markdown]
# The first pair puts EC mass into very different core diameters. The second
# pair has less freedom to do that. The calculation verifies that both gaps
# are attainable under the assumed optics. It does not measure absorption
# in the aircraft samples or establish the upper bound on every other pair.
