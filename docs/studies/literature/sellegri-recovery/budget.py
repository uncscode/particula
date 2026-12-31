# %% [markdown]
# # How much nitrate and ammonium did the residue recover?
#
# Use each wet measurement once. Table 3 in Sellegri et al. (2003)
# already expresses concentrations per cubic metre of sampled air.
# The two collectors sample overlapping droplet populations.
#
# Extract the full example ZIP and run `python example.py` with NumPy
# and Polars installed. Keep `website/public/study-data/sellegri-recovery/`
# under the extracted folder. The script reads `events.csv` directly from
# `figure-data.zip` there. The wet and residual columns are `L` and `R`
# for nitrate and `A` and `B` for ammonium. Gas enters only the check
# against the published liquid share.

# %%
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl


def budget():
    """Return recovery fractions and wet minus residual nmol per m³ air."""
    relative = Path(
        "website/public/study-data/sellegri-recovery/figure-data.zip"
    )
    for root in (Path.cwd(), *Path(__file__).resolve().parents):
        if (root / relative).is_file():
            break
    else:
        raise FileNotFoundError("Extract the study download before running.")
    with (
        ZipFile(root / relative) as bundle,
        bundle.open("events.csv") as stream,
    ):
        data = pl.read_csv(stream)
    assert data["event"].to_list() == [1, 2, 3, 4, 5]
    wet, dry, ammonium, residue, gas, share, loss = (
        data.select("L", "R", "A", "B", "G", "Rx", "loss").to_numpy().T
    )
    nitrate = dry / wet
    reduced = residue / ammonium
    assert np.max(abs(100 * wet / (wet + gas) - share)) < 0.36
    assert np.max(abs(100 * (1 - nitrate) - loss)) < 0.56
    upper = nitrate * 1.15 / 0.70
    excess = (wet - dry) - (ammonium - residue)
    root_ratio = np.sqrt(nitrate / reduced)
    return pl.DataFrame(
        dict(
            event=data["event"],
            nitrate=nitrate,
            ammonium=reduced,
            relative=nitrate / reduced,
            lower=nitrate * 0.85 / 1.30 / 1.06,
            upper=upper / 0.94,
            instrument_max=upper,
            missing_nitrate=wet - dry,
            missing_ammonium=ammonium - residue,
            excess=excess,
            equal_moles=abs(excess) / (wet + dry + ammonium + residue),
            equal_fractions=abs(1 - root_ratio) / (1 + root_ratio),
        )
    )


# %% [markdown]
# Equal molar losses give zero excess. A positive value means more
# nitrate than ammonium is missing. A shared collection efficiency
# cancels in the relative recovery, but ion-specific errors remain.

# %%
if __name__ == "__main__":
    table = budget()
    print(
        table.select(
            "event", "nitrate", "ammonium", "relative", "lower", "upper"
        )
    )
    print(
        table.select("event", "missing_nitrate", "missing_ammonium", "excess")
    )


# %% [markdown]
# In event 2, `relative` is about 0.733. Nitrate recovery was 73.3%
# of ammonium recovery. The residue nitrate measurement was 30.7%
# of the wet value. The second table gives the deficits in nmol/m³
# of air. Compare its `excess` with zero to test equal molar loss.
#
# How large would four opposing measurement shifts need to be to erase
# the difference? Give each channel the same fractional shift in the
# direction that closes the gap. Compare the thresholds for equal molar
# loss and equal fractional recovery. These are sensitivities, not
# estimates of the instruments’ actual errors.

# %%
if __name__ == "__main__":
    print(
        table.filter(pl.col("event").is_in([2, 5])).select(
            "event", "equal_moles", "equal_fractions"
        )
    )

# %% [markdown]
# The more sensitive comparison changes between clouds. In event 2,
# shifts of 7.8% per channel suffice to equalize the recovered fractions,
# while equal molar losses take 11.5%. In event 5, the molar gap closes
# first (6.6% versus 11.3%). Choose the column that tests your hypothesis
# before comparing these thresholds with a proposed measurement error.
# See [how the four readings shift](methods.md) for the sign of each change.
