# %% [markdown]
# # How much nitrate and ammonium did the residue recover?
#
# Use each wet measurement once. Table 3 in Sellegri et al. (2003)
# already expresses concentrations per cubic metre of sampled air.
# The two collectors sample overlapping droplet populations.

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
