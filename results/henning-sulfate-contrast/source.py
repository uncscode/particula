# %% [markdown]
# # How much could a fixed station offset change the activation shift?
#
# At two valley stations, Henning et al. measured the dry diameter at
# which half the particles formed droplets. A positive upwind minus
# downwind difference means smaller particles activated downwind.
# Read Table 2 and pair only settings measured in both flow directions.

# %%
from pathlib import Path
from zipfile import ZipFile

import polars as pl


def contrasts():
    """Match cloud and clear differences by supersaturation in percent."""
    relative = Path("website/public/study-data/henning-sulfate/source-data.zip")
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for directory in (start, *start.parents):
            if (directory / relative).is_file():
                with ZipFile(directory / relative) as archive:
                    with archive.open("table2.csv") as stream:
                        data = pl.read_csv(stream)
                break
        else:
            continue
        break
    else:
        raise FileNotFoundError("Extract the study download first.")
    change = pl.col("up") - pl.col("down")
    cloud = data.filter(flow="FCE").select("ss", cloud=change)
    clear = data.filter(flow="NCE").select("ss", clear=change)
    return cloud.join(clear, on="ss", validate="1:1").sort("ss")


# %% [markdown]
# In clear air the stations exchanged roles, so the same station bias
# would enter with the opposite sign. Add the signed changes to cancel
# that bias under the assumption of no real clear-air change.

# %%
if __name__ == "__main__":
    print("Setting   Cloud (nm)   Clear (nm)   Sum (nm)")
    for setting, cloud, clear in contrasts().iter_rows():
        print(
            f"{setting:.2f}% {cloud:12.2f} {clear:12.2f} {cloud + clear:10.2f}"
        )

# %% [markdown]
# At 0.20% the estimated decrease falls from 21.43 to 14.42 nm.
# All three sums stay positive. Different air masses passed the stations
# on clear days, so these sums show sensitivity to a fixed bias.
# Side-by-side scans would test the bias directly.
