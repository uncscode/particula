# %% [markdown]
# # Check the first minute of ice descent over Wuhan
#
# In Wuhan on 1 June 2019, a lidar recorded a band of ice descending
# between clouds. How far did the peak in the signal move in one minute?
# Compare it with an ice sphere fitted to cross the 1,500 m gap in
# 14 minutes. Read the peak positions and simulated paths from the
# figure archive included in the example ZIP.

# %%
from pathlib import Path
from zipfile import ZipFile

import polars as pl


def archive_path():
    """Find the figure archive alongside the download or in the checkout."""
    relative = Path("website/public/study-data/wuhan-ice/figure-data.zip")
    for start in (Path(__file__).resolve().parent, Path.cwd()):
        for parent in (start, *start.parents):
            for name in (relative, Path("figure-data.zip")):
                if (parent / name).is_file():
                    return parent / name
    raise FileNotFoundError("Extract the example with its figure archive.")


with ZipFile(archive_path()) as tables:
    with tables.open("lidar.csv") as stream:
        lidar = pl.read_csv(stream)
    with tables.open("timing.csv") as stream:
        timing = pl.read_csv(stream)
    with tables.open("challenge.csv") as stream:
        challenge = pl.read_csv(stream)

# %% [markdown]
# The lidar sampled one vertical beam. Between 21:25 and 21:26 local
# time, the peak in the ratio of its two signals moved from range bin
# (gate) 257 to 252. Each bin spans 30 m. Multiply the change in bin
# number by that spacing to find the apparent descent.

# %%
gates = lidar.filter(date=20190601, width=1, feature="ratio")
start, end = gates.filter(pl.col("offset").is_in([0, 1])).sort("offset")["gate"]
observed = 30 * (start - end)
print(f"Lidar peak from gate {start} to {end}  ·  {observed} m down")

# %% [markdown]
# Compare two saved simulations with the regional balloon profile, a
# 0.25 m/s downdraft and stronger vapor exchange. The first fits the
# 840 s crossing time. The second fits only the observed descent in
# the first minute (150 m). When does that sphere reach the lower cloud?

# %%
cases = timing.filter(key="June_IGRA", down=0.25, mode=0, arrived=True)
timed = cases.filter(goal="840").row(0, named=True)
minute = cases.filter(goal="y60").row(0, named=True)
assert abs(timed["distance"] - 1500) < 0.01
assert abs(minute["y60"] - observed) < 0.01
print(f"14-minute fit  ·  {timed['y60']:.1f} m in the first minute")
print(f"Difference from the lidar peak  ·  {timed['y60'] - observed:.1f} m")
print(f"First-minute fit  ·  {minute['end_s'] / 60:.2f} min to cloud top")

# %% [markdown]
# The sphere fitted to cross in 14 minutes fell 11.3 m farther than
# the lidar peak in the first minute. Fitting the peak instead gave a
# crossing time of 20.35 minutes. The 30 m bin spacing alone cannot
# tell us which path the ice followed.
#
# Next, check how many paths fit the later peaks when wind varies with
# height. Count paths that arrived in 14 ± 1 minutes and came within
# 60 m of five selected peaks. Each row uses a different depth for the
# last wind change. Compare the masses delivered per sphere. How many
# paths also fit every minute from 2 to 13?

# %%
checks = challenge.filter(step=0.25, tol=60, bound=0.5)
print(f"Five positions  ·  {checks['n'].sum()} matches")
print(f"Every minute  ·  {checks['full'].sum()} matches")
print(f"Ice delivered  ·  {checks['lo'].min():.1f}–{checks['hi'].max():.1f} µg")
