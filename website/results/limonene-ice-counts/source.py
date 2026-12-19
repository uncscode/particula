# %% [markdown]
# # Compare measured and simulated chamber counts
#
# Does matching the mean count capture the direction of change? Use the
# February 23 detector records and the saved Particula chamber run.
# The optical counts here precede the authors' 1.4 correction.

# %%
from pathlib import Path
from zipfile import ZipFile

import polars as pl


def archive_path():
    """Find the shipped tables in the download or the project."""
    relative = Path("website/public/study-data/limonene-ice/figure-data.zip")
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for parent in (start, *start.parents):
            for name in (relative, Path("figure-data.zip")):
                if (parent / name).is_file():
                    return parent / name
    raise FileNotFoundError("Extract the script with figure-data.zip.")


with ZipFile(archive_path()) as tables, tables.open("timing.csv") as f:
    timing = pl.read_csv(f).sort("sec")

# %% [markdown]
# The first six samples informed the fit. Check both the mean and
# the signed change over five seconds. The wall history estimate
# uses other intervals of the same ramp.

# %%
for key in ("observed", "mean_1024", "history"):
    first = timing[key][:6]
    print(
        f"{key} mean {first.mean():.2f}, "
        f"change {first[-1] - first[0]:+.2f} particles/cm³"
    )

# %% [markdown]
# The next five selected samples belong to another burst. The last
# six span a dip labeled water uptake. Compare their means separately.
# Try replacing mean_1024 with C3_1024 to change the cold wall input.

# %%
for label, part in (("Second burst", timing[6:11]), ("Dip", timing[11:])):
    print(
        f"{label} measured {part['observed'].mean():.2f}, "
        f"Particula {part['mean_1024'].mean():.2f}, "
        f"wall history {part['history'].mean():.2f} particles/cm³"
    )

# %% [markdown]
# Matching the first mean hides a reversal. The separate wall readings
# capture much of the initial decline but overestimate the later dip.
#
# ## Does a different path through the chamber reverse the trend?
#
# For each February decline, compare the measured change with the
# range across 41 fixed paths. Positions run from the C4 side of the
# cold plate to the C5 side. Each path samples a range of transit times.

# %%
with ZipFile(archive_path()) as tables:
    with tables.open("lanes.csv") as f:
        paths = pl.read_csv(f).filter(pl.col("layout") == "paths")
    with tables.open("spatial.csv") as f:
        scans = pl.read_csv(f)

for day, start, duration in [(23, 1708705198, 5), (28, 1709138222, 4)]:
    interval = scans.filter(
        pl.col("sec").is_in([start, start + duration])
    ).sort("sec")
    assert interval.height == 2 and interval["complete"].all()
    change = interval["observed"][1] - interval["observed"][0]
    group = paths.filter(pl.col("day") == day)
    predicted = group["last"] - group["first"]
    print(
        f"February {day} over {duration} s, measured {change:+.2f}, "
        f"paths {predicted.min():+.2f} to {predicted.max():+.2f} particles/cm³"
    )

# %% [markdown]
# Every simulated path rises during the first decline. All fall during
# the second, but even the largest fall is too small. Using the same
# path weights at both endpoints keeps the change within those limits.
# A shifting population could follow different paths at the two times.
