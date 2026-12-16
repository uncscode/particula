"""Test weaker returns without choosing one split gate."""

import numpy as np
import polars as pl
from layered import split
from scipy.signal import find_peaks
from timing import trial

field = pl.read_csv("signal.csv")
rows = []
ps, _ = split()
weak = []
for width in [1, 3, 5]:
    for minute in [36, 37, 38, 39]:
        a = field.filter(
            (pl.col("minute") == minute) & (pl.col("width") == width)
        )
        ratio = np.zeros(300)
        ratio[a["gate"].to_numpy()] = a["ratio"].to_numpy()
        idx = find_peaks(ratio, prominence=0.08 * ratio.max())[0]
        for j in idx:
            weak.append(
                dict(
                    width=width,
                    minute=minute,
                    gate=j,
                    descent=30 * (257 - j),
                    relative=ratio[j] / ratio.max(),
                )
            )
p = pl.DataFrame(weak)
p.write_csv("peaks.csv")
for source in ["minute0.0625", "minute0.25", "gate120", "gate180"]:
    f = pl.read_csv(source + ".csv")
    initial = f.filter(
        (pl.col("state") == 0)
        & ((pl.col("seconds") - 840).abs() <= 60)
        & ((pl.col("y360") - 690).abs() <= 60)
        & ((pl.col("y600") - 1050).abs() <= 60)
    )
    for width in [1, 3, 5]:
        for threshold in [1.0, 0.75, 0.50, 0.40, 0.25]:
            x = initial
            for minute in [36, 37, 38]:
                a = p.filter(
                    (pl.col("minute") == minute)
                    & (pl.col("width") == width)
                    & (pl.col("relative") >= threshold)
                )
                col = pl.col("y" + str((minute - 25) * 60))
                test = pl.lit(False)
                for y in a["descent"]:
                    test = test | ((col - y).abs() <= 60)
                x = x.filter(test)
            if width == 1 and threshold == 0.4 and source == "minute0.0625":
                x.sort("delivered_ug").write_csv("weak.csv")
            rows.append(
                dict(
                    source=source,
                    width=width,
                    threshold=threshold,
                    early=initial.height,
                    n=x.height,
                    lo=x["delivered_ug"].min(),
                    hi=x["delivered_ug"].max(),
                )
            )
pl.DataFrame(rows).write_csv("support.csv")
print(p.filter((pl.col("width") == 1) & (pl.col("relative") >= 0.3)))
# Directly contrast a pair of different masses with very similar arrival.
s = pl.read_csv("selected.csv").sort("delivered_ug")
out = []
for label, x in [
    ("light", s.row(0, named=True)),
    ("heavy", s.row(-1, named=True)),
]:
    a = ps[x["profile"]]
    r, sol = trial(a, x["down"], x["mode"], x["speed"], step=1.0, trace=True)
    for t in np.r_[np.arange(0, r["end_s"], 5), r["end_s"]]:
        y, sq, _ = sol.sol(t)
        out.append(
            dict(
                case=label,
                seconds=t,
                descent=y,
                mass_ug=4 * np.pi / 3 * 917 * sq**1.5 * 1.0e-9,
            )
        )
pl.DataFrame(out).write_csv("pair.csv")
for field in ["down", "late"]:
    for d in [0.0, 0.125, 0.25]:
        x = s.filter(pl.col(field).abs() <= d)
        print(
            "Wind",
            field,
            d,
            x.height,
            x["delivered_ug"].min(),
            x["delivered_ug"].max(),
        )
for mode in [0, 1]:
    for typ in ["June", "May"]:
        c = pl.read_csv("controls0.0625.csv").filter(
            pl.col("profile").str.starts_with(typ + "_30")
            & (pl.col("speed") == (2.5 if typ == "June" else 1.5))
            & (pl.col("mode") == mode)
            & (pl.col("down") == 0)
        )
        print(
            typ,
            mode,
            c.height,
            c["seconds"].min(),
            c["seconds"].max(),
            c["fraction"].min(),
            c["fraction"].max(),
        )
