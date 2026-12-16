"""Challenge continuity in the last three pre-arrival profiles."""

import numpy as np
import polars as pl
from layered import split
from scipy.ndimage import uniform_filter1d
from sources import channels
from timing import trial

raw = channels("20190601")
z = np.arange(160, 340)
rows = []
for width in [1, 3, 5]:
    for k in range(25, 40):
        i = k - 10
        a, b = [
            uniform_filter1d(
                raw[f"{c}_PC"][:, i].astype(float) - raw[f"bg{c}_PC"][i], width
            )
            for c in [1, 2]
        ]
        ratio = b / np.maximum(a, 0.1)
        clip = np.maximum(raw["clip1"][:, i], raw["clip2"][:, i])
        ok = (
            (z >= 200)
            & (z <= 263)
            & (a > 0.1)
            & (a < 6)
            & (uniform_filter1d(clip.astype(float), width) == 0)
        )
        for j in np.flatnonzero(ok):
            rows.append(
                dict(
                    width=width,
                    minute=k,
                    gate=z[j],
                    ratio=ratio[j],
                    p=a[j],
                    q=b[j],
                )
            )
field = pl.DataFrame(rows)
field.write_csv("signal.csv")
pairs = []
for width in [1, 3, 5]:
    for cut in [216, 217, 218]:
        for k in [36, 37, 38, 39]:
            a = field.filter(
                (pl.col("minute") == k) & (pl.col("width") == width)
            )
            rec = dict(width=width, cut=cut, minute=k)
            for name, test in [
                ("low", pl.col("gate") <= cut),
                ("high", pl.col("gate") > cut),
            ]:
                sub = a.filter(test).sort("ratio", descending=True)
                rec[name] = sub["gate"][0] if sub.height else None
                rec[name + "ratio"] = sub["ratio"][0] if sub.height else None
            pairs.append(rec)
pairs = pl.DataFrame(pairs)
pairs.write_csv("ridges.csv")
print(pairs.filter((pl.col("cut") == 217) & (pl.col("width") == 1)))
stats = []
for target, name in [
    (120, "gate120"),
    (150, "minute0.0625"),
    (180, "gate180"),
    (150, "minute0.25"),
    (150, "minute1.0"),
]:
    allrows = pl.read_csv(name + ".csv")
    assert (allrows["y60"] - target).abs().max() < 0.02
    for tol in [60, 120]:
        early = allrows.filter(
            (pl.col("state") == 0)
            & ((pl.col("seconds") - 840).abs() <= 60)
            & ((pl.col("y360") - 690).abs() <= tol)
            & ((pl.col("y600") - 1050).abs() <= tol)
        )
        if early.height:
            print(
                name,
                tol,
                "early",
                early.height,
                "13 min range",
                early["y780"].min(),
                early["y780"].max(),
            )
        for which in ["high", "low", "either"]:
            test = early
            for k in [36, 37, 38]:
                row = pairs.filter(
                    (pl.col("width") == 1)
                    & (pl.col("cut") == 217)
                    & (pl.col("minute") == k)
                ).row(0, named=True)
                keep = pl.lit(False)
                for w in ["high", "low"] if which == "either" else [which]:
                    keep = keep | (
                        (
                            pl.col("y" + str(60 * (k - 25)))
                            - 30 * (257 - row[w])
                        ).abs()
                        <= tol
                    )
                test = test.filter(keep)
            if name == "minute0.0625" and which == "low" and tol == 60:
                test.sort("delivered_ug").write_csv("lower.csv")
            for wind in ["free", "down", "late", "both"]:
                v = test
                for loc in ["down", "late"]:
                    if wind in [loc, "both"]:
                        v = v.filter(pl.col(loc).abs() <= 0.125)
                stats.append(
                    dict(
                        name=name,
                        tol=tol,
                        ridge=which,
                        wind=wind,
                        n=v.height,
                        archive=v.filter(pl.col("mode") == 1).height,
                        lo=v["delivered_ug"].min(),
                        hi=v["delivered_ug"].max(),
                        tlo=v["seconds"].min(),
                        thi=v["seconds"].max(),
                    )
                )
s = pl.DataFrame(stats)
s.write_csv("late.csv")
print(
    s.filter(
        (pl.col("name") == "minute0.0625")
        & ((pl.col("ridge") == "low") | (pl.col("wind") == "free"))
    )
)
data, _ = split()
checks = []
for x in pl.read_csv("selected.csv").iter_rows(named=True):
    r, sol = trial(
        data[x["profile"]],
        x["down"],
        x["mode"],
        x["speed"],
        step=2.0,
        trace=True,
    )
    assert r["arrived"]
    vals = dict(
        profile=x["profile"],
        wind=x["down"],
        dt=r["end_s"] - x["seconds"],
        dm=r["r_end"] ** 3 * 917 * 4 * np.pi / 3 * 1.0e-9 - x["delivered_ug"],
    )
    for t in [60, 360, 600, 660, 720, 780]:
        vals[str(t)] = float(sol.sol(t)[0] - x["y" + str(t)])
    checks.append(vals)
pl.DataFrame(checks).write_csv("independent.csv")
print(pl.DataFrame(checks).select(pl.exclude("profile", "wind").abs().max()))

# Hold the first four positions fixed and vary just the minute-13 feature.
early = pl.read_csv("minute0.0625.csv").filter(
    (pl.col("state") == 0) & pl.col("seconds").is_between(780, 900)
)
counts = []
for tol in (60, 120):
    for last in (1230, 1470):
        targets = {360: 690, 600: 1050, 660: 1230, 720: 1320, 780: last}
        hits = early.filter(
            *[(pl.col(f"y{t}") - y).abs() <= tol for t, y in targets.items()]
        )
        counts.append(
            dict(tolerance_m=tol, minute13_m=last, matches=hits.height)
        )
pl.DataFrame(counts).write_csv("peak_choice.csv")
