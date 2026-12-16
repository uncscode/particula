"""Is a late change of air motion enough to follow the weaker peak?"""

import time
from itertools import product

import numpy as np
import polars as pl
import warp as wp
from layered import split
from study import evaluate
from timing import trial

wp.init()
data, _ = split()
start = time.monotonic()
f = pl.read_csv("minute0.0625.csv")
lidar = pl.read_csv("lidar.csv")
peaks = lidar.filter(
    (pl.col("date") == 20190601)
    & (pl.col("width") == 1)
    & (pl.col("feature") == "ratio")
).sort("offset")
y = dict(peaks.select("offset", "descent_m").rows())
y.update({11: 1230, 12: 1320, 13: 1470})
rows = []
checks = []
sets = []
for step in [1.0, 0.25]:
    for depth in [900.0, 1050.0, 1200.0]:
        cases = []
        last = []
        for x, wind in product(
            f.iter_rows(named=True), np.arange(-0.5, 1.51, 0.125)
        ):
            cases.append(
                (
                    x["profile"],
                    x["speed"],
                    x["down"],
                    1.0,
                    x["mode"],
                    False,
                    depth,
                    wind,
                )
            )
            last.append(wind)
        out = evaluate(data, cases, step, "challenge", False).with_columns(
            pl.Series("final", last), pl.lit(depth).alias("depth")
        )
        out = out.filter(
            (pl.col("state") == 0) & pl.col("seconds").is_between(780, 900)
        )
        out = out.with_columns(
            (pl.col("radius") ** 3 * 917 * 4 * np.pi / 3 * 1.0e-9).alias(
                "mass"
            ),
            pl.max_horizontal(
                *[(pl.col(f"y{t * 60}") - y[t]).abs() for t in range(2, 14)]
            ).alias("worst"),
            pl.max_horizontal(
                *[
                    (pl.col(f"y{t * 60}") - y[t]).abs()
                    for t in [6, 10, 11, 12, 13]
                ]
            ).alias("partial"),
        )
        if step == 0.25:
            sets.append(out.filter(pl.col("partial") <= 60))
        for tol in [60, 120]:
            for bound in [0.5, 1.0, 1.5]:
                x = out.filter(
                    (pl.col("partial") <= tol) & (pl.col("final") <= bound)
                )
                v = x.filter(pl.col("worst") <= tol)
                rows.append(
                    dict(
                        step=step,
                        depth=depth,
                        tol=tol,
                        bound=bound,
                        n=x.height,
                        archive=x.filter(pl.col("mode") == 1).height,
                        lo=x["mass"].min(),
                        hi=x["mass"].max(),
                        minwind=x["final"].min(),
                        best=x["worst"].min(),
                        full=v.height,
                    )
                )
pl.DataFrame(rows).write_csv("challenge.csv")
s = pl.concat(sets).sort("mass")
s.write_csv("late_matches.csv", float_precision=6)
for bound in [0.5, 1.0, 1.5]:
    x = s.filter(pl.col("final") <= bound)
    if not x.height:
        continue
    for row in [
        x.row(0, named=True),
        x.row(-1, named=True),
        x.sort("worst").row(0, named=True),
    ]:
        a = data[row["profile"]].copy()
        blend = np.clip((np.arange(1501) - row["depth"] + 50) / 100, 0, 1)
        a[3] = a[3] * (1 - blend) + (row["final"] - row["down"]) * blend
        r, sol = trial(
            a, row["down"], row["mode"], row["speed"], step=1.0, trace=True
        )
        assert r["arrived"]
        direct = {t: sol.sol(t * 60)[0] - y[t] for t in range(1, 14)}
        checks.append(
            dict(
                bound=bound,
                profile=row["profile"],
                mode=row["mode"],
                down=row["down"],
                final=row["final"],
                depth=row["depth"],
                time=r["end_s"],
                dt=r["end_s"] - row["seconds"],
                mass=row["mass"],
                dm=r["r_end"] ** 3 * 917 * 4 * np.pi / 3 * 1.0e-9 - row["mass"],
                **{f"err{k}": v for k, v in direct.items()},
            )
        )
if checks:
    pl.DataFrame(checks).write_csv("challenge_check.csv")
print("seconds", time.monotonic() - start)
