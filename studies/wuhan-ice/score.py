"""Score peak positions after fitting the first minute."""

import polars as pl

lidar = pl.read_csv("lidar.csv")
x = lidar.filter(
    (pl.col("date") == 20190601)
    & (pl.col("feature") == "ratio")
    & (pl.col("width") == 1)
)
a, b = [x.filter(pl.col("offset") == j)["descent_m"].item() for j in [6, 10]]
assert (a, b) == (690, 1050)
rows = []
for step in [1.0, 0.25, 0.0625]:
    f = pl.read_csv("minute" + str(step) + ".csv")
    assert f.height == 3888 and (f["y60"] - 150).abs().max() < 0.02
    for t in [720, 840]:
        for tol in [2000, 120, 60, 30]:
            valid = f.filter(
                (pl.col("state") == 0)
                & ((pl.col("seconds") - t).abs() <= 60)
                & ((pl.col("y360") - a).abs() <= tol)
                & ((pl.col("y600") - b).abs() <= tol)
            )
            for m in [0, 1, 2]:
                v = valid if m == 2 else valid.filter(pl.col("mode") == m)
                d = dict(
                    step=step, clock=t, tolerance=tol, mode=m, count=v.height
                )
                for col in [
                    "fraction",
                    "delivered_ug",
                    "end_speed",
                    "east_km",
                    "upper",
                    "lower",
                    "down",
                    "late",
                    "seconds",
                ]:
                    d[col + "_min"] = v[col].min()
                    d[col + "_max"] = v[col].max()
                rows.append(d)
                if step == 0.0625:
                    print(
                        t,
                        tol,
                        m,
                        v.height,
                        *[
                            round(u, 3) if u is not None else "-"
                            for u in list(d.values())[5:13]
                        ],
                    )
            if step == 0.0625 and t == 840 and tol == 60:
                valid.sort("delivered_ug").write_csv("selected.csv")
pl.DataFrame(rows).write_csv("screen.csv")
