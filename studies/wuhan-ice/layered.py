"""First-minute calibration. Keep gradients, clipping and air speed explicit."""

from itertools import product

import numpy as np
import polars as pl
import warp as wp
from profiles import profiles
from study import evaluate


def split():
    """Construct paired humidity and air motion profiles with a 100 m transition."""
    a = profiles()["June_IGRA"]
    # smooth transition in a 100 m layer
    b = np.clip((np.arange(1501) - 650) / 100, 0, 1)
    data = {}
    rows = []
    for upper, lower, wind_change in product(
        [0.4, 0.55, 0.7, 0.85, 1.0, 1.15],
        [0.4, 0.7, 1.0, 1.3],
        np.arange(-1, 1.01, 0.125),
    ):
        key = f"{upper}_{lower}_{wind_change}"
        env = a.copy()
        env[2] = 1 + (a[2] - 1) * (upper * (1 - b) + lower * b)
        env[3] = b * wind_change
        data[key] = env
        for d in np.arange(-0.5, 0.51, 0.125):
            if abs(d + wind_change) > 0.5:
                continue
            for vent in [0, 1]:
                rows.append((key, d, vent, upper, lower, d + wind_change))
    return data, rows


def fit(data, rows, step, target=150):
    """Adjust the apparent launch speed to fit the target descent in metres."""
    s = np.full(len(rows), target / 60)
    for _ in range(5):
        cases = [
            (x[0], float(v), float(x[1]), 1.0, x[2], False)
            for x, v in zip(rows, s, strict=True)
        ]
        df = evaluate(data, cases, step, "minute", False)
        err = df["y60"].to_numpy() / 60 - target / 60
        print("max first-minute residual (m)", max(abs(err)) * 60)
        s -= err
    assert max(abs(err)) * 60 < 0.02
    df = df.with_columns(
        [
            pl.Series(k, np.array([x[j] for x in rows]))
            for j, k in [(3, "upper"), (4, "lower"), (5, "late")]
        ]
    )
    df = df.with_columns(
        (
            pl.col("fraction")
            * pl.col("r0") ** 3
            * 917
            * 4
            * np.pi
            / 3
            * 1.0e-9
        ).alias("delivered_ug")
    )
    df.write_csv(
        (f"minute{step}" if target == 150 else f"gate{target}") + ".csv",
        float_precision=7,
    )
    print(
        df.filter(
            (pl.col("down") == pl.col("late"))
            & (pl.col("down").abs() <= 0.25)
            & (pl.col("upper") == 1)
            & (pl.col("lower") == 1)
            & (pl.col("mode") == 0)
        ).select(
            "down",
            "speed",
            "r0",
            "state",
            "distance",
            "seconds",
            "fraction",
            "delivered_ug",
        )
    )


if __name__ == "__main__":
    wp.init()
    data, rows = split()
    for step in [1.0, 0.25, 0.0625]:
        fit(data, rows, step)
    for target in [120, 180]:
        fit(data, rows, 0.25, target)
