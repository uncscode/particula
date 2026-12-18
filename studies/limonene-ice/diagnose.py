"""Test whether the wall readings carry information lost in bulk saturation."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl

DATA = (
    Path(__file__).resolve().parents[2]
    / "website/public/study-data/limonene-ice"
)
START = 1708705198


def read(z, name):
    """Read one archived table."""
    with z.open(name) as f:
        return pl.read_csv(f)


def predict(x, y, train):
    """Estimate concentration from standardized predictors with an intercept."""
    mean = x[train].mean(0)
    sd = x[train].std(0)
    z = (x - mean) / sd
    b = y[train].mean()
    w = z[train]
    beta = np.linalg.solve(
        w.T @ w + 10 * np.eye(z.shape[1]), w.T @ (y[train] - b)
    )
    return np.maximum(0, b + z @ beta)


def features(d):
    """Compare scalar saturation with separate wall histories."""
    s = d["s"].to_numpy()
    temp = d.select("C3", "C4", "C7", "warm").to_numpy()

    def history(x):
        return np.column_stack([np.roll(x, k, axis=0) for k in (0, 5, 10)])

    return {
        "saturation": s[:, None],
        "s_history": history(s),
        "current": np.column_stack([s, temp]),
        "history": np.column_stack([s, history(temp)]),
    }


def evaluate(d, day, mode, width):
    """Hold out clock blocks with a 20 second guard on both sides."""
    t = d["sec"].to_numpy()
    np.testing.assert_array_equal(np.diff(t), 1)
    y = d["large"].to_numpy() * 0.06 / d["flow"].to_numpy() - d["bg"].to_numpy()
    ok = (d["valid"] & d["up"] & d["s"].is_between(1.32, 1.47)).to_numpy() & (
        t >= t[0] + 10
    )
    if mode == "complete":
        ok &= d["extra"].to_numpy() == 0
    if mode == "upper":
        y += d["extra"].to_numpy() * 0.06 / d["flow"].to_numpy()
    blocks = (t - t[0]) // width
    record = []
    for name, x in features(d).items():
        for b in np.unique(blocks[ok]):
            target = blocks == b
            test = ok & target
            train = ok & (
                (t < t[target].min() - 20) | (t > t[target].max() + 20)
            )
            estimate = predict(x, y, train)
            error = abs(y[test] - estimate[test])
            record.append(
                dict(
                    day=day,
                    mode=mode,
                    width=width,
                    model=name,
                    block=b,
                    n=int(test.sum()),
                    train=int(train.sum()),
                    absolute_error=error.sum(),
                )
            )
    return record


def replay(gpu):
    """Refit the diagnostics independently for each preparation."""
    with ZipFile(DATA / "source-data.zip") as z:
        days = {day: read(z, f"202402{day}.csv") for day in (23, 28)}
    records = []
    for day, d in days.items():
        for mode in ["complete", "recorded", "upper"]:
            for width in [60, 90, 120]:
                records.extend(evaluate(d, day, mode, width))
    blocks = pl.DataFrame(records)
    d = days[23]
    elapsed = d["sec"].to_numpy() - START
    valid = (d["valid"] & d["up"] & d["s"].is_between(1.32, 1.47)).to_numpy()
    train = (
        valid
        & (elapsed >= elapsed[0] + 10)
        & (
            (elapsed < -30)
            | ((elapsed > 94) & (elapsed < 289))
            | (elapsed > 354)
        )
    )
    y = d["large"].to_numpy() * 0.06 / d["flow"].to_numpy() - d["bg"].to_numpy()
    timing = gpu.join(
        d.select("sec").with_columns(
            pl.Series("observed", y),
            *[
                pl.Series(k, predict(x, y, train))
                for k, x in features(d).items()
            ],
        ),
        on="sec",
        validate="1:1",
    ).sort("sec")
    np.testing.assert_equal(timing.height, 17)
    return timing, blocks


if __name__ == "__main__":
    with ZipFile(DATA / "figure-data.zip") as z:
        ref = read(z, "timing.csv")
        timing, blocks = replay(ref.select("sec", "^.*_(512|1024)$"))
        np.testing.assert_allclose(
            timing.to_numpy(), ref.to_numpy(), rtol=0, atol=1e-8
        )
        saved = read(z, "blocks.csv")
        np.testing.assert_equal(
            True,
            saved.drop("absolute_error").equals(blocks.drop("absolute_error")),
        )
        np.testing.assert_allclose(
            saved["absolute_error"],
            blocks["absolute_error"],
            rtol=0,
            atol=1e-7,
        )
    for label, part in [
        ("Fit", timing[:6]),
        ("Second burst", timing[6:11]),
        ("Dip", timing[11:]),
    ]:
        print(label, part.select("observed", "mean_1024", "history").mean())
    print(
        blocks.filter(pl.col("width") == 90)
        .group_by("day", "mode", "model")
        .agg(
            pl.col("n").sum(),
            (pl.col("absolute_error").sum() / pl.col("n").sum()).alias("mae"),
        )
        .sort("day", "mode", "model")
        .rows()
    )
