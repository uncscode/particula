"""Refit the local models and verify the screening results."""

from zipfile import ZipFile

import numpy as np
import polars as pl
from replot import DATA
from ridge import ridge


def read(name):
    """Read one compressed result table in its recorded order."""
    with ZipFile(DATA) as archive, archive.open(name + ".csv") as stream:
        return pl.read_csv(stream)


def verify():
    """Test paired differences and denominators independently of plotting."""
    training = read("training")
    features = read("features")
    rows = read("cases")
    np.testing.assert_equal(
        [len(training), len(features), len(rows)], [128, 683, 967]
    )
    np.testing.assert_equal(
        rows.select(
            "dose", "speed", "center", "weight", pl.col("block") != "onset"
        )
        .unique()
        .height,
        967,
    )
    target = training["target"].to_numpy()
    for name, width in (("ordinary", 5), ("guided", 7)):
        fields = training.columns[:width]
        x = training.select(fields).to_numpy()
        test = features.select(fields).to_numpy()
        baseline = x[:, 5] if width == 7 else 0
        offset = test[:, 5] if width == 7 else 0
        predicted = 15295 * np.clip(
            offset + ridge(x, target - baseline, test), 0, 1
        )
        np.testing.assert_allclose(
            predicted - features[name + "_control"].to_numpy(),
            rows[name][:683].to_numpy(),
            atol=1e-8,
            rtol=0,
        )
    for group, losses, misses in [
        (rows[:660], 212, 27),
        (rows[660:683], 5, 0),
        (rows[683:], 63, 0),
    ]:
        large = group.filter((pl.col("reference") < -100) & (pl.col("ccn") > 0))
        np.testing.assert_equal(len(large), losses)
        np.testing.assert_equal((large["guided"] >= 0).sum(), misses)
        np.testing.assert_equal((large["p65"] < 0).sum(), losses)
    for model in ["p33", "p65", "p129", "guided", "ordinary"]:
        dev = rows[:683]
        error = (dev[model] - dev["reference"]).abs()
        np.testing.assert_equal(error.is_finite().sum(), len(dev))
        print(model, "mean and max absolute errors", error.mean(), error.max())
    print(read("pair"))
    print(read("boundary"))


def measured_scores():
    """Compare paired decisions and time equal-height checks at each speed."""
    with (
        ZipFile(DATA.with_name("measured.zip")) as archive,
        archive.open("measured.csv") as stream,
    ):
        data = pl.read_csv(stream)
    keys = ["spectrum", "speed"]
    if data.select(*keys, "grid").unique().height != len(data):
        raise ValueError("Repeated spectrum, speed and grid")
    data = data.with_columns(
        ((pl.col("ccn") > 0) & (pl.col("wet") < -100)).alias("large")
    )
    screen = data.filter(grid="screen").select(
        *keys, predicted="wet", cost="seconds"
    )
    ref = data.filter(grid="reference").join(screen, on=keys, validate="1:1")
    np.testing.assert_equal(len(ref), 8)
    checks = (
        data.filter(pl.col("grid") != "screen")
        .group_by(keys)
        .agg(
            pl.col("large").n_unique().alias("labels"),
            pl.col("grid").n_unique().alias("grids"),
        )
    )
    ref = ref.join(checks, on=keys, validate="1:1").sort(keys)
    np.testing.assert_equal((ref["grids"] >= 2).sum(), 8)
    print(ref.select(*keys, "predicted", "wet", "ccn", "large", "labels"))
    print("Direct seconds", ref["seconds"].sum())
    for label, keep in [
        ("Strict", ref["predicted"] < 0),
        ("Rounded with ties", ref["predicted"].round(1) <= 0),
    ]:
        print(
            label,
            "rechecks",
            keep.sum(),
            "missed large",
            (ref["large"] & ~keep).sum(),
            "seconds",
            ref["cost"].sum() + ref["seconds"].filter(keep).sum(),
        )


if __name__ == "__main__":
    verify()
    measured_scores()
