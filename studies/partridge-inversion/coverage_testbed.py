"""Score equal-tailed intervals before rounding any droplet counts."""

import numpy as np
import polars as pl
from budget import category, channels, cols, cost, errs, quantile
from parcel import P, params, table
from scipy.special import softmax


def smooth():
    """Subtract the matched volume-proportional control at each retention."""
    bank = pl.read_csv(P / "bank.csv")
    ref = bank.filter(pl.col("u") < 0).select(
        "r", pl.col("nd").alias("control")
    )
    return (
        bank.filter(pl.col("u") >= 0)
        .join(ref, on="r", validate="m:1")
        .sort("id")
        .with_columns(
            (pl.col("nd") - pl.col("control")).alias("delta"),
            pl.col("ccn10").alias("cc10"),
        )
    )


def score(library, obs, truth, ix):
    """Weight histories by their Gaussian observation likelihood."""
    x = library.select([cols[j] for j in ix]).to_numpy() / errs[ix]
    weights = softmax(-0.5 * cost(x, obs[:, ix] / errs[ix]), axis=1)
    change = library["delta"].to_numpy()
    lo, hi = [quantile(weights, change, p) for p in (0.05, 0.95)]
    prob = weights @ np.eye(3)[category(change)]
    label = category(truth)
    return pl.DataFrame(
        dict(
            case=np.arange(len(truth)),
            delta=truth,
            lo=lo,
            hi=hi,
            hit=prob.argmax(1) == label,
            brier=((prob - np.eye(3)[label]) ** 2).sum(1),
        )
    )


def omit_profiles(wide, test, obs):
    """Remove one profile per fit while preserving contrast probabilities."""
    # Zero contrast reuses the same parcel run for all profiles. Recover
    # the original design labels so each omission removes 147 zero rows.
    labels = np.array([x[3] for x in params(True)])
    assert np.array_equal(wide["draw"].to_numpy(), np.arange(len(labels)))
    held = np.array([x[3] for x in params(False)])
    assert np.array_equal(test["shape"].to_numpy(), held)
    rows = []
    for omitted in range(4):
        library = wide.filter(labels != omitted)
        assert library.height == 1323 and (library["a"] == 0).sum() == 441
        assert library.filter(
            (pl.col("a") != 0) & (pl.col("shape") == omitted)
        ).is_empty()
        limits = score(library, obs, test["delta"].to_numpy(), channels["size"])
        rows.append(
            limits.select(
                "case",
                pl.Series("profile", held),
                pl.lit(omitted).alias("omitted"),
                "lo",
                "hi",
            )
        )
    return pl.concat(rows)


def compare(wind=False):
    """Hold test cases and noise fixed across all applicable models."""
    if wind:
        test = pl.read_csv(P / "windtest.csv").sort("id")
        libraries = {"variable": pl.read_csv(P / "wind.csv").sort("id")}
        noise = np.random.default_rng(8080).normal(size=(192, 4))
    else:
        test = table("test")
        wide = table("train")
        libraries = {
            "smooth": smooth(),
            "zero": wide.filter(pl.col("a") == 0),
            "wide": wide,
        }
        noise = np.random.default_rng(4511).normal(size=(192, 6))[
            :, [0, 1, 2, 5]
        ]
    assert test.height == 192 and test["water_err"].max() < 1e-7
    obs = test.select(cols).to_numpy() + noise * errs
    if not wind:
        omit_profiles(wide, test, obs).write_csv(P / "profiles.csv")
    output = []
    for name, lib in libraries.items():
        for channel, ix in channels.items():
            if name == "smooth" and 3 in ix:
                continue
            frame = score(lib, obs, test["delta"].to_numpy(), ix)
            output.append(
                frame.with_columns(model=pl.lit(name), channel=pl.lit(channel))
            )
    return pl.concat(output)


if __name__ == "__main__":
    data = pl.concat([compare(), compare(True)])
    data.write_csv(P / "intervals.csv")
    print(
        data.group_by("model", "channel")
        .agg(
            pl.col("delta")
            .is_between(pl.col("lo"), pl.col("hi"))
            .sum()
            .alias("covered"),
            (pl.col("hi") - pl.col("lo")).mean().alias("width"),
            pl.col("hit").mean(),
            pl.col("brier").mean(),
        )
        .sort("model", "channel")
    )
