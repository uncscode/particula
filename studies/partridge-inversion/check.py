"""Verify the public tables and compute paired case bootstrap intervals."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl

root = Path(__file__).resolve().parents[2]
archive = root / "website/public/study-data/partridge-inversion/figure-data.zip"


def read(name):
    """Reject damaged files and nonfinite numerical results."""
    with ZipFile(archive) as z, z.open(name + ".csv") as f:
        frame = pl.read_csv(f)
    assert frame.null_count().to_numpy().sum() == 0
    assert np.isfinite(frame.select(pl.selectors.numeric()).to_numpy()).all()
    return frame


def paired(label, difference):
    """Resample whole cases, keeping both predictions together."""
    boot = np.random.default_rng(921).choice(
        difference, (10000, len(difference))
    )
    low, high = np.quantile(boot.mean(axis=1), [0.025, 0.975])
    print(f"{label}: {difference.mean():.4f} ({low:.4f}, {high:.4f})")


def interval_score(frame):
    """Return the 90% interval score in cm⁻³, penalizing distance outside the limits."""
    x, lo, hi = frame.select("delta", "lo", "hi").to_numpy().T
    return hi - lo + 20 * np.maximum(0, np.maximum(lo - x, x - hi))


def profile_test(data):
    """Compare each withheld profile with three same-size alternatives."""
    zero = data.filter(model="zero", channel="size").sort("case")
    rows = (
        read("profiles")
        .join(zero.select("case", "delta"), on="case", validate="m:1")
        .sort("case", "omitted")
    )
    assert rows.height == rows.unique(["case", "omitted"]).height == 4 * 192
    assert (rows["lo"] <= rows["hi"]).all()
    assert rows["omitted"].to_list() == list(range(4)) * 192
    same = rows["profile"] == rows["omitted"]
    absent = rows.filter(same)
    assert absent["case"].equals(zero["case"])
    assert (
        rows["profile"].to_list()
        == np.repeat(absent["profile"].to_numpy(), 4).tolist()
    )
    held = interval_score(absent)
    # Average scores within each case before resampling. All three other
    # omissions share the same truth and observation errors.
    control = interval_score(rows.filter(~same)).reshape(192, 3).mean(axis=1)
    restricted = interval_score(zero)
    width = (absent["hi"] - absent["lo"]).to_numpy()
    covered = absent["delta"].is_between(absent["lo"], absent["hi"]).to_numpy()
    assert covered.sum() == 182
    np.testing.assert_allclose(
        [held.mean(), control.mean()], [215.781375, 203.526774], atol=1e-5
    )
    for label in [0, 1, 2, 3, "all"]:
        mask = (
            np.ones(192, bool)
            if label == "all"
            else absent["profile"].to_numpy() == label
        )
        print(
            label,
            "covered",
            covered[mask].sum(),
            "of",
            mask.sum(),
            "width",
            width[mask].mean(),
            "scores (absent, retained, off)",
            held[mask].mean(),
            control[mask].mean(),
            restricted[mask].mean(),
        )
        subset = zero.filter(mask)
        print(
            "shifts off: covered, width, median absolute change",
            subset["delta"].is_between(subset["lo"], subset["hi"]).sum(),
            (subset["hi"] - subset["lo"]).mean(),
            subset["delta"].abs().median(),
        )
        paired("absent minus retained", (held - control)[mask])
        paired("absent minus shifts off", (held - restricted)[mask])


def swap_widths(data):
    """Exchange half-widths for matched cases without changing the centers."""
    off, on = [
        data.filter(model=m, channel="size").sort("case")
        for m in ("zero", "wide")
    ]
    assert off["delta"].equals(on["delta"])
    for centers in (off, on):
        distance = (
            centers["delta"] - (centers["lo"] + centers["hi"]) / 2
        ).abs()
        for widths in (off, on):
            radius = (widths["hi"] - widths["lo"]) / 2
            print(
                "center, width, covered",
                centers["model"][0],
                widths["model"][0],
                (distance <= radius).sum(),
            )


def compare(data, model, counts):
    """Check paired identities before measuring coverage and score changes."""

    def rows(channel):
        frame = data.filter(model=model, channel=channel).sort("case")
        assert frame["case"].to_list() == list(range(192))
        assert (frame["lo"] <= frame["hi"]).all()
        return frame

    bulk, size = rows("bulk"), rows("size")
    assert bulk["delta"].equals(size["delta"])
    hits = [
        ((t["lo"] <= t["delta"]) & (t["delta"] <= t["hi"]))
        .to_numpy()
        .astype(int)
        for t in (bulk, size)
    ]
    assert tuple(a.sum() for a in hits) == counts
    paired(model + " coverage, share minus bulk", hits[1] - hits[0])
    print(
        model, "lost", sum(hits[0] > hits[1]), "gained", sum(hits[0] < hits[1])
    )
    before, after = interval_score(bulk), interval_score(size)
    print(model, "mean interval scores", before.mean(), after.mean())
    paired(model + " interval score, share minus bulk", after - before)
    paired(
        model + " Brier, share minus bulk",
        (size["brier"] - bulk["brier"]).to_numpy(),
    )
    if model in ("wide", "variable"):
        near = rows("near")
        assert near["delta"].equals(size["delta"])
        paired(
            model + " Brier, counter minus share",
            (near["brier"] - size["brier"]).to_numpy(),
        )


if __name__ == "__main__":
    intervals = read("intervals")
    assert (
        intervals.unique(["model", "channel", "case"]).height
        == intervals.height
        == 14 * 192
    )
    for model, counts in {
        "smooth": (144, 79),
        "zero": (111, 61),
        "wide": (184, 187),
        "variable": (176, 173),
    }.items():
        compare(intervals, model, counts)
    swap_widths(intervals)
    profile_test(intervals)
    for b, target in [(160, [-151, 101]), (320, [-147, 101])]:
        group = read("pair").filter(b=b).sort("a")
        assert group["water_err"].max() < 1e-7
        for key in ("nitrate", "share", "cc10"):
            assert np.ptp(group[key].to_numpy()) < 1e-10
        change = group["nd"].to_numpy() - group["nd"][1]
        np.testing.assert_array_equal(np.rint(change[[0, 2]]), target)
    assert read("reference")["error"].abs().max() < 0.03
    for env, expected in [("marine", -0.62), ("polluted", -0.71)]:
        rho = read("rough").filter(env=env, likelihood="numerical error added")[
            "rho"
        ]
        assert len(rho) == 8 and round(rho.median(), 2) == expected
        print(env, rho.min(), rho.median(), rho.max())
    decisions = read("scarce_decision").filter(learned="network")
    assert decisions.height == 28 and not decisions["win"].any()
    assert decisions["loss"].sum() == 6

    fixed = read("fixed")
    assert (
        fixed.unique(["channel", "n", "conventional"]).height
        == fixed.height
        == 56
    )
    gp = fixed.filter(conventional="emulator")
    direct = fixed.filter(conventional="table")
    assert gp.filter(n=32)["lo"].min() > 0
    assert direct.filter(n=32)["hi"].max() < 0
    later = gp.filter(pl.col("n") >= 128)
    assert later["lo"].max() <= 0 <= later["hi"].min()
    for key in ("emulator", "table"):
        d = fixed.filter(conventional=key).sort("channel", "n")
        print(key, "qualifying cells", d["win"].sum())
