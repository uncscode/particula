"""Verify packaged numbers without recomputing the parcel trajectories."""

from zipfile import ZipFile

import numpy as np
import polars as pl
from scipy.special import ndtr
from replot import DATA, read


def check_grid():
    """Integrate the three published lognormal modes at each edge reading."""
    for row in read("class").iter_rows(named=True):
        step = np.log(row["d65"] / row["d40"]) / 25
        center = row["d40"] * np.exp(10 * step)
        bounds = center * np.exp(np.array([-0.5, 0.5]) * step)
        count = sum(
            number * np.diff(ndtr(np.log(bounds / diameter) / np.log(width)))[0]
            for number, diameter, width in [
                (1000, 16, 1.6),
                (800, 68, 2.16),
                (0.72, 920, 2.2),
            ]
        )
        np.testing.assert_allclose(
            [center, count], [row["d50"], row["class50"]]
        )
    paper = read("anchor").filter(order="falling", cycle=3, so2=2).sort("hno3")
    np.testing.assert_allclose(paper["n"], [264.957, 269.202], atol=0.001)
    np.testing.assert_allclose(paper["whole"], [264.894, 264.894], atol=0.001)
    for dose, expected in [
        (0, [3.741, 179.28, 3.06, 1.32]),
        (1, [3.276, 172.26, 7.17, 1.56]),
    ]:
        classes = read(f"boundary-{dose}ppb").sort("initial_nm")
        nearest = (classes["initial_nm"] - 97.01).abs().arg_min()
        np.testing.assert_allclose(
            classes["initial_nm"][nearest - 1 : nearest + 1],
            [93.82, 97.01],
            atol=0.005,
        )
        np.testing.assert_allclose(
            [
                classes["sulfate_mol_per_particle_after_two"][nearest] * 1e17,
                classes["dry_nm_after_two"][nearest],
                classes["wet_um_third_top"][nearest],
                classes["wet_um_third_top"][nearest - 1],
            ],
            expected,
            atol=0.005,
        )
    for n, limits in [(33, [0, 22.90]), (160, [4.69, 9.41])]:
        q = read("edges" + str(n))
        np.testing.assert_allclose(q["shift"], np.arange(8) / 8)
        np.testing.assert_allclose(
            [q["whole"].min(), q["whole"].max()], limits, atol=0.01
        )


def check_pairs():
    """Count declines with both denominators and check each sensitivity run."""
    d = read("broad")
    assert d["id"].to_list() == list(range(512))
    for i in (1, 2, 3):
        assert (d[f"n{i}_1"] > d[f"n{i}_0"]).all()
    for h in [0, 1]:
        # Wet-size sorting changes the summation order when all activate.
        assert (d[f"tot4_{h}"] + 1e-12 >= d[f"n4_{h}"]).all()
    loss = d["n4_1"] < 0.97 * d["n4_0"]
    fraction = d["n4_1"] / d["tot4_1"] < 0.97 * d["n4_0"] / d["tot4_0"]
    assert (loss.sum(), fraction.sum(), (fraction & loss).sum()) == (66, 79, 66)
    assert (d["ratio"] < 1).sum() == 305
    assert round(d["ratio"].filter(loss).max(), 3) == 0.466
    assert (d["smax4_1"] < d["smax4_0"]).all()
    assert (fraction & (d["n4_1"] > d["n4_0"])).sum() == 9
    for threshold, count, upper in [
        (0, 71, 0.518),
        (5, 63, 0.349),
        (10, 44, 0.233),
    ]:
        declines = d["n4_1"] < (1 - threshold / 100) * d["n4_0"]
        assert declines.sum() == count
        assert round(d["ratio"].filter(declines).max(), 3) == upper
    off = read("off")
    assert off["id"].n_unique() == off.height == 35
    assert set(off["id"]) <= set(d["id"].filter(loss))
    assert (off["n4_1"] < 0.97 * off["n4_0"]).all()
    ref = read("refine")
    assert ref.height == ref.unique(["id", "test"]).height == 60
    for _, group in ref.group_by("test"):
        ids = set(group.filter(pl.col("n4_1") < 0.97 * pl.col("n4_0"))["id"])
        assert len(ids) == 14 and ids == set(group["id"]) & set(
            d["id"].filter(loss)
        )


def screening_ids(d):
    """Reapply the three inclusive criteria before looking at later clouds."""
    assert d.height == 1536 and sorted(d["id"]) == list(range(1536))
    return set(
        d.filter(
            pl.col("N_obs").is_between(152, 272),
            pl.col("pH").is_between(3.6, 5.3),
            pl.col("gain").is_between(0.23, 0.72),
        )["id"]
    )


def check_acidity():
    """Compare the full first-cloud screen and the separate cycle tests."""
    old = read("screen").sort("id")
    new = read("endpoint-screen").sort("id")
    original, updated = screening_ids(old), screening_ids(new)
    print("Dropped IDs", sorted(original - updated))
    print("Added IDs", sorted(updated - original))
    assert len(original) == 49 and original == updated
    for key, low, high, count, added in [
        ("N_obs", 152, 272, 265, set()),
        ("pH", 3.6, 5.3, 729, {27, 227, 368, 393}),
        ("gain", 0.23, 0.72, 346, set()),
    ]:
        criterion = pl.col(key).is_between(low, high)
        before_ids = set(old.filter(criterion)["id"])
        after_ids = set(new.filter(criterion)["id"])
        assert len(before_ids) == count and not before_ids & added
        assert after_ids == before_ids | added
        if added:
            assert (
                new.filter(pl.col("id").is_in(sorted(added)))["N_obs"] > 272
            ).all()
        shift = (new[key] - old[key]).abs()
        print(
            key,
            "absolute change, median and maximum",
            shift.median(),
            shift.max(),
        )

    ph_change = (new["pH"] - old["pH"]).abs()
    selected = ph_change.filter(old["id"].is_in(sorted(original)))
    np.testing.assert_allclose(
        [ph_change.median(), ph_change.max(), selected.max()],
        [0.000293, 0.092704, 0.014688],
        atol=1e-6,
    )
    anchor = (
        read("endpoint-anchor")
        .filter(order="falling", cycle=3, so2=2)
        .sort("hno3")
    )
    np.testing.assert_allclose(anchor["n"].diff()[1], 4.26, atol=0.005)
    pairs = read("endpoint-broad").join(read("broad"), on="id", validate="1:1")
    assert sorted(pairs["id"]) == [10, 203, 263]
    before = pairs["n4_1_right"] - pairs["n4_0_right"]
    after = pairs["n4_1"] - pairs["n4_0"]
    assert (after - before).abs().max() < 0.001
    assert (
        (before < -0.03 * pairs["n4_0_right"])
        == (after < -0.03 * pairs["n4_0"])
    ).all()
    return original


def check_screen():
    """Verify the screen and match every intervention to its own control."""
    ids = check_acidity()
    matched = read("matched")
    assert matched.height == 196
    # Average concentrations within each history before taking ratios.
    means = matched.group_by("id").agg(pl.col("n4_0", "n4_1").mean())
    pooled = set(means.filter(pl.col("n4_1") < 0.97 * pl.col("n4_0"))["id"])
    quarter = matched.filter(ratio=0.25)
    reversed_ids = set(
        quarter.filter(pl.col("n4_1") < 0.97 * pl.col("n4_0"))["id"]
    )
    assert len(pooled) == 1 and pooled <= reversed_ids
    print("Equal-weight losses among 49 histories", sorted(pooled))
    for ratio, loss in [(1.0, 0), (0.5, 0), (0.25, 13), (0.15, 29)]:
        q = read("matched").filter(ratio=ratio).sort("id")
        assert q["id"].to_list() == sorted(ids)
        assert (q["n4_1"] < 0.97 * q["n4_0"]).sum() == loss
        if ratio in (0.25, 0.15):
            faster = q.filter(pl.col("w2") >= 0.03)
            assert (
                faster.height,
                (faster["n4_1"] < 0.97 * faster["n4_0"]).sum(),
            ) == ((22, 6) if ratio == 0.25 else (7, 5))
        if ratio not in (1.0, 0.25):
            continue
        r = read("retain").filter(ratio=ratio)
        assert r.height == 245
        wide = r.pivot(index="id", on="treatment", values="drops").sort("id")
        assert wide["id"].to_list() == sorted(ids)
        expected = (
            [48.7, 44.2, 36.5, 4.3] if ratio == 1 else [11.5, -14.0, -25.7, 8.6]
        )
        names = [
            "acid throughout",
            "gas removed, nitrate kept",
            "gas and nitrate removed",
            "acid only in last cloud",
        ]
        changes = [100 * (wide[k] / wide["no acid"] - 1) for k in names]
        np.testing.assert_allclose(
            [v.median() for v in changes], expected, atol=0.05
        )
        nitrate = changes[1] - changes[2]
        gas = changes[0] - changes[1]
        np.testing.assert_allclose(
            [nitrate.median(), gas.median()],
            [0.22, 0.65] if ratio == 1 else [4.97, 13.83],
            atol=0.005,
        )
        assert (gas < -3).sum() == (0 if ratio == 1 else 3)
        assert (changes[2] > 3).sum() == (49 if ratio == 1 else 2)
        print(
            "Paired nitrate and gas increments",
            ratio,
            nitrate.median(),
            gas.median(),
        )
        error = (changes[0] - 100 * (q["n4_1"] / q["n4_0"] - 1)).abs().max()
        assert error < (0.64 if ratio == 1 else 3.42)
        print("Maximum restart difference (percentage points)", ratio, error)


if __name__ == "__main__":
    with ZipFile(DATA) as archive:
        assert archive.testzip() is None
        for member in archive.namelist():
            frame = read(member[:-4])
            assert not frame.null_count().to_numpy().any()
            assert np.isfinite(
                frame.select(pl.selectors.numeric()).to_numpy()
            ).all()
    check_grid()
    check_pairs()
    check_screen()
    print("Grid, pairs, screen and restart checks passed.")
