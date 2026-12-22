"""Move the decision cutoff with the OD scale and challenge it with noise."""

from pathlib import Path

import numpy as np
import polars as pl
from crossover import setup, si
from repeat import wilson
from scipy.optimize import brentq
from scipy.stats import hypergeom
from visibility import PRIMARY, E, pixels, projection, references

SCALES = ("peak", "four", "jump")


def minima(x, y):
    """Minimize unweighted label error, breaking ties by gap then low cutoff."""
    v = np.unique(x)
    low, high = v[:-1], v[1:]
    cut = (low + high) / 2
    err = ((x[None, :] > cut[:, None]) != y[None, :]).sum(axis=1)
    good = np.flatnonzero(err == err.min())
    return [
        (low[i], cut[i], high[i], err[i], len(good))
        for i in good[np.argsort(-(high - low)[good], kind="stable")]
    ]


def optimal(x, y):
    """Return the widest minimizer, preferring lower scores if tied."""
    return minima(x, y)[0]


def recalibrate(folder, secondary=False):
    """Distinguish matching published index labels from matching fitted R."""
    scores = (
        pl.read_csv(folder / "paper_scores.csv")
        .filter(method="fit", offset=0.0, loss=0.0)
        .filter(pl.col("panel") <= 37)
    )
    v, h = setup(folder)
    for label in ["marked", "area", "omit"]:
        rows = scores
        if label == "marked":
            rows = scores.filter(pl.col("marked").is_not_null())
        elif label == "omit":
            rows = scores.filter(~pl.col("family").is_in(["Hopkins", "oil"]))
        y = (
            rows["marked"].to_numpy() > 0.1
            if label == "marked"
            else rows["r_high"].to_numpy()
        )
        for scale in SCALES:
            x = rows[scale].to_numpy()
            choices = minima(x, y)
            if secondary and len(choices) < 2:
                continue
            low, mid, high, bad, ties = choices[int(secondary)]
            out = np.zeros(len(x), bool)
            for g in set(rows["family"]):
                test = rows["family"].to_numpy() == g
                cut = optimal(x[~test], y[~test])[1]
                out[test] = x[test] > cut

            def crossing(cut, s=scale):
                def threshold_score(f):
                    z = si(f, v, h, 2.0)
                    return min(
                        z[s] - cut, z["aromatic"] - 0.35, z["jump_od"] - 0.05
                    )

                if threshold_score(1 - 1e-7) < 0:
                    return None
                return brentq(threshold_score, 1e-7, 1.0 - 1e-7)

            yield dict(
                target=label,
                scale=scale,
                n=len(x),
                lo=low,
                mid=mid,
                hi=high,
                errors=bad,
                ties=ties,
                left_out=(out != y).sum(),
                false_neg=(y & ~out).sum(),
                false_pos=(~y & out).sum(),
                first=crossing(low),
                cross=crossing(mid),
                last=crossing(high),
            )


def fixed_sites(folder, cuts):
    """Sample the same 29 central sites, including the low-signal rim."""
    rng = np.random.default_rng(771904)
    refs = references(folder)
    r = pixels(200, 0.0)
    r = r[r <= 105]
    np.testing.assert_equal(len(r), 29)
    # Table S2, interpreting 287 to 284 in 13 steps as 278 to 284.
    grid = np.concatenate(
        [
            np.linspace(a, b, n)
            for a, b, n in [
                (278, 284, 13),
                (284.5, 292, 51),
                (292.5, 295.5, 7),
                (295.6, 302, 15),
                (303, 320, 10),
            ]
        ]
    )
    energies = np.r_[[278.0, 285.4, 288.5, 307.0, 320.0], grid[1:]]
    curves = np.array([refs[i] for i in PRIMARY])
    unique, fwd = np.unique(energies, return_inverse=True)
    base = np.array([np.interp(unique, E, x) for x in curves])
    variants = {"fixed": {key: 0.1 for key in SCALES}}
    for aim in ["area", "omit"]:
        variants[aim] = {
            k: v
            for k, v in cuts.filter(target=aim)
            .select("scale", "mid")
            .iter_rows()
        }
    for f in [0.0, 0.1, 0.25]:
        spectrum = projection(200, f, 2.0, "core", r, curves)
        ref_peak = spectrum.max(1)
        shadow = projection(200, f, 2.0, "core", r, base)
        for count in [1024, 4096, 16384]:
            trials = 5000
            store = {}
            for _ in range(50):
                photon = rng.poisson(
                    count * np.exp(-shadow), size=(100, len(r), len(unique))
                )
                blank = rng.poisson(100 * count, size=(100, 1, len(unique)))
                od = (np.log((blank + 0.5) / 100) - np.log(photon + 0.5))[
                    ..., fwd
                ]
                od = od - od[..., :1]
                a, c, g, j = np.moveaxis(od[..., 1:5], -1, 0)
                with np.errstate(all="ignore"):
                    raw = a / j * g * (g - c) / (g + c)
                    mask = (
                        (np.min(od[..., 1:5], -1) > 0)
                        & (j >= 0.05)
                        & (a / j > 0.35 * refs[3][74])
                    )
                    for key, den in [
                        ("peak", ref_peak),
                        ("four", od[..., :5].max(-1)),
                        ("jump", j),
                        ("measured", od.max(-1)),
                    ]:
                        for rule, cut in variants.items():
                            hit = mask & (
                                raw / den
                                > cut["peak" if key == "measured" else key]
                            )
                            store.setdefault((key, rule), []).append(hit)
            for (key, rule), lst in store.items():
                hit = np.vstack(lst)
                b = np.sum(hit, axis=1)
                lo, hi = wilson(np.count_nonzero(b), trials)
                yield dict(
                    f=f,
                    count=count,
                    trials=trials,
                    channels=len(unique),
                    scale=key,
                    rule=rule,
                    any=(b > 0).mean(),
                    low=lo,
                    high=hi,
                    central=hit[:, r == 0].mean(),
                    three=(b >= 3).mean(),
                    sites=b.mean(),
                )


def agreement(folder):
    """Plan a whole-map check conditional on both observed totals."""
    t = pl.read_csv(folder / "flaming.csv").filter(eligible=1)
    n = len(t)
    m = t["soot"].sum()
    for other in [600, 800, 917, 1000, 1200]:
        dist = hypergeom(n, m, other)
        k = np.arange(max(0, m + other - n), min(m, other) + 1)
        equal = n - m - other + 2 * k
        prob = dist.sf(k - 1)
        idx = np.flatnonzero(prob <= 0.05)[0]
        yield dict(
            sites=n,
            initial=m,
            repeat=other,
            expected=(n - m - other + 2 * dist.mean()) / n,
            sd=2 * dist.std() / n,
            first_agreement=equal[idx],
            critical=equal[idx] / n,
            probability=prob[idx],
            previous=prob[idx - 1],
        )
    np.testing.assert_equal([n, m], [1517, 917])


def main(folder):
    """Read labels, recalibrate thresholds and score fresh counting trials."""
    tab = pl.DataFrame(list(recalibrate(folder)))
    tab.write_csv(folder / "recalibrate.csv")
    pl.DataFrame(list(recalibrate(folder, True))).drop(
        "left_out", "false_neg", "false_pos"
    ).write_csv(folder / "tied.csv")
    pl.DataFrame(list(agreement(folder))).write_csv(folder / "agreement.csv")
    pl.DataFrame(list(fixed_sites(folder, tab))).write_csv(
        folder / "site_noise.csv"
    )


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
