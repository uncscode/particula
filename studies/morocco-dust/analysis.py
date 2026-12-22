"""Rebuild chamber and delivery contrasts from data and exit counts."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
from scipy.optimize import brentq
from scipy.stats import binom, poisson

DATA = (
    Path(__file__).resolve().parents[2]
    / "website/public/study-data/morocco-dust"
)
PATHS = 8 * 262144


def read(name, archive="source-data"):
    """Read the named table, without unpacking the archive."""
    with ZipFile(DATA / f"{archive}.zip") as z, z.open(f"{name}.csv") as stream:
        return pl.read_csv(stream)


def power(a, b, volume):
    """Two-sided conditional rate test averaged over Poisson count totals."""
    mean = volume * (a + b)
    lo, hi = poisson.ppf([1e-11, 1 - 1e-11], mean).astype(int)
    n = np.arange(lo, hi + 1)
    threshold = binom.ppf(0.025, n, 0.5).astype(int) - 1
    p = a / (a + b)
    reject = binom.cdf(threshold, n, p) + binom.sf(n - threshold - 1, n, p)
    return poisson.pmf(n, mean) @ reject


def bounds():
    """One intact grain can supply at most one primary freezing event."""
    for row in read("chamber").iter_rows(named=True):
        area = row["area_um2_cm3"]
        ice = row["ns_m2inv"] * area * 1e-12
        share = row["bar"]
        np.testing.assert_(
            abs(100 * ice / row["dust_cm3"] / row["active_pct"] - 1) < 0.06
        )
        cases = [
            ("bar", share, ice),
            ("legend", row["legend"], ice),
            ("scale", share, 0.6 * ice),
        ]
        if row["low_px"] is not None:
            low = row["dust_cm3"] * 0.01 * 10 ** ((147 - row["low_px"]) / 130)
            cases.append(("whisker", share, low))
        for case, fraction, total in cases:
            cap = fraction * area / (np.pi * 10**2)
            cut = total - cap
            uniform = total * (1 - fraction)
            yield dict(
                run=row["run"],
                case=case,
                area_fraction=fraction,
                ice_cm3=total,
                cap_cm3=cap,
                max_fraction=cap / total,
                cut_min_cm3=cut,
                uniform_cm3=uniform,
                gap_cm3=cut - uniform,
                shared_gap_cm3=10 * (np.exp(-uniform / 10) - np.exp(-cut / 10)),
            )


def activity():
    """Fit a conditional activity to the run 16 number, area and ice totals."""
    row = read("chamber").filter(pl.col("run") == 16).row(0, named=True)
    area = row["area_um2_cm3"] * 1e-6
    number = row["dust_cm3"] * 1e6
    spectrum = read("spectrum")
    d = spectrum["d_m"].to_numpy()
    grain = np.pi * d**2
    weights = spectrum["ds_dlogd"].to_numpy()
    weights = weights / weights.sum()
    fine = d < 2.5e-6

    def counts(exponent):
        fractions = weights.copy()
        fractions[fine] *= (d[fine] / 1e-6) ** exponent
        fractions[fine] *= weights[fine].sum() / fractions[fine].sum()
        return area * fractions / grain

    tilt = brentq(lambda x: counts(x).sum() / number - 1, -10, 10)
    n = counts(tilt)
    np.testing.assert_(np.isclose(n @ grain, area, atol=0, rtol=1e-10))
    np.testing.assert_(np.isclose(n.sum(), number, rtol=1e-10))
    target = row["ns_m2inv"] * area
    root = brentq(
        lambda x: n @ (-np.expm1(-np.exp(x) * grain)) / target - 1, 0, 60
    )
    return np.exp(root)


def diameters():
    """Geometric bin means in µm, then a hypothetical coarse tail."""
    return np.r_[read("bins")["mean_um"].to_numpy(), 35.0]


def delivery(hits):
    """Pair transport cases within each start before taking medians."""
    releases = read("releases")
    np.testing.assert_(releases.height == hits.height == 70)
    np.testing.assert_(releases["seed_index"].equals(hits["seed_index"]))
    flux = releases.select("^flux_.*$").to_numpy()
    passage = hits.select("^hits_.*$").to_numpy() / PATHS
    np.testing.assert_(np.all((passage >= 0) & (passage <= 1)))
    np.testing.assert_(np.all(np.diff(passage, axis=1) <= 0))
    d = diameters()
    g = np.pi * (d * 1e-6) ** 2
    freeze = -np.expm1(-activity() * g)
    for tail in (0.0, 0.10):
        q = np.column_stack((flux, tail * (flux @ g[:-1]) / g[-1]))
        fraction = (q * passage) @ g / (q @ g)
        for midpoint in (0, 5, 6, 8):
            eligible = q * freeze / (1 + (midpoint / d) ** 4)
            selective = (eligible * passage).sum(axis=1)
            uniform = eligible.sum(axis=1) * fraction
            yield pl.DataFrame(
                dict(
                    start_s=releases["start_s"],
                    extra_area=tail,
                    midpoint_um=midpoint,
                    selective=selective,
                    uniform=uniform,
                    gap=selective - uniform,
                )
            )


def check_overlap():
    """Match microscopy to release intervals and later wind records."""
    starts = read("releases")["start_s"].to_numpy()
    exposures = read("exposures")
    origin = np.datetime64("2019-09-04T00:00:00")
    a, b = [
        (exposures[col].to_numpy().astype("datetime64[s]") - origin)
        / np.timedelta64(1, "s")
        for col in ("start_time", "stop_time")
    ]
    for shift in (0, 450, 900):
        t = starts[:, None] - shift
        np.testing.assert_(not ((t < b) & (t + 900 > a)).any())
        later = ((t < b) & (t + 21600 > a)).any(axis=0)
        np.testing.assert_(
            exposures["ID"].filter(pl.Series(later)).to_list()
            == ["BUF_008", "BUF_010", "BUF_012", "BUF_014"]
        )


if __name__ == "__main__":
    check_overlap()
    chamber = pl.DataFrame(bounds())
    scores = pl.concat(delivery(read("hits", "figure-data")))
    for name, table in (("bounds", chamber), ("delivery", scores)):
        saved = read(name, "figure-data")
        for key in table.columns:
            if table[key].dtype.is_numeric():
                np.testing.assert_allclose(
                    table[key], saved[key], rtol=1e-9, atol=1e-8
                )
            else:
                np.testing.assert_(table[key].equals(saved[key]))
    print(chamber)
    print("Fitted activity per m²", activity())
    print(
        scores.group_by("extra_area", "midpoint_um", maintain_order=True).agg(
            pl.col("gap").median(), (pl.col("gap") < 0).sum().alias("negative")
        )
    )
    for case, bias, volume in [
        ("bar", 0, 149),
        ("bar", 0.02, 292),
        ("whisker", 0, 19000),
    ]:
        result = chamber.filter(
            (pl.col("case") == case) & (pl.col("run") == 16)
        ).row(0, named=True)
        a, b = result["cut_min_cm3"], result["uniform_cm3"]
        print(case, bias, volume, power(a * (1 - bias), b * (1 + bias), volume))
