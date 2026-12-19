"""Check an area-dependent label process against observed radial offsets."""

import numpy as np
import polars as pl
from evidence import DATA, read_table
from inverse import counts
from scipy.optimize import brentq
from scipy.stats import binom

EDGES = np.arange(1, 10) / 10
K = 135


def sharp(tables, source=DATA / "digitizations.zip"):
    """Least large false positives that erase the sign in every flight.

    We keep small labels unchanged. For each count of large positives t,
    use the most favorable marginal group sizes to lower-bound the required
    number of false labels. Try successive numbers until a panel is feasible.
    The lower bound is increasing in t, so further t can then be pruned.
    """

    def read(key):
        return read_table(source, key)

    data = read("bars").filter(pl.col("occupied") == 1)
    for key in ("classes", "ovf2"):
        data = data.join(
            read(key), on=["flight", "j"], how="left", validate="1:1"
        )
    flights = (
        read("flights")
        .join(read("frame"), on="flight")
        .join(read("s2"), on="flight")
    )
    output = []
    for row in tables["count_limits"].iter_rows(named=True):
        f = row["flight"]
        r = flights.filter(flight=f).row(0, named=True)
        p = data.filter(flight=f).sort("j")
        mask = p["j"].to_numpy() >= -8
        small = (p["j"].to_numpy() >= -16) & ~mask
        target = np.array([r[f"b{k}"] for k in range(6)])
        m = row["ovf"]
        upper = row["ec"] + 1
        witness = None
        for t in range(row["large_ec_min"], row["large_ec_max"] + 1):
            e = r["ec"] - t
            lower = max(0, t - e * row["large_max"] // row["small_min"])
            if lower >= upper:
                break
            for i in range(lower, min(t + 1, upper)):
                x = counts(
                    p,
                    r,
                    r["inset_bottom"] - r["inset_top"],
                    pixels=row["pixels"],
                    ovf=(target, m) if m else None,
                    return_classes=True,
                    reversal=(t, i),
                )
                if x is not None:
                    s, large_n = int(x[small].sum()), int(x[mask].sum())
                    assert x[small, 3].sum() == e and x[mask, 3].sum() == t
                    assert (t - i) * s <= e * large_n and (
                        i == 0 or (t - i + 1) * s > e * large_n
                    )
                    upper = i
                    witness = dict(
                        flight=f,
                        pixels=row["pixels"],
                        ovf=m,
                        large_ec=t,
                        small_ec=e,
                        small=s,
                        large=large_n,
                        needed=i,
                    )
                    break
        assert witness is not None
        output.append(witness)
    return pl.DataFrame(output)


def missed_cost(panel):
    """Minimum missed small labels required for each large-label budget."""
    out = np.zeros(K + 1, dtype=int)
    for s, e, large_n, t in panel:
        a = np.arange(K + 1)
        need = np.maximum(
            0, (np.maximum(t - a, 0) * s + large_n - 1) // large_n - e
        )
        out = np.array(
            [np.min(out[: j + 1] + need[j::-1]) for j in range(K + 1)]
        )
    return out


def any_hits(data, kind):
    """Independent Poisson events on the area or volume of each host."""
    d, n, y = (data[k].to_numpy() for k in ["d_nm", "count", "ec"])
    large = data["j"].to_numpy() >= -8
    exposure = {
        "number": np.ones_like(d),
        "disk": np.pi * (d / 2) ** 2 / 35**2,
        "cap": np.pi * (d**3 - 100**3) / (300 * 35**2),
        "volume": (d / 100) ** 3,
    }[kind]
    rate = brentq(
        lambda x: -np.expm1(-x * exposure) @ n - y.sum(), 0, 100, xtol=1e-15
    )
    mean = rate * exposure
    p = -np.expm1(-mean)
    expected = p[large] @ n[large]
    ratio = (y[large].sum() / (exposure[large] @ n[large])) / (
        y[~large].sum() / (exposure[~large] @ n[~large])
    )
    # Given a positive host, at least the single-event cases inherit
    # the uniform tail. Grant every multi-event centroid a zero offset.
    single = np.repeat(mean[large] / np.expm1(mean[large]), y[large])
    return dict(
        rate=rate,
        large=int(y[large].sum()),
        expected=expected,
        ratio=ratio,
        expected_single=single.sum(),
    ), single


def cdf(m, p, y, block=1):
    """Lower tail for independent groups of identical marks plus remainder."""
    full, last = divmod(m, block)
    return (1 - p) * binom.cdf(y // block, full, p) + p * binom.cdf(
        (y - last) // block, full, p
    )


def limit(p, observed, needed, block=1):
    """Invert nine simultaneous lower tails for a component of unknown size."""
    tests = cdf(np.arange(K + 1)[:, None], p, observed, block)
    ok = tests.min(axis=1) > 0.05 / 9
    assert np.all(np.diff(ok.astype(int)) <= 0)
    upper = int(ok.sum() - 1)
    return dict(
        limit=upper,
        edge=float(EDGES[np.argmin(tests[min(K, upper + 1)])]),
        p_min=float(tests[needed].min()),
    )


def single_tail(single, observed):
    """Tail using only isolated uniform events. All others are unrestricted."""
    values = []
    for edge, y in zip(EDGES, observed, strict=True):
        mass = [1.0]
        for t in single * (1 - edge**2):
            mass = np.convolve(mass, [1 - t, t])
        values.append(sum(mass[: y + 1]))
    return min(values)


def opportunities(tables, source=DATA / "digitizations.zip"):
    counts = tables["whole_counts"].filter(pl.col("j") >= -16)
    observed = 136 - np.rint(
        136 * tables["offset"]["p"].to_numpy().cumsum()[:-1]
    ).astype(int)
    assert list(observed) == [127, 113, 96, 67, 46, 21, 9, 1, 0]
    fit = sharp(tables)
    needed = int(fit.filter(pixels=3, ovf=8)["needed"].sum())
    costs = {}
    for pix, ovf in ((3, 8), (3, 0), (4, 0)):
        bounds = tables["count_limits"].filter(pixels=pix, ovf=ovf)
        costs[f"box_{pix}_{ovf}"] = missed_cost(
            [
                (
                    r["small_min"],
                    r["ec"] - r["large_ec_min"],
                    r["large_max"],
                    r["large_ec_min"],
                )
                for r in bounds.iter_rows(named=True)
            ]
        )
    models = []
    for side in ["minimum", "maximum"]:
        panel = tables["relabel"].filter(side=side, allowed=0)
        costs[side] = missed_cost(
            panel.select("small", "small_ec", "large", "large_ec").rows()
        )
        for kind in ("number", "disk", "cap", "volume"):
            points = []
            total = []
            for f in (15, 17, 18, 19, 21, 23):
                info, u = any_hits(counts.filter(flight=f, side=side), kind)
                points.append(u)
                total.append(info)
                models.append(dict(side=side, kind=kind, flight=f, **info))
            models.append(
                dict(
                    side=side,
                    kind=kind,
                    flight=0,
                    **{
                        k: sum(r[k] for r in total)
                        for k in ["large", "expected", "expected_single"]
                    },
                    min_tail=single_tail(np.concatenate(points), observed),
                )
            )

    def add(record):
        n = record["limit"]
        return {**record, **{name: int(v[n]) for name, v in costs.items()}}

    tests = []
    for field, params in [
        ("radius", [1, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6]),
        ("power", [1.25, 1.5, 2, 3, 4]),
        ("cluster", [2, 4, 8, 16, 65]),
        ("extra", [1, 2, 3, 5, 10]),
    ]:
        for value in params:
            alpha = value if field == "radius" else 1.0
            power = value if field == "power" else 1.0
            p = np.maximum(0, 1 - (EDGES / alpha) ** 2) ** power
            y = observed + (value if field == "extra" else 0)
            tests.append(
                add(
                    dict(
                        case=field,
                        value=float(value),
                        **limit(
                            p, y, needed, value if field == "cluster" else 1
                        ),
                    )
                )
            )
    masks = read_table(source, "masks")
    shapes = []
    for (panel, threshold, edge), data in masks.group_by(
        ["panel", "threshold", "edge_nm"], maintain_order=True
    ):
        t = data.select([f"t{j}" for j in range(1, 10)]).to_numpy()
        for name, p in [
            ("equal", t.mean(0)),
            ("area", np.average(t, axis=0, weights=data["size"].to_numpy())),
            ("lower", t.min(0)),
        ]:
            shapes.append(
                add(
                    dict(
                        panel=panel,
                        threshold=threshold,
                        edge_nm=edge,
                        mixture=name,
                        n=data.height,
                        t7=p[6],
                        t8=p[7],
                        **limit(p, observed, needed),
                    )
                )
            )
    return dict(
        reversals=fit,
        opportunities=pl.DataFrame(models, infer_schema_length=None),
        isolated=pl.DataFrame(tests),
        shapes=pl.DataFrame(shapes),
    )
