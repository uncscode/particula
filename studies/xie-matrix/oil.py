"""Relative enrichment in the oil before and after concentration, SI Table S1."""

from collections import Counter
from itertools import combinations

import numpy as np
import polars as pl
from order_bounds import audit
from scipy.optimize import minimize
from scipy.special import log_ndtr
from scipy.stats import rankdata
from sheridan import R


def oil_inputs(rows):
    """Select the two oil deposits without assigning identities to isomers."""
    return pl.DataFrame(
        [
            dict(
                E=r["E"],
                B=r["B"],
                sheet_row=int(r["sheet_row"]),
                **{k: int(r[k]) for k in "FGI"},
                **{k: float(r[k]) for k in ("J", "K", "Z", "AA", "AB")},
            )
            for r in rows
            if r.get("B") in ("B1", "B2")
        ]
    )


def initial_data(records):
    """Initial screen independent of detection at the second stage."""
    rows = []
    for r in records:
        if r["B"] != "B1" or r["sheet_row"] in (203, 208):
            continue
        ref = np.log10(0.21 * 101325 / (r["F"] + r["G"] / 4 - r["I"] / 2))
        margin = (
            r["AA"] + r["Z"] * 1000 / R / np.log(10) * (1 / 298 - 1 / 623) - ref
        )
        rows.append(
            dict(
                row=r["sheet_row"],
                formula=r["E"],
                mw=r["J"],
                xi=r["K"],
                h=r["Z"],
                c=r["AB"],
                margin=margin,
                within=bool(margin >= 0 and ref >= r["AA"]),
            )
        )
    return pl.DataFrame(rows)


def oil_data(records, mode="primary"):
    """One row per common formula with a separate audit of one-sided detections."""

    def key(r):
        if mode == "counts":
            return "".join(
                f"{k}{r[i]}" for k, i in zip("CHO", "FGI", strict=True)
            )
        return r["E"]

    counts = Counter((r["B"], key(r)) for r in records)
    oils = {
        code: {
            key(r): r
            for r in records
            if r.get("B") == code and counts[code, key(r)] == 1
        }
        for code in ("B1", "B2")
    }
    assert [len(oils[x]) for x in ("B1", "B2")] == (
        [50, 56] if mode == "counts" else [52, 56]
    )
    data = []
    coverage = []
    for code, other in [("B1", "B2"), ("B2", "B1")]:
        rows = oils[code]
        missing = [
            r for formula, r in rows.items() if formula not in oils[other]
        ]
        coverage.append(
            dict(
                sample=code,
                detected=len(rows),
                unmatched=len(missing),
                frac_unmatched=sum(float(r["K"]) for r in missing),
                mw_mean=sum(
                    float(r["K"]) * float(r["J"]) for r in rows.values()
                ),
                unmatched_mw=sum(
                    float(r["K"]) * float(r["J"]) for r in missing
                ),
            )
        )
    for formula, a in oils["B1"].items():
        if formula not in oils["B2"]:
            continue
        b = oils["B2"][formula]
        if int(a["sheet_row"]) in (203, 208) and mode == "primary":
            continue
        assert (
            abs(float(a["J"]) - float(b["J"])) < 0.005 or mode == "literal"
        ) and "N" not in formula
        h1, h2 = (float(r["Z"]) for r in [a, b])
        c1, c2 = (float(r["AB"]) for r in [a, b])
        v1, v2 = (float(r["K"]) for r in [a, b])
        ref = np.log10(
            0.21
            * 101325
            / (float(a["F"]) + float(a["G"]) / 4 - float(a["I"]) / 2)
        )
        ok = all(
            0
            <= ref - float(r["AA"])
            <= float(r["Z"]) * 1000 / R / np.log(10) * (1 / 298 - 1 / 623)
            for r in (a, b)
        )
        data.append(
            dict(
                formula=formula,
                row1=int(a["sheet_row"]),
                row2=int(b["sheet_row"]),
                mw=float(a["J"]),
                carbon=int(a["F"]),
                ref=ref,
                p1=float(a["AA"]),
                p2=float(b["AA"]),
                h1=h1,
                h2=h2,
                c1=c1,
                c2=c2,
                xi1=v1,
                xi2=v2,
                within=ok,
            )
        )
    return {"oil": pl.DataFrame(data), "oil_coverage": pl.DataFrame(coverage)}


def ranks(x, y):
    """Rank correlation, with deletion bounds as a leverage diagnostic."""

    def rho(a, b):
        return np.corrcoef(rankdata(a), rankdata(b))[0, 1]

    deleted = [rho(np.delete(x, i), np.delete(y, i)) for i in range(len(y))]
    return rho(x, y), min(deleted), max(deleted)


def constraints(t):
    """Test a common escape-rate ordering throughout concentration."""
    results = []
    summary = []
    for subset in ("all", "within"):
        s = t if subset == "all" else t.filter(pl.col("within"))
        log_w = np.log10(s["mw"].to_numpy())
        x, y = (np.log10(s[k].to_numpy()) for k in ("xi1", "xi2"))
        change = y - x
        i, j = np.array(list(combinations(range(len(s)), 2))).T
        for name, variable in [
            ("mass", log_w),
            ("initial", x),
            ("midpoint", (x + y) / 2),
        ]:
            r, low, high = ranks(variable, change)
            results.append(
                dict(
                    subset=subset,
                    n=len(s),
                    name=name,
                    temp=0,
                    exponent=0.0,
                    rho=r,
                    low=low,
                    high=high,
                )
            )
        for exp in [0.0, 1.0, 1.5]:
            # C*, pressure, and pressure times molecular speed at fixed T.
            raw = (
                np.array([s["c1"].to_numpy(), s["c2"].to_numpy()]) - exp * log_w
            )
            h = np.array([s["h1"].to_numpy(), s["h2"].to_numpy()])
            for temp in (278, 298, 333, 423, 523, 623):
                vol = raw + h * 1000 / R / np.log(10) * (1 / 298 - 1 / temp)
                # common temperature conversion drops out of all log differences
                for name, value in zip(("B1", "B2"), vol, strict=True):
                    r, low, high = ranks(value, change)
                    results.append(
                        dict(
                            subset=subset,
                            n=len(s),
                            name=name,
                            temp=temp,
                            exponent=exp,
                            rho=r,
                            low=low,
                            high=high,
                        )
                    )
                for mode, v in [
                    ("fixed", vol),
                    ("range", np.vstack((raw, vol))),
                ]:
                    direction = v[:, i] - v[:, j]
                    gap = np.where(direction[0] >= 0, 1.0, -1.0)
                    separation = (gap * direction).min(axis=0)
                    difference = gap * (change[i] - change[j])
                    for margin in [0.0, 1.0]:
                        mask = separation > margin
                        if not mask.any():
                            continue
                        k = np.argmax(np.where(mask, difference, -np.inf))
                        a, b = (i[k], j[k]) if gap[k] > 0 else (j[k], i[k])
                        summary.append(
                            dict(
                                subset=subset,
                                n=len(s),
                                temp=temp,
                                mode=mode,
                                exponent=exp,
                                margin=margin,
                                ordered=int(mask.sum()),
                                wrong=int(sum(mask & (difference > 0))),
                                twice=int(
                                    sum(mask & (difference > np.log10(2)))
                                ),
                                worst=10 ** difference[k],
                                faster=s["formula"][int(a)],
                                slower=s["formula"][int(b)],
                                min_gap=separation[k],
                            )
                        )
    return {
        "oil_ranks": pl.DataFrame(results),
        "oil_pairs": pl.DataFrame(summary),
    }


def filtered(t, minimum):
    """What information is available from the initial sample alone?"""
    x, y = (np.log10(t[k].to_numpy()) for k in ("xi1", "xi2"))
    change = y - x
    mean = (x + y) / 2
    m = t["mw"].to_numpy()
    c = t["c1"].to_numpy()
    h = t["h1"].to_numpy()
    ref = t["ref"].to_numpy()

    def within(stage, end=623, factor=1.0):
        gap = ref + np.log10(factor) - t["p" + stage].to_numpy()
        return (0 <= gap) & (
            gap
            <= t["h" + stage].to_numpy()
            * 1000
            / R
            / np.log(10)
            * (1 / 298 - 1 / end)
        )

    good = within("1") & within("2")
    assert (good == t["within"].to_numpy()).all()
    masks = {
        "twice_floor": good & (x >= np.log10(2 * minimum)),
        "all": np.ones(len(c), bool),
        "before": within("1"),
        "after": within("2"),
        "both": good,
        "outside": ~good,
        "light": rankdata(m) <= good.sum(),
        "mw250": m <= 250,
        "c13": t["carbon"].to_numpy() <= 13,
        "high_start": x >= -2,
        "high_both": np.minimum(x, y) >= -2,
        "half": within("1", factor=0.5) & within("2", factor=0.5),
        "tenth": within("1", factor=0.1) & within("2", factor=0.1),
        "end673": within("1", 673) & within("2", 673),
        "end773": within("1", 773) & within("2", 773),
    }
    gap = h * 1000 / R / np.log(10)
    rows = []
    for temp in (298, 333, 423, 523, 623):
        vol = c + gap * (1 / 298 - 1 / temp)
        for name, mask in masks.items():
            xx = rankdata(vol[mask])
            yy = rankdata(change[mask])

            def partial(*covariates):
                mat = np.column_stack(
                    [np.ones(len(xx)), *[rankdata(a[mask]) for a in covariates]]
                )
                obs = np.column_stack([xx, yy])
                res = obs - mat @ np.linalg.lstsq(mat, obs, rcond=None)[0]
                return np.corrcoef(res.T)[0, 1]

            r, lo, hi = ranks(vol[mask], change[mask])
            rows.append(
                dict(
                    mask=name,
                    n=int(mask.sum()),
                    temp=temp,
                    rho=r,
                    lo=lo,
                    hi=hi,
                    same=int((mask & good).sum()),
                    given_abundance=partial(x),
                    given_mid=partial(mean),
                    given_mw=partial(m),
                    both_covariates=partial(m, x),
                    speed=np.corrcoef(
                        rankdata(vol[mask] - 1.5 * np.log10(m[mask])), yy
                    )[0, 1],
                )
            )
    return pl.DataFrame(rows)


def subset_reference(t):
    """Uniform subsets for context. Neither masses nor rows are exchangeable."""
    rng = np.random.default_rng(380)
    n = int(t["within"].sum())
    ind = np.argsort(rng.random((5000, len(t))), axis=1)[:, :n]
    change = np.log10(t["xi2"].to_numpy() / t["xi1"].to_numpy())
    y = rankdata(change[ind], axis=1)
    y -= y.mean(axis=1, keepdims=True)
    rows = []
    for temp in (298, 623):
        vol = t["c1"].to_numpy() + t["h1"].to_numpy() * 1000 / R / np.log(
            10
        ) * (1 / 298 - 1 / temp)
        x = rankdata(vol[ind], axis=1)
        x -= x.mean(axis=1, keepdims=True)
        rho = (
            (x * y).sum(axis=1)
            / np.linalg.norm(x, axis=1)
            / np.linalg.norm(y, axis=1)
        )
        keep = t["within"].to_numpy()
        row = ranks(vol[keep], change[keep])[0]
        rows.append(
            dict(
                temp=temp,
                n=n,
                rho=row,
                lo=np.quantile(rho, 0.025),
                hi=np.quantile(rho, 0.975),
                below=int(sum(rho <= row)),
            )
        )
    return pl.DataFrame(rows)


def censor_fit(pred, lower, upper):
    """Gaussian working model for common observations and one-sided limits."""
    z = (pred - pred.mean()) / pred.std()
    left = np.isneginf(lower)
    right = np.isposinf(upper)
    known = ~(left | right)

    def objective(theta):
        intercept, slope, log_sd = theta
        mu = intercept + slope * z
        sd = np.exp(log_sd)
        return (
            np.sum(((lower[known] - mu[known]) / sd) ** 2 / 2 + log_sd)
            - log_ndtr((upper[left] - mu[left]) / sd).sum()
            - log_ndtr((mu[right] - lower[right]) / sd).sum()
        )

    opt = minimize(
        objective,
        [0.0, 0.0, 0.0],
        method="L-BFGS-B",
        bounds=[(-20, 20)] * 2 + [(-8, 6)],
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x[1], np.exp(opt.x[2])


def censoring(records):
    """Minima are scenarios for inclusion thresholds, never known limits."""
    keep = {r["E"] for r in records if r["sheet_row"] in (203, 208)}
    keys = sorted({r["E"] for r in records} - keep)
    assert len(keys) == 69
    rows = {r["E"]: r for r in records}
    carbon = np.array([rows[k]["F"] for k in keys])
    oxygen = np.array([rows[k]["I"] for k in keys])
    mass = np.array([rows[k]["J"] for k in keys])
    li = (
        (22.66 - carbon) * 0.4481
        - oxygen * 1.656
        + 2 * 0.779 * carbon * oxygen / (carbon + oxygen)
    )
    maps = [
        {r["E"]: r["K"] for r in records if r["B"] == s} for s in ("B1", "B2")
    ]
    x, y = (np.array([a.get(k, np.nan) for k in keys]) for a in maps)
    i, j = np.triu_indices(len(keys), 1)
    output = []
    for multiplier in (1.0, 3.0, 10.0, 100.0, np.inf):
        lo = np.log10(
            np.nan_to_num(y)
            / np.where(np.isnan(x), multiplier * np.nanmin(x), x),
            where=np.isfinite(y) & ((x > 0) | np.isfinite(multiplier)),
            out=np.full(len(y), -np.inf),
        )
        hi = np.log10(
            np.where(np.isnan(y), multiplier * np.nanmin(y), y) / x,
            where=np.isfinite(x),
            out=np.full(len(x), np.inf),
        )
        assert np.all(lo <= hi)
        for key, pred in (("Li", li), ("negative_log_mass", -np.log10(mass))):
            fixed = np.where(lo[i] > hi[j], 1, np.where(lo[j] > hi[i], -1, 0))
            dx = np.sign(pred[i] - pred[j])
            total = np.sum(dx * fixed)
            free = np.sum((dx != 0) & (fixed == 0))
            matched = np.isfinite(x + y)
            if np.isfinite(multiplier):
                slope, sd = censor_fit(pred, lo, hi)
            else:
                slope, sd = censor_fit(pred[matched], lo[matched], hi[matched])
            output.append(
                dict(
                    multiplier=multiplier,
                    predictor=key,
                    n=len(x),
                    pairs=len(dx),
                    free=free,
                    low=(total - free) / len(dx),
                    high=(total + free) / len(dx),
                    slope=slope,
                    residual_sd=sd,
                    floor1=np.nanmin(x),
                    floor2=np.nanmin(y),
                )
            )
    return pl.DataFrame(output)


def coverage(shared, summary):
    """What assigned-mass coverage can a loss-only balance accommodate?"""
    a, b = summary.sort("sample").to_dicts()
    factor = a["mw_mean"] / b["mw_mean"]
    ratio = shared["xi2"].to_numpy() / shared["xi1"].to_numpy()
    row = int(ratio.argmax())
    missing = b["unmatched_mw"] / b["mw_mean"]
    rows = []
    for keep in ["all", "without_largest"]:
        peak = ratio.max() if keep == "all" else np.delete(ratio, row).max()
        for retained in (0.70, 0.75, 0.80):
            # Coverage fraction f2 requires f1 >= f2 times the largest
            # apparent compound growth, and 1-f1 >= B2-only mass.
            growth = retained * factor * peak
            outside = retained * missing
            rows.append(
                dict(
                    keep=keep,
                    retained=retained,
                    ratio=peak,
                    max_growth=growth,
                    assigned_only=missing,
                    max_cover=min(1.0, 1 / (growth + outside)),
                    min_ratio_at70=0.7 * growth / (1 - 0.7 * outside),
                )
            )
    return pl.DataFrame(rows)


def analyze(t):
    """Oil diagnostics, with alternative handling of ambiguous workbook rows."""
    records = t.to_dicts()
    minimum = min(r["K"] for r in records if r["B"] == "B2")
    primary = oil_data(records)
    shared = primary["oil"]
    before = initial_data(records)
    options = []
    for key in ("counts", "literal"):
        frame = oil_data(records, key)["oil"]
        options.append(
            filtered(frame, minimum)
            .filter(
                (pl.col("temp") == 623) & pl.col("mask").is_in(["all", "both"])
            )
            .with_columns(pl.lit(key).alias("keying"))
        )
    results = {
        **primary,
        **constraints(shared),
        **audit(before, shared),
        "oil_screen": filtered(shared, minimum),
        "oil_random": subset_reference(shared),
        "oil_keys": pl.concat(options),
        "oil_censor": censoring(records),
        "oil_mass": coverage(shared, primary["oil_coverage"]),
    }
    results["oil_points"] = shared.select(
        "formula",
        "within",
        (
            pl.col("c1")
            + pl.col("h1") * 1000 / R / np.log(10) * (1 / 298 - 1 / 623)
            + np.log10(298 / 623)
        ).alias("log_c623"),
        (pl.col("xi2") / pl.col("xi1")).log10().alias("change"),
        (pl.col("xi1") >= 2 * minimum).alias("high"),
    )
    return results
