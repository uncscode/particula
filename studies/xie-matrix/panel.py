"""Out-of-marker comparison on common formulas from different deposits."""

from collections import Counter
from itertools import combinations

import numpy as np
import polars as pl
from scipy.stats import rankdata
from sheridan import R, scale


def eligible(rows):
    """Same 13 deposits. Keep non-marker CHO formulas found at least twice."""
    records = list(rows)
    names = {
        r["B"]
        for r in records
        if r.get("E") == "C6H10O5" and r["B"][0] in "BWF"
    }
    assert len(names) == 13
    common = [
        r
        for r in records
        if int(r["sheet_row"]) not in (203, 208)
        and r.get("B") in names
        and "N" not in r["E"]
        and r["E"] != "C6H10O5"
    ]
    totals = Counter(r["E"] for r in common)
    assert len({(r["B"], r["E"]) for r in common}) == len(common)
    data = []
    for r in common:
        if totals[r["E"]] < 2:
            continue
        ratio = int(r["F"]) + int(r["G"]) / 4 - int(r["I"]) / 2
        ref = np.log10(101325 * 0.21 / ratio)
        diff = float(r["AA"]) - ref
        margin = diff + float(r["Z"]) * 1000 / R / np.log(10) * (
            1 / 298 - 1 / 623
        )
        data.append(
            dict(
                sample=r["B"],
                row=int(r["sheet_row"]),
                formula=r["E"],
                log_c=float(r["AB"]),
                mw=float(r["J"]),
                h=float(r["Z"]),
                log_p=float(r["AA"]),
                xi=float(r["K"]),
                ref=ref,
                mass_proxy=float(r["K"]) * float(r["J"]),
                allowed=bool(diff <= 0 <= margin),
            )
        )
    return pl.DataFrame(data)


def common_panel(panel, x):
    """Compare signs and partitioning on the same formulas, without levoglucosan."""
    marker = dict(x.select("sample", "log_c").iter_rows())
    metrics = []
    for a, b in combinations(marker, 2):
        both = (
            panel.filter(pl.col("sample") == a)
            .join(
                panel.filter(pl.col("sample") == b),
                on="formula",
                validate="1:1",
                suffix="_b",
            )
            .sort("formula")
        )
        for subset in ("all", "within"):
            s = (
                both
                if subset == "all"
                else both.filter(pl.col("allowed") & pl.col("allowed_b"))
            )
            if not s.height:
                continue
            left_values, r = (s[k].to_numpy() for k in ("log_c", "log_c_b"))
            w = (
                sum(
                    s[k].to_numpy() / s[k].sum()
                    for k in ("mass_proxy", "mass_proxy_b")
                )
                / 2
            )
            d = r - left_values
            delta = marker[b] - marker[a]
            row = dict(
                a=a,
                b=b,
                subset=subset,
                n=len(d),
                marker=delta,
                median=np.median(d),
                mad_zero=np.median(np.abs(d)),
                spread=np.median(np.abs(d - np.median(d))),
                marker_error=np.median(np.abs(d - delta)),
                lower=int(sum(d < 0)),
                decade=int(sum(abs(d) > 1)),
                cross11=int(
                    sum((left_values - np.log10(11)) * (r - np.log10(11)) < 0)
                ),
            )
            for mass in [5, 10]:
                f = mass / (mass + 10**left_values)
                g = mass / (mass + 10**r)
                for key, val in dict(
                    mean_abs=np.mean(abs(f - g)),
                    median_abs=np.median(abs(f - g)),
                    changed=int(sum(abs(f - g) >= 0.25)),
                    equal_a=f.mean(),
                    equal_b=g.mean(),
                    proxy_a=w @ f,
                    proxy_b=w @ g,
                ).items():
                    row[f"{key}_{mass}"] = val
            metrics.append(row)
    return pl.DataFrame(metrics)


def association(pairs, x):
    """Whole-label permutations preserve the dependence of shared endpoints."""
    values = x["log_c"].to_numpy()
    names = x["sample"].to_list()
    rng = np.random.default_rng(317021)
    perm = np.vstack([values] + [rng.permutation(values) for _ in range(5000)])
    rows = []
    for subset in ("all", "within"):
        eligible_pairs = pairs.filter(
            (pl.col("subset") == subset) & (pl.col("n") >= 10)
        )
        i, j = (
            [names.index(k) for k in eligible_pairs[key]] for key in ("a", "b")
        )
        dx = abs(perm[:, j] - perm[:, i])
        rank = rankdata(dx, axis=1)
        rank -= rank.mean(axis=1, keepdims=True)
        for key in ("mad_zero", "mean_abs_5"):
            y = rankdata(eligible_pairs[key].to_numpy())
            y -= y.mean()
            rho = rank @ y / np.linalg.norm(rank, axis=1) / np.linalg.norm(y)
            rows.append(
                dict(
                    panel=subset,
                    metric=key,
                    n=len(i),
                    rho=rho[0],
                    random_low=np.quantile(rho[1:], 0.025),
                    random_high=np.quantile(rho[1:], 0.975),
                    as_large=int(sum(abs(rho[1:]) >= abs(rho[0]))),
                )
            )
    return pl.DataFrame(rows)


def extract(rows, x):
    """Keep aggregate evidence for the screen and the exact W1c/F11 panel."""
    raw = eligible(rows)
    pairs = common_panel(raw, x)
    s = raw.filter(pl.col("sample").is_in(["W1c", "F11"]))
    s = s.filter(pl.col("formula").is_duplicated()).sort("sample", "formula")
    assert s.height == 88
    return {"panel_summary": pairs, "matched_formulas": s}


def trace_history(
    table,
    initial,
    mode,
    steps,
    temp=298.0,
    factor=1.0,
    alpha=1.0,
    rate=0.43,
    hours=3.0,
    gas_free=False,
):
    """Independent dilute tracers, prescribed host mass, no chemical feedback."""
    import particula as par
    from scipy.constants import Avogadro

    k = (
        10 ** table["log_c"].to_numpy()
        * scale(temp, table["h"].to_numpy())
        * factor
    )
    mass = table["mw"].to_numpy()
    if mode == "fixed":
        mass = np.full_like(mass, 162.14)
    diff = (
        1e-5 * np.sqrt(162.14 / mass)
        if mode == "speed"
        else np.full_like(mass, 1e-5)
    )
    diff *= (temp / 298) ** 1.75
    radius = np.full_like(mass, 1.0e-7)
    speed = par.particles.get_mean_thermal_speed(
        particle_mass=mass * 0.001 / Avogadro, temperature=temp
    )
    kn = par.particles.get_knudsen_number(
        mean_free_path=3 * diff / speed, particle_radius=radius
    )
    beta = par.particles.get_vapor_transition_correction(
        knudsen_number=kn, mass_accommodation=alpha
    )
    single = par.dynamics.get_first_order_mass_transport_k(
        particle_radius=radius,
        vapor_transition=beta,
        diffusion_coefficient=diff,
    )
    g = single * 1.0e-9 / (1300 * (4 * np.pi / 3) * radius**3)
    y0 = np.ones_like(k) if gas_free else initial / (initial + k)
    y = y0.copy()
    dt = hours * 3600 / steps
    for j in range(steps):
        m = initial * np.exp(-rate * (j + 0.5) * dt / 3600)
        target = m / (m + k)
        y = target + (y - target) * np.exp(-dt * g * (m + k))
    return y0, y


def panel_plumes(source):
    """Identify which shared formulas control differences between the two samples."""
    x = source["mixtures"]
    table = source["matched_formulas"]
    check = common_panel(
        table, x.filter(pl.col("sample").is_in(["W1c", "F11"]))
    )
    report = source["panel_summary"]
    for key in ("n", "median", "mad_zero", "changed_5"):
        assert np.allclose(
            check[key],
            report.filter((pl.col("a") == "W1c") & (pl.col("b") == "F11"))[key],
        )
    rows = []
    results = []
    for load in [5.0, 50.0]:
        for mode in ["fixed", "mass", "speed"]:
            init, y = trace_history(table, load, mode, 3840)
            _, half = trace_history(table, load, mode, 1920)
            assert np.max(abs(y / init - half / init)) < 0.00025
            values = table.with_columns(
                pl.Series("start", init),
                pl.Series("end", y),
                pl.Series("retention", y / init),
                pl.lit(load).alias("initial"),
                pl.lit(mode).alias("mode"),
            )
            if mode == "mass":
                rows.append(
                    values.select(
                        "initial",
                        "formula",
                        "sample",
                        "start",
                        "end",
                        "retention",
                    )
                )
            a = values.filter(pl.col("sample") == "W1c")
            b = values.filter(pl.col("sample") == "F11")
            assert a["formula"].equals(b["formula"])
            w = (
                sum(
                    t["mass_proxy"].to_numpy() / t["mass_proxy"].sum()
                    for t in (a, b)
                )
                / 2
            )
            for weighting, q in [
                ("equal", np.ones(len(w)) / len(w)),
                ("pooled_signal", w),
                ("own_signal", w),
            ]:
                qa, qb = (
                    [
                        t["mass_proxy"].to_numpy() / t["mass_proxy"].sum()
                        for t in (a, b)
                    ]
                    if weighting == "own_signal"
                    else (q, q)
                )
                vapors = [
                    weight @ (1 / t["start"].to_numpy() - 1)
                    for weight, t in [(qa, a), (qb, b)]
                ]
                for basis in ("total", "particle", "fraction"):

                    def ratio(t):
                        if basis == "total":
                            return t["end"].to_numpy(), np.ones(len(t))
                        if basis == "particle":
                            return t["retention"].to_numpy(), np.ones(len(t))
                        return t["end"].to_numpy(), t["start"].to_numpy()

                    va, za = ratio(a)
                    vb, zb = ratio(b)
                    v1 = qa @ va / (qa @ za)
                    v2 = qb @ vb / (qb @ zb)
                    sa = qa * (1 - np.eye(len(q)))
                    sb = qb * (1 - np.eye(len(q)))
                    gaps = sb @ vb / (sb @ zb) - sa @ va / (sa @ za)
                    imin = int(gaps.argmin())
                    imax = int(gaps.argmax())
                    results.append(
                        dict(
                            initial=load,
                            mode=mode,
                            weighting=weighting,
                            basis=basis,
                            w1c=v1,
                            f11=v2,
                            gas_w=vapors[0],
                            gas_f=vapors[1],
                            gap=v2 - v1,
                            loo_min=gaps[imin],
                            loo_max=gaps[imax],
                            omit_min=a["formula"][imin],
                            omit_max=a["formula"][imax],
                        )
                    )
    return {
        "panel_association": association(report, x),
        "panel_plumes": pl.concat(rows),
        "panel_means": pl.DataFrame(results),
    }


def targets(source):
    """Rank putative follow-up measurements. No claim of chemical identification."""
    t = source["matched_formulas"]
    tags = ("W1c", "F11")
    lg = source["mixtures"].filter(pl.col("sample").is_in(tags))
    add = lg.select(
        "sample",
        pl.lit("C6H10O5").alias("formula"),
        "log_c",
        pl.col("mass_Da").alias("mw"),
        pl.col("h_kj_mol").alias("h"),
    )
    table = pl.concat([t.select(add.columns), add]).sort("sample", "formula")

    def scenarios():
        for factor in (
            0.001,
            13 / 10**4.07,
            0.01,
            0.1,
            1.0,
            10.0,
            100.0,
            1000.0,
        ):
            yield "scale", dict(factor=factor)
        for temp in (288.0, 308.0):
            yield "temperature", dict(temp=temp)
        for alpha in (0.01, 0.1):
            yield "kinetics", dict(alpha=alpha)
        yield "gas_free", dict(gas_free=True)
        yield "slower", dict(rate=0.09)
        yield "short", dict(hours=1.0)

    records = []
    for load in (5.0, 50.0):
        for kind, params in scenarios():
            start, y = trace_history(table, load, "mass", 3840, **params)
            w, f = [table["sample"].to_numpy() == k for k in tags]
            ab = table.filter(pl.Series(w))["formula"].to_list()
            assert ab == table.filter(pl.Series(f))["formula"].to_list()
            p = y / start
            for label, values in (("per_total", y), ("per_particle", p)):
                diff = values[f] - values[w]
                rank = rankdata(-abs(diff), method="min")
                for name in (
                    "C16H14O4",
                    "C6H10O5",
                    ab[int(np.argmax(abs(diff)))],
                ):
                    ix = ab.index(name)
                    records.append(
                        dict(
                            initial=load,
                            case=kind,
                            temperature=params.get("temp", 298.0),
                            factor=params.get("factor", 1.0),
                            alpha=params.get("alpha", 1.0),
                            basis=label,
                            formula=name,
                            w1c=values[w][ix],
                            f11=values[f][ix],
                            difference=diff[ix],
                            rank=int(rank[ix]),
                        )
                    )
    return pl.DataFrame(records).unique(maintain_order=True)
