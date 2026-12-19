"""Constrain pure removal without fitting peaks or interpreting OD as mass."""

from itertools import product

import numpy as np
import polars as pl
from tables import read


def mean_od(trace, limits, shift=0.0):
    """Trapezoidal mean on the digitized grid with linear endpoints."""
    x, y = trace
    lo, hi = np.array(limits) + shift
    assert x[0] <= lo < hi <= x[-1] and np.all(np.diff(x) > 0)
    knots = np.r_[lo, x[(x > lo) & (x < hi)], hi]
    return np.trapezoid(np.interp(knots, x, y), knots) / (hi - lo)


def bounds(trace, w, b, shift, offset):
    """Stress an additive reading error independently on the two means."""
    values = []
    for delta in (-shift, 0, shift):
        near = mean_od(trace, w, delta)
        post = mean_od(trace, b, delta)
        values.extend(
            [
                (near - offset) / (post + offset),
                (near + offset) / (post - offset),
            ]
        )
    return min(values), max(values)


def spectral_limits(archive):
    """Treat temperatures as sample endpoints, never as matched areas."""
    traces = read(archive, "trace")
    sizes = read(archive, "tem")
    prior = read(archive, "prior").with_columns(
        ((pl.col("w") - pl.col("pre")) / (pl.col("b") - pl.col("pre"))).alias(
            "ratio"
        ),
        (pl.col("pre") / pl.col("b")).alias("pedestal"),
    )
    inputs = prior.filter(pl.col("method") == "main")
    low, high = inputs["pedestal"].min(), inputs["pedestal"].max()
    result = []
    offsets = []
    stress = []
    for sample in ["X1", "X2", "X4", "X5"]:
        mask = pl.col("sample") == sample
        line = []
        for t in (25, 389):
            f = traces.filter(mask & (pl.col("temp_c") == t)).sort("energy_ev")
            line.append(f.select("energy_ev", "norm_od").to_numpy().T)
        cold, hot = line
        lo, hi = (
            sizes.filter(mask & (pl.col("temp_c") == 389))
            .select("dmin", "dmax")
            .row(0)
        )
        for name, w, b in [
            ("main", (284.5, 285.6), (310, 319)),
            ("wider", (284.5, 285.9), (310, 319)),
            ("narrow", (284.9, 285.5), (310, 319)),
            ("long_post", (284.5, 285.6), (295, 319)),
            ("tail", (284.5, 285.6), (315, 319)),
            ("gl", (305, 309), (310, 319)),
            ("broad_gl", (303, 311), (310, 319)),
        ]:
            w0, w1 = mean_od(cold, w), mean_od(hot, w)
            b0, b1 = mean_od(cold, b), mean_od(hot, b)
            q0, q1 = w0 / b0, w1 / b1
            for dx, dy in [(0.1, 0.005), (0.2, 0.01)]:
                lower0, upper0 = bounds(cold, w, b, dx, dy)
                lower1, upper1 = bounds(hot, w, b, dx, dy)
                stress.append(
                    dict(
                        sample=sample,
                        window=name,
                        delta_ev=dx,
                        delta_od=dy,
                        w_start=w[0],
                        w_end=w[1],
                        b_start=b[0],
                        b_end=b[1],
                        w0=w0,
                        w1=w1,
                        b0=b0,
                        b1=b1,
                        q0=q0,
                        q1=q1,
                        r=q0 / q1,
                        r_min=lower0 / upper1,
                        r_max=upper0 / lower1,
                    )
                )
            if name != "main":
                continue
            result.append(
                dict(
                    sample=sample,
                    q0=q0,
                    q1=q1,
                    fold=q1 / q0,
                    ceiling=q0 / q1,
                    diameter_limit=(q0 / q1) ** (1 / 3),
                    v_min=lo**3,
                    v_max=hi**3,
                    density_limit=q0 / q1 / lo**3,
                    visible_fraction_limit=q0 / q1 / lo**3,
                    v_min_stress=(lo - 0.015) ** 3,
                )
            )
            if sample != "X2":
                continue
            # p = pre-edge pedestal / total B. g = minimum W/pre for
            # the *lost* material. Test W and pre conservation separately.
            for p0, p1, g in product(
                [*np.linspace(0, 0.5, 51), low, high],
                [0.0, 0.2, 0.4],
                [0.0, 0.5, 0.9, 1.0],
            ):
                a0 = q0 * (1 - p0) + p0
                a1 = q1 * (1 - p1) + p1
                limit = (a0 - g * p0) / (a1 - g * p1)
                raw_cap = min(1.0, limit, p0 / p1 if p1 else 1.0)
                offsets.append(
                    dict(
                        p0=p0,
                        p1=p1,
                        g=g,
                        r_w=a0 / a1,
                        cap=raw_cap,
                        possible_at_min=raw_cap >= lo**3,
                    )
                )
    return {
        "bands": pl.DataFrame(stress),
        "limits": pl.DataFrame(result),
        "offsets": pl.DataFrame(offsets),
    }


def ratios(values):
    """Stack/map ratios of integrated signals on the same particle list."""
    pre, near, post, pixels, above = values.T
    pre_factor, near_factor, post_factor = (
        pre[1] / pre[0],
        near[1] / near[0],
        post[1] / post[0],
    )
    k = near_factor / post_factor
    return dict(
        pre_factor=pre_factor,
        near_factor=near_factor,
        post_factor=post_factor,
        tc_factor=(post[1] - pre[1]) / (post[0] - pre[0]),
        ratio_factor=k,
        near_pre_factor=near_factor / pre_factor,
        pre_post_factor=pre_factor / post_factor,
        screen_map=above[0] / pixels[0],
        screen_stack=above[1] / pixels[1],
        map_pixels=pixels[0],
        stack_pixels=pixels[1],
    )


def matched_signals(archive):
    """Retain the paired fields and report pooled sensitivity."""
    pairs = read(archive, "pairs")
    variants = read(archive, "variants")
    assert not variants.select(["scan", "k", "method"]).is_duplicated().any()
    for prefix in ("m_", "s_"):
        assert (
            not pairs.select(prefix + "scan", prefix + "k")
            .is_duplicated()
            .any()
        )
    # Never pool pixels across unmatched fields.
    joined = []
    for prefix in ("m_", "s_"):
        keys = pairs.select(
            "sample",
            "s_scan",
            "s_k",
            "m_max_od",
            "s_max_od",
            pl.col(prefix + "scan").alias("scan"),
            pl.col(prefix + "k").alias("k"),
        )
        joined.append(
            keys.join(
                variants, on=["scan", "k"], how="inner", validate="1:m"
            ).with_columns(pl.lit(prefix).alias("mode"))
        )
    rows = pl.concat(joined)
    assert rows.height == variants.height
    central = rows.filter(pl.col("method") == "main")
    methods = []
    cols = ["pre", "near", "post", "pixels", "above"]

    def totals(g):
        v = g.group_by("mode").agg(pl.col(cols).sum()).sort("mode")
        assert v["mode"].to_list() == ["m_", "s_"]
        return v.select(cols).to_numpy()

    for (sample, method), g in rows.group_by(
        ["sample", "method"], maintain_order=True
    ):
        methods.append(
            dict(
                sample=sample,
                method=method,
                n=g.height // 2,
                **ratios(totals(g)),
            )
        )
    fields = []
    for (sample,), g in central.group_by("sample", maintain_order=True):
        selections = [
            ("pool", g),
            (
                "od_le_1.5",
                g.filter(
                    (pl.col("m_max_od") <= 1.5) & (pl.col("s_max_od") <= 1.5)
                ),
            ),
        ]
        selections.extend(
            (key[0], f) for key, f in g.group_by("s_scan", maintain_order=True)
        )
        for name, f in selections:
            x = totals(f)
            by_mode = f.sort("s_scan", "s_k", "mode")
            post = by_mode["post"].to_numpy().reshape(-1, 2)
            fields.append(
                dict(
                    sample=sample,
                    group=name,
                    n=f.height // 2,
                    median_post=np.median(post[:, 1] / post[:, 0]),
                    **{
                        ("m_" if i == 0 else "s_") + c: x[i, j]
                        for i in (0, 1)
                        for j, c in enumerate(cols[:3])
                    },
                    **ratios(x),
                )
            )
    return {
        "fields": pl.DataFrame(fields),
        "sensitivity": pl.DataFrame(methods),
    }


def shape_check(archive):
    """Secondary all-energy check at the knots of the linear interpolants.

    With positive denominators, the ratio of two linear functions achieves
    its extrema at endpoints. No additional resolution is claimed.
    """
    traces = read(archive, "trace").filter(pl.col("sample") == "X2")
    prior = read(archive, "prior").filter(pl.col("method") == "main")
    pmax = (prior["pre"] / prior["b"]).max()
    tem = read(archive, "tem").filter(
        (pl.col("sample") == "X2") & (pl.col("temp_c") == 389)
    )
    v = tem["dmin"][0] ** 3
    cold, hot = [
        traces.filter(pl.col("temp_c") == t)
        .sort("energy_ev")
        .select("energy_ev", "norm_od")
        .to_numpy()
        .T
        for t in (25, 389)
    ]
    rows = []
    for lower in (284.2, 284.5, 284.9):
        knots = np.unique(np.r_[lower, cold[0], hot[0], 319.0])
        knots = knots[(knots >= lower) & (knots <= 319)]
        y, z = [
            np.interp(knots, x, s) / mean_od((x, s), (310, 319))
            for x, s in (cold, hot)
        ]
        for p0, p1 in [(0.0, 0.0), (0.3, 0.3), (pmax, 0.2), (pmax, pmax)]:
            a = y * (1 - p0) + p0
            b = z * (1 - p1) + p1
            assert min(a) > 0 and min(b) > 0
            limiting = np.argmin(a / b)
            rows.append(
                dict(
                    low_ev=lower,
                    p0=p0,
                    p1=p1,
                    ceiling=(a / b)[limiting],
                    at_ev=knots[limiting],
                    min_loss_signal=np.min(a - v * b),
                    pre_loss=p0 - v * p1,
                    retained=v,
                )
            )
    return pl.DataFrame(rows)


def screen(archive):
    """Use only matched areas satisfying the pre/post quality conditions."""
    cores = read(archive, "cores")
    rows = []
    for (sample, method), g in cores.group_by(
        "sample", "method", maintain_order=True
    ):
        groups = [("pool", g)]
        if method == "main":
            groups.extend(
                (key[0], f)
                for key, f in g.group_by("scan", maintain_order=True)
            )
        for label, f in groups:
            keys = ["common", "pixels", "m_above", "s_above", "rise", "fall"]
            counts = f.select(keys).sum().row(0, named=True)
            assert (
                counts["rise"] - counts["fall"]
                == counts["s_above"] - counts["m_above"]
            )
            rows.append(
                dict(
                    sample=sample,
                    method=method,
                    group=label,
                    **counts,
                    map_fraction=counts["m_above"] / counts["pixels"],
                    stack_fraction=counts["s_above"] / counts["pixels"],
                )
            )
    return pl.DataFrame(rows)


def selection(limits, bands, fields):
    """How much initial post-edge signal could the visible survivors carry?

    The diameter floor is a hypothetical one for every survivor. Neither
    the TEM footprint nor the other archive establishes such a bound.
    """
    x2 = limits.filter(pl.col("sample") == "X2").row(0, named=True)
    main = bands.filter(
        (pl.col("sample") == "X2")
        & (pl.col("window") == "main")
        & (pl.col("delta_ev") == 0.1)
    ).row(0, named=True)
    scale = fields.filter(
        (pl.col("sample") == "X2") & (pl.col("group") == "pool")
    )["ratio_factor"][0]
    rows = []
    for b, drift, v in product([1.0, 0.8, 0.5], [1.0, scale], [1.0, 0.75]):
        for index, diameter, cap in [
            ("center", np.cbrt(x2["v_min"]), x2["ceiling"]),
            ("stress", np.cbrt(x2["v_min"]) - 0.025, main["r_max"]),
        ]:
            maximum = min(1.0, drift * v * cap / (b * diameter**3))
            rows.append(
                dict(
                    case=index,
                    b=b,
                    drift=drift,
                    v=v,
                    diameter=diameter,
                    ratio_inverse=cap,
                    s_max=maximum,
                    missing_min=1 - maximum,
                    lost_to_retained_10pct=(1 - maximum) / maximum * 9,
                    representative_ok=drift * cap >= b * diameter**3,
                )
            )
    return pl.DataFrame(rows)
