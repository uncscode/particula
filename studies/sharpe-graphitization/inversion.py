"""Test two-energy composition inference and its sensitivity to timing.

These are apparent inventories from independent raw measurements at 278
and 320 eV. Interpreting the inversion as composition requires a static
specimen, correct surrogate chemistry and linear calibrated response.
"""

import numpy as np
import polars as pl
from tables import read

# PreToPostRatioVolFrac.m, Fraund et al. (2019), elemental coefficients
# at 278 and 320 eV, in cm²/g. Mass-weight actual formulas here.
ELEMENTS = {
    "C": (12, 1932, 39508),
    "H": (1, 454, 288),
    "N": (14, 3729, 2527),
    "O": (16, 5972, 4187),
    "S": (32, 47343, 36405),
    "Na": (23, 17682, 12447),
    "Cl": (35, 50183, 39398),
    "Ca": (40, 6902, 5437),
}


def cross(**atoms):
    """Return mass-weighted absorption coefficients."""
    weights = []
    mu = []
    for name, n in atoms.items():
        atomic, pre, post = ELEMENTS[name]
        weights.append(n * atomic)
        mu.append([pre, post])
    return np.average(mu, axis=0, weights=weights)


SUCROSE = cross(C=12, H=22, O=11)
SULFATE = cross(N=2, H=8, S=1, O=4)
GAMMA = SULFATE[1] / SULFATE[0]
BETA = SUCROSE[0] / SUCROSE[1]


def volume(pre, post):
    """Solve for apparent sucrose and sulfate volumes (µm³). Keep signs."""
    matrix = np.array([SUCROSE * 1.59, SULFATE * 1.77]).T
    vec = np.array([pre, post])
    answer = np.linalg.solve(matrix, vec) * 1e4  # cm to µm times measured µm²
    assert np.allclose(matrix @ answer, vec * 1e4)
    return answer


def standards(source):
    """Check field and pooled volume fractions against feed recipes."""
    fields = read(source, "standards")
    rows = []
    for (ratio, method, subset), g in fields.group_by(
        "recipe", "method", "subset", maintain_order=True
    ):
        sulfate, sugar = map(float, ratio.split("-"))
        target = (sugar / 1.59) / (sugar / 1.59 + sulfate / 1.77)
        groups = [("pool", g)]
        groups.extend(
            (key[0], f) for key, f in g.group_by("scan", maintain_order=True)
        )
        for name, part in groups:
            p, b, n = part.select("pre", "post", "n").sum().row(0)
            if n == 0:
                continue
            organic, salt = volume(p, b)
            actual = organic / (organic + salt)
            rows.append(
                dict(
                    recipe=ratio,
                    method=method,
                    subset=subset,
                    scan=name,
                    n=n,
                    goal=target,
                    ovf=actual,
                    error=actual - target,
                )
            )
    return pl.DataFrame(rows)


def projected(pre, post):
    """Return surrogate volumes and ratios of signed contrasts."""
    organic, salt = volume(pre, post)
    u = post - GAMMA * pre
    v = pre - BETA * post
    assert np.isclose(organic[1] / organic[0], u[1] / u[0])
    assert np.isclose(salt[1] / salt[0], v[1] / v[0])
    fraction = organic / (organic + salt)
    return dict(
        map_org=organic[0],
        stack_org=organic[1],
        map_salt=salt[0],
        stack_salt=salt[1],
        org_ratio=u[1] / u[0],
        salt_ratio=v[1] / v[0],
        ovf_map=fraction[0],
        ovf_stack=fraction[1],
    )


def alternatives(sample, pre, post):
    """Vary the coefficients of the other component, including carbonate."""
    for name, mu in [
        ("sulfate", SULFATE),
        ("nitrate", cross(N=2, H=4, O=3)),
        ("chloride", cross(Na=1, Cl=1)),
        ("carbonate", cross(Ca=1, C=1, O=3)),
    ]:
        gamma = mu[1] / mu[0]
        organic = post - gamma * pre
        yield dict(
            sample=sample,
            proxy=name,
            target="organic",
            coefficient=gamma,
            earlier=organic[0],
            later=organic[1],
            ratio=organic[1] / organic[0],
        )
    for name, mu in [
        ("sucrose", SUCROSE),
        ("adipic", cross(C=6, H=10, O=4)),
        ("oxalic", cross(C=2, H=2, O=4)),
        ("styrene", cross(C=8, H=8)),
        ("carbon", cross(C=1)),
    ]:
        beta = mu[0] / mu[1]
        salt = pre - beta * post
        yield dict(
            sample=sample,
            proxy=name,
            target="inorganic",
            coefficient=beta,
            earlier=salt[0],
            later=salt[1],
            ratio=salt[1] / salt[0],
        )


def perturbations(source, summary):
    """Compute surrogate contrasts, variant totals and pre-edge scenarios."""
    pairs = read(source, "pairs")
    variants = read(source, "variants")
    values, stress, subtract = [], [], []
    for row in summary.iter_rows(named=True):
        sample = row["sample"]
        pre, near, post = np.array(
            [
                [row[p + n] for n in ("pre", "near", "post")]
                for p in ("m_", "s_")
            ]
        ).T
        values.append(
            dict(sample=sample, group=row["group"], **projected(pre, post))
        )
        if row["group"] != "pool":
            continue
        stress.extend(alternatives(sample, pre, post))
        g = pairs.filter(pl.col("sample") == sample)
        for power in [0.0, 2.5, 3.0]:
            a = near - pre * (278 / 285.4) ** power
            b = post - pre * (278 / 320) ** power
            q = a / b
            counts = []
            for mode in ("m_", "s_"):
                numerator = (
                    g[mode + "near"] - g[mode + "pre"] * (278 / 285.4) ** power
                )
                denominator = (
                    g[mode + "post"] - g[mode + "pre"] * (278 / 320) ** power
                )
                counts.append(
                    int(((numerator <= 0) | (denominator <= 0)).sum())
                )
            subtract.append(
                dict(
                    sample=sample,
                    power=power,
                    q_map=q[0],
                    q_stack=q[1],
                    fold=q[1] / q[0],
                    near_fold=a[1] / a[0],
                    post_fold=b[1] / b[0],
                    nonpositive_map=counts[0],
                    nonpositive_stack=counts[1],
                )
            )
        for (method,), v in variants.group_by("method", maintain_order=True):
            matrices = []
            for p in ("m_", "s_"):
                t = v.filter(
                    pl.col("scan").is_in(g[p + "scan"].unique().to_list())
                )
                assert len(t) == len(g)
                matrices.append(t.select("pre", "post").sum().row(0))
            values.append(
                dict(
                    sample=sample,
                    group="case_" + method,
                    **projected(*np.array(matrices).T),
                )
            )
    return {
        "inversion": pl.DataFrame(values),
        "surrogates": pl.DataFrame(stress),
        "backgrounds": pl.DataFrame(subtract),
        "recipes": standards(source),
    }


def budget(source):
    """Stress observed blank residuals without assuming a distribution."""
    blanks = read(source, "blanks")
    pairs = read(source, "pairs")
    rows = []
    for (sample,), g in pairs.group_by("sample", maintain_order=True):
        keys = ("pre", "near", "post")
        modes = ("m_", "s_")
        signals = np.array(
            [[g[mode + k].sum() for k in keys] for mode in modes]
        )
        for width in (8, 16):
            for column in ("abs95", "largest"):

                def measures(mode, energy, g=g, column=column, width=width):
                    ids = g[mode + "scan"].unique().to_list()
                    b = blanks.filter(
                        (pl.col("width") == width)
                        & (pl.col("energy") == energy)
                        & pl.col("scan").is_in(ids)
                    )
                    assert b.height == len(ids) and b["overlap"].max() == 0
                    return b["area"].sum(), (b["area"] * b[column]).sum()

                settings = np.array(
                    [[measures(m, k) for k in keys] for m in modes]
                )
                area, err = settings.transpose((2, 0, 1))
                worst = signals + err * np.array([[1, 1, -1], [-1, -1, 1]])
                floor = (worst[1, 1] / worst[0, 1]) / (
                    worst[1, 2] / worst[0, 2]
                )
                for label, weights in [
                    ("pre", [1, 0, 0]),
                    ("near", [0, 1, 0]),
                    ("post", [0, 0, 1]),
                    ("organic", [-GAMMA, 0, 1]),
                    ("inorganic", [1, 0, -BETA]),
                ]:
                    target = signals @ weights
                    change = target[1] - target[0]
                    tolerance = err @ np.abs(weights)
                    shift = abs(change) / (area @ np.abs(weights)).sum()
                    rows.append(
                        dict(
                            sample=sample,
                            width=width,
                            case=column,
                            signal=label,
                            central=change,
                            tipping_od=shift,
                            difference_min=change - tolerance.sum(),
                            difference_max=change + tolerance.sum(),
                            map_min=target[0] - tolerance[0],
                            map_max=target[0] + tolerance[0],
                            stack_min=target[1] - tolerance[1],
                            stack_max=target[1] + tolerance[1],
                            near_post_floor=floor,
                        )
                    )
    return pl.DataFrame(rows)


def equality(source):
    """Which pre-edge coefficient could eliminate each field's contrast?

    Intersect intervals for possible equal positive inventories under a
    rectangular blank-error stress. Include nonnegative endpoints for
    conservatism. An inverted interval denotes impossibility.
    """
    pairs = read(source, "pairs")
    blanks = read(source, "blanks")
    optical = read(source, "optical")
    tests = []
    blur = []
    for (material,), g in pairs.group_by("sample", maintain_order=True):
        groups = [
            ("pool", g),
            *(
                (s[0], rows)
                for s, rows in g.group_by("s_scan", maintain_order=True)
            ),
        ]
        for field, sub in groups:
            planes = ("pre", "post")
            modes = ("m_", "s_")
            data = np.array([[sub[m + e].sum() for e in planes] for m in modes])

            def selected(frame, mode, sub=sub):
                return frame.filter(
                    pl.col("scan").is_in(sub[mode + "scan"].unique().to_list())
                )

            change = data[1] - data[0]
            for width in (8, 16):
                z = blanks.filter(pl.col("width") == width)

                def errors(m, e, selected=selected, z=z, sub=sub):
                    f = selected(z, m).filter(pl.col("energy") == e)
                    assert f.height == sub[m + "scan"].n_unique()
                    return (f["area"] * f["largest"]).sum()

                eps = np.array([[errors(m, e) for e in planes] for m in modes])
                lo, hi = _interval(data, eps)

                def deviation(gamma, change=change, eps=eps):
                    return (change[1] - gamma * change[0]) + (
                        eps[:, 1] + gamma * eps[:, 0]
                    ).sum()

                tests.append(
                    dict(
                        sample=material,
                        field=field,
                        width=width,
                        change_pre=change[0],
                        change_post=change[1],
                        cancel=change[1] / change[0],
                        positive_max=min(data[:, 1] / data[:, 0]),
                        low=lo,
                        high=hi,
                        max_sulfate=deviation(GAMMA),
                        max_k0=deviation(0.0),
                        max_k1=deviation(1.0),
                    )
                )

            # Independent blur, translation, block phase and mask choices
            # for every field, channel and scan mode. Retain the native
            # center only as a reference, never as an optimized result.
            settings = [
                (
                    ("independent", d),
                    envelope(
                        optical.filter(pl.col("dilation") == 2)
                        if d == 2
                        else optical
                    ),
                )
                for d in (2, -1)
            ]
            for (method, dilation), q in [
                *settings,
                *optical.group_by("method", "dilation", maintain_order=True),
            ]:
                y = []
                for m in modes:
                    f = selected(q, m)
                    y.append(
                        np.array(
                            [
                                f.filter(pl.col("energy") == e)
                                .select("center", "lower", "upper")
                                .sum()
                                .row(0)
                                for e in ("pre", "near", "post")
                            ]
                        )
                    )
                first, last = y
                if method == "native" and dilation == 2:
                    np.testing.assert_allclose(
                        np.array(y)[:, [0, 2], 0], data, atol=1e-10
                    )
                # Use signed differences whenever either spectral band
                # can be nonpositive. A positive determinant needs both
                # positive post-edge totals for a ratio interpretation.
                assert first[2, 1] > 0 and last[2, 1] > 0
                raw = np.array(
                    [a / b for a in last[1, 1:] for b in last[2, 1:]]
                )
                ref = np.array(
                    [a / b for a in first[1, 1:] for b in first[2, 1:]]
                )
                org = (
                    last[2, 2]
                    - first[2, 1]
                    - GAMMA * (last[0, 1] - first[0, 2])
                )
                blur.append(
                    dict(
                        sample=material,
                        group=field,
                        method=method,
                        dilation=dilation,
                        center=last[2, 0] / first[2, 0],
                        minimum=last[2, 1] / first[2, 2],
                        maximum=last[2, 2] / first[2, 1],
                        ratio_change_min=min(raw) - max(ref),
                        organic_max=org,
                    )
                )
    return {"equality": pl.DataFrame(tests), "resolution": pl.DataFrame(blur)}


def _interval(data, eps):
    """Intersect the nonnegative linear half-spaces for the coefficient."""
    # For k >= 0, max and min values of B - k A are linear.
    upper = data + eps * [-1, 1]
    lower = data - eps * [-1, 1]
    constraints = np.vstack([upper, upper - lower[::-1]])
    assert np.all(upper[:, 0] > 0)
    lo, hi = 0.0, min(upper[:, 1] / upper[:, 0])
    for a, b in constraints:
        if a > 0:
            hi = min(hi, b / a)
        elif a < 0:
            lo = max(lo, b / a)
        elif b < 0:
            hi = -1.0

    return lo, hi


def envelope(group):
    """Allow every channel its most adverse independent optical settings."""
    return group.group_by("scan", "energy").agg(
        pl.col("center")
        .filter((pl.col("method") == "native") & (pl.col("dilation") == 2))
        .first(),
        pl.col("lower").min(),
        pl.col("upper").max(),
    )
