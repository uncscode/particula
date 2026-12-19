"""Can a single contained spherical domain account for the radial offsets?"""

from dataclasses import replace

import numpy as np
import polars as pl
from constraints import RHO_EC, RHO_HOST, projection, system
from eccentric import cross_sections
from evidence import DATA, read_table
from flight import assign, embed
from scipy.optimize import linprog, minimize_scalar
from scipy.sparse import csr_matrix, hstack, vstack
from scipy.special import roots_legendre


def mass_table(tables):
    """Whole-flight mass fractions as an alternate reading of Table S4."""
    data = read_table(DATA / "digitizations.zip", "flights").sort("flight")
    bulk = []
    for f, ec in data.select("flight", "ec_pct").iter_rows():
        table = tables["sizes"].filter(
            (pl.col("flight") == f) & pl.col("j").is_between(-16, -2)
        )
        volume = table["count"].dot(table["d_nm"] ** 3) / 135
        bulk.append((volume, ec / 100))
    return bulk


def minimum_error(pop, grid, extra, cdf, mean, fixed=False):
    """Find the smallest maximum binned CDF difference at any allowed inventory."""
    base = system(pop, grid, level="size")
    if extra is not None:
        base = embed(base, extra)
    n = base.eq.shape[1]
    # Drop the fixed mass equation except when an inventory is specified.
    start = 0 if fixed else 1
    eq = hstack([base.eq[start:], csr_matrix((base.eq.shape[0] - start, 1))])
    loc = np.cumsum(pop.projected)[:-1]
    size = len(grid[0])
    prob = hstack([csr_matrix(cdf), csr_matrix((9, n - size))])
    ub = vstack([base.ub, prob, -prob])
    penalty = csr_matrix(
        np.r_[np.zeros(len(base.limit)), -np.ones(18)][:, None]
    )
    model = hstack([ub, penalty])
    value = linprog(
        np.r_[np.zeros(n), 1.0],
        model,
        np.r_[base.limit, loc, -loc],
        eq,
        base.target[start:],
    )
    if not value.success:
        if value.status == 2:
            return None
        raise ArithmeticError(value.message)
    q = value.x[:size]
    assert abs(np.max(abs(cdf @ q - loc)) - value.fun) < 1.0e-6
    mass = RHO_EC * (q @ grid[1] ** 3)
    host = RHO_HOST * (pop.capacity @ pop.diameter**3 - q @ grid[1] ** 3)
    return dict(
        error=value.fun, mean=q @ mean, ec_fraction=mass / (mass + host)
    )


def moments(t):
    """Moment inequality for the volume null, before accounting for sampling."""
    s = t["r_mid"].to_numpy()
    p = t["p"].to_numpy()
    a = 3 * np.pi / 16
    b = 0.4
    first = p @ s
    second = p @ (s * s)
    q = 1 - first / a
    q2 = 1 - 2 * first / a + second / b
    z = (q - q2) / (1 - q)

    def bound(v, x):
        return 1 + (-2 - 2 * v + v * v) * x / a + (1 + 2 * v) * x * x / b

    upper = p @ bound(z, s)
    assert abs(upper - (q2 - (q - q2) ** 2 / (1 - q))) < 1.0e-12

    # Even letting every mark move to the least favorable edge of its bin.
    def worst(v):
        return p @ np.maximum(bound(v, s - 0.05), bound(v, s + 0.05))

    upper_bins = minimize_scalar(worst, bounds=(0, 1), method="bounded").fun
    return pl.DataFrame(
        [
            dict(
                first=first,
                second=second,
                ratio=second / first**2,
                minimum=b / a**2,
                q=q,
                q2=q2,
                z=z,
                upper_q3=upper,
                upper_mass=upper * RHO_EC / RHO_HOST,
                bin_upper_q3=upper_bins,
                bin_upper_mass=upper_bins * RHO_EC / RHO_HOST,
            )
        ]
    )


def laws(study):
    p = study.p
    i, c, u = study.grid
    pick = u == 0
    grid = i[pick], c[pick], u[pick]
    q = grid[1] / p.diameter[grid[0]]
    extra = assign(p, grid, study.obs)
    bulk = assign(p, grid, study.obs, bulk=mass_table(study.tables))
    cases = []
    edges = np.arange(1, 10) / 10
    for power, law, a in [
        (1.5, "volume", 3 * np.pi / 16),
        (0.5, "surface", np.pi / 4),
    ]:
        for clear in (0.0, 0.025):
            for scale in (0.9, 1.0, 1.1):
                extent = scale * (1 - q - clear)
                cdf = projection(extent, edges, power)
                for label, aux in (
                    ("number", extra),
                    ("mass", bulk),
                    ("omit", None),
                ):
                    result = minimum_error(p, grid, aux, cdf, extent * a)
                    cases.append(
                        dict(
                            law=law,
                            scale=scale,
                            clearance=clear,
                            s4=label,
                            **result,
                        )
                    )
    return dict(
        moments=moments(study.tables["offset"]), placement=pl.DataFrame(cases)
    )


def radial_optics(study):
    """Integrate orientations over the allowed volume, or touch its boundary."""
    p = study.p
    i, c, u = study.grid
    pick = u == 0
    grid = i[pick], c[pick], u[pick]
    q = grid[1] / p.diameter[grid[0]]
    extent = 0.975 - q
    extra = assign(p, grid, study.obs)
    check = []
    for points in (12, 24):
        x, w = roots_legendre(points)
        r = (1 + x) / 2
        weights = 1.5 * w * r * r
        assert np.isclose(weights.sum(), 1)
        values = []
        for index, ratio, limit in zip(grid[0], q, extent, strict=True):
            area = cross_sections(
                p.diameter[index],
                550,
                ratio,
                np.r_[0, r * limit, limit],
                order=28,
                inner=14,
            )[:, 2]
            values.append([weights @ area[1:-1], area[-1], area[0]])
        out = np.array(values) / (RHO_EC * np.pi / 6 * p.equivalent**3 * 1e-3)
        if points == 12:
            low = out
        else:
            check.append(
                dict(
                    points=points,
                    volume_difference=np.max(abs(low[:, 0] / out[:, 0] - 1)),
                )
            )
    for col, law, power in [(0, "volume", 1.5), (1, "surface", 0.5)]:
        cdf = projection(extent, np.arange(1, 10) / 10, power)
        obs = np.column_stack(
            [
                *grid,
                np.ones(len(q)),
                np.diff(
                    np.vstack([np.zeros(len(q)), cdf, np.ones(len(q))]), axis=0
                ).T,
            ]
        )
        params = dict(grid=grid, extra=extra, base_settings=dict(response=obs))
        study.run(law, out[:, [col]], ("images", "mass", "mass_d43"), **params)
        study.run(
            law + "_correction",
            out[:, [2]],
            ("joint",),
            other=out[:, [col]],
            **params,
        )
        study.run(
            law + "_reverse",
            out[:, [col]],
            ("joint",),
            other=out[:, [2]],
            **params,
        )
    return dict(radial_convergence=pl.DataFrame(check))


def small_core():
    """A weak perturbation in the quasistatic limit sees a uniform field."""
    rows = []
    for d in (100.0, 10.0, 1.0):
        y = cross_sections(
            d, 550, 0.08, [0.0, 0.3, 0.6], core=1.5 + 0.0001j, order=12, inner=6
        )[:, 2]
        rows.append(dict(d_nm=d, relative_span=np.ptp(y) / y[0], abs_nm2=y[0]))
    return pl.DataFrame(rows)


def ratio_limits(study):
    """Ranges of number-weighted ratios, before using offset information."""
    i, c, u = study.grid
    grid = i[u == 0], c[u == 0], u[u == 0]
    p = study.p
    q = grid[1] / p.diameter[grid[0]]
    rows = []
    for tag, opts in [
        ("omit", None),
        ("number", {}),
        ("streaks", dict(strokes=True)),
        ("mass", dict(bulk=mass_table(study.tables))),
        ("unrounded", dict(rounding=False)),
    ]:
        base = system(p, grid, level="size")
        if opts is not None:
            base = embed(base, assign(p, grid, study.obs, **opts))
        model = replace(base, eq=base.eq[1:], target=base.target[1:])
        key = np.r_[q, np.zeros(model.eq.shape[1] - len(q))]
        low, high = (key @ model.solve(sign * key) for sign in (1, -1))
        rows.append(
            dict(
                s4=tag,
                minimum=low,
                maximum=high,
                volume_low=(1 - high) * 3 * np.pi / 16,
                volume_high=(1 - low) * 3 * np.pi / 16,
                surface_low=(1 - high) * np.pi / 4,
                surface_high=(1 - low) * np.pi / 4,
            )
        )
    return pl.DataFrame(rows)
