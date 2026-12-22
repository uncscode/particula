"""Test population scattering after allowing overlap in four absorption bands.

These finite convex hulls deliberately give both explanations broad freedom.
Each column uses a whole spectrum at one diameter. Number fractions have to
be the same at every wavelength. Tolerances are relative to each prediction.
"""

from itertools import product

import numpy as np
import polars as pl
from budget import MODES, WAVES, cross_sections
from spectra import _solve

from optics import LOW, SOOT, index, sphere


def rescale_loss(m, thickness):
    """Shift only the bulk loss normalization in a thin-film EELS retrieval.

    thickness = test path / original path. Hold surface loss fixed.
    The Kramers–Kronig integral is linear in the bulk loss function.
    """
    if thickness == 1:
        return m
    shifted = (1 - (1 - np.asarray(m) ** -2) / thickness) ** -0.5
    # Zero loss is a passive limit (A3_8_b at 1064 nm).
    if (shifted.imag < 0).any() or (shifted.real <= 1).any():
        raise ArithmeticError("Unphysical test index")
    return shifted


def populations(
    data,
    d,
    f,
    offsets,
    varied,
    fire_n=1.31,
    fixed=None,
    *,
    fire_path=1.0,
    host_path=1.0,
):
    """Build positive cross sections in µm² for either side of the test."""
    fire = pl.read_csv(data / "wildfire.csv")
    np.testing.assert_array_equal(fire["wave"], np.tile(WAVES, 16))
    curves = fire["k"].to_numpy().reshape(16, 4)
    names = fire["sample"].unique(maintain_order=True).to_list()
    diam = d * (1 + np.asarray(offsets) / 100)
    ns = [-0.03, 0.0, 0.03] if varied else [0.0]
    kv = [0.053, 0.056, 0.059] if varied else [0.056]
    ws = [-0.01, 0.49, 0.99] if varied else [0.49]
    labels = list(product(ns, kv, ws))
    hosts = np.array([index(WAVES, (1.49 + n, k, w)) for n, k, w in labels])
    opts = [fire_n + n + 1j * c for n, c in product(ns, curves)]
    hosts = rescale_loss(hosts, host_path)
    opts = rescale_loss(opts, fire_path)
    if fixed is not None and host_path != 1:
        raise ValueError("Cannot reuse the reference when its path changes")
    keys = [f"{s}/{fire_n + n:.2f}" for n, s in product(ns, names)]
    hkeys = [f"{1.49 + n:.2f}/{k}/{w}" for n, k, w in labels]
    mats = []
    tags = []

    def add(side, code, a, s):
        mats.append(np.concatenate([a, s], axis=-1).reshape(-1, 8))
        tags.extend((side, j, k) for j, k in product(offsets, code))

    diam = diam[:, None, None]
    a, e = sphere(diam, WAVES, np.array(opts))
    add("fire", keys, 1e12 * a, 1e12 * (e - a))
    if fixed is not None:
        # A change to the fire n does not affect any of the other
        # candidates. Retain their full-precision cross sections.
        old, labels_fixed = fixed
        k = len(tags)
        if labels_fixed[k][0] != "local":
            raise ValueError("Inconsistent grid")
        return np.vstack([mats[0], old[k:]]), tags + labels_fixed[k:]
    a, e = sphere(diam, WAVES, hosts)
    add("local", hkeys, 1e12 * a, 1e12 * (e - a))
    for mode, soot in product(MODES, [SOOT, LOW] if varied else [SOOT]):
        a, s = cross_sections(diam, WAVES, f, mode, hosts, soot)
        add("assigned", [f"{mode}/{soot.real}/{h}" for h in hkeys], a, s)
    values = np.concatenate(mats)
    if values.shape != (len(tags), 8) or np.min(values) <= 0:
        raise ValueError("Invalid optical grid")
    return values, tags


def optimize(values, tags, *, paired, local, error, test, volume=None):
    """Maximize scattering ratio or minimize local fraction at overlap."""
    use = [i for i, t in enumerate(tags) if local or t[0] != "local"]
    keys = [tags[i] for i in use]
    x = values[use].T
    assigned = np.array([t[0] == "assigned" for t in keys])
    local_host = np.array([t[0] == "local" for t in keys])
    offsets = np.array([t[1] for t in keys])
    target = x * assigned
    challenger = x * ~assigned
    # Symmetric relative error on each candidate. Intervals overlap iff
    # both lower bounds are no larger than the opposite upper bounds.
    ib = list(range(4))
    if test == "with550":
        ib += [5]
    if test == "all":
        ib += list(range(4, x.shape[0]))
    u = np.vstack(
        [
            (1 - error) * a[ib] - (1 + error) * b[ib]
            for a, b in [(target, challenger), (challenger, target)]
        ]
    )
    if volume is not None:
        vol = (1 + offsets / 100) ** 3
        excess = vol * (2 * assigned.astype(float) - 1)
        u = np.vstack([u, excess - volume * vol, -excess - volume * vol])
    count = 2 * assigned.astype(float) - 1
    eq = [count]
    if paired:
        eq.extend(count * (offsets == j) for j in np.unique(offsets)[1:])
    if test == "max550":
        # Scale both sets of weights by the reciprocal of the reference
        # scattering cross section before solving the fractional problem.
        eq.append(target[5])
        objective = -challenger[5]
    else:
        eq.append(assigned.astype(float))
        objective = local_host.astype(float)
    v = np.array(eq)
    wt, optimum = solve_pair(u, v, objective, assigned)
    if wt is None:
        return None, []
    ref, alt = target @ wt, challenger @ wt
    err = np.abs(ref - alt) / (ref + alt)
    if err[ib].max() > error + 1e-7:
        raise ArithmeticError("Bounds do not overlap")
    ratio = alt[5] / ref[5]
    weak = wt[local_host].sum()
    np.testing.assert_allclose(
        optimum, -ratio if test == "max550" else weak, atol=1e-7
    )
    stats = dict(
        ratio=ratio,
        local_share=weak,
        scatter_gap=err[5],
        abs_err=err[:4].max(),
        joint_err=err.max(),
    )
    rows = []
    for j in np.flatnonzero(wt > 1e-10):
        side, offset, key = keys[j]
        rows.append(
            dict(
                side=side,
                offset=offset,
                key=key,
                weight=wt[j],
                **{
                    name + str(int(w)): value
                    for name, block in zip(
                        ["a", "s", "small_a", "small_s"][: len(x) // 4],
                        np.split(x[:, j], len(x) // 4),
                        strict=True,
                    )
                    for w, value in zip(WAVES, block, strict=True)
                },
            )
        )
    return stats, rows


def run(data, out, d, f):
    """Construct feasible examples and finite-grid impossibility checks."""
    index_scan(data, out, d, f)
    path_scan(data, out, d, f)
    single_particle(data, out, d, f)
    frontier(data, out, d, f)
    summary = []
    weights = []
    for varied, extent in product([False, True], [0, 5, 10]):
        offsets = list(range(-extent, extent + 1))
        values, tags = populations(data, d, f, offsets, varied)
        for paired, error, test in product(
            [True, False] if extent else [True],
            [0.05, 0.10],
            ["max550", "with550", "all"],
        ):
            stats, cases = optimize(
                values,
                tags,
                paired=paired,
                error=error,
                local=test != "max550",
                test=test,
            )
            job = len(summary) + 1
            summary.append(
                dict(
                    job=job,
                    varied=varied,
                    extent=extent,
                    paired=paired,
                    error=error,
                    test=test,
                    feasible=stats is not None,
                    **(stats or {}),
                )
            )
            weights.extend({"job": job, **r} for r in cases)
    pl.DataFrame(summary, infer_schema_length=None).write_csv(
        out / "population.csv"
    )
    pl.DataFrame(weights).write_csv(out / "examples.csv")


def solve_pair(u, v, objective, assigned):
    """Check both the optimum and the normalized population weights."""
    result = _solve(
        objective,
        A_eq=v,
        b_eq=np.r_[np.zeros(len(v) - 1), 1],
        A_ub=u,
        b_ub=np.zeros(len(u)),
    )
    if result.status == 2:
        return None, None
    if not result.success:
        raise ValueError(result.message)
    # Check the lower bound on the minimization objective as well as a
    # feasible primal witness. Nonnegative columns have zero lower bounds.
    dual = v.T @ result.eqlin.marginals + u.T @ result.ineqlin.marginals
    if (dual - objective).max() > 1e-7 or result.ineqlin.marginals.max() > 1e-8:
        raise ArithmeticError("Invalid dual bound")
    np.testing.assert_allclose(
        result.fun, result.eqlin.marginals[-1], atol=1e-7
    )
    wt = result.x / result.x[assigned].sum()
    np.testing.assert_allclose(wt[~assigned].sum(), 1, atol=1e-7)
    np.testing.assert_allclose(v[:-1] @ wt, 0.0, atol=1e-7)
    if wt.min() < -1e-7:
        raise ArithmeticError("Negative weight")
    np.testing.assert_array_less(u @ wt, 1e-7)
    return wt, result.fun


def frontier(data, out, d, f):
    """Vary size mismatch, volume information and admissible layouts."""
    values, tags = populations(data, d, f, list(range(-10, 11)), True)
    stats = []
    examples = []
    for selection, layout in [
        ("all", None),
        ("internal", ("core", "skin", "dispersed")),
        ("dispersed", ("dispersed",)),
    ]:
        for extent, volume in [
            *((i, None) for i in range(11)),
            *((i, t) for i in [5, 10] for t in [0.0, 0.05, 0.1, 0.15]),
        ]:
            use = [
                i
                for i, (side, offset, key) in enumerate(tags)
                if abs(offset) <= extent
                and (
                    side != "assigned"
                    or layout is None
                    or key.startswith(layout)
                )
            ]
            for test in ["max550", "all"]:
                results, rows = optimize(
                    values[use],
                    [tags[i] for i in use],
                    paired=False,
                    local=test == "all",
                    error=0.1,
                    test=test,
                    volume=volume,
                )
                job = len(stats) + 1
                stats.append(
                    dict(
                        job=job,
                        layout=selection,
                        extent=extent,
                        volume=volume,
                        test=test,
                        feasible=results is not None,
                        **(results or {}),
                    )
                )
                examples.extend({"job": job, **r} for r in rows)
    pl.DataFrame(stats, infer_schema_length=None).write_csv(
        out / "frontier.csv"
    )
    pl.DataFrame(examples).write_csv(out / "frontier_examples.csv")


def index_scan(data, out, d, f):
    """Transfer k across n brackets and add a size without refitting.

    Keep the relative diameter offset, spectrum and composition of each
    member fixed when scaling all particles to a second nominal diameter.
    """
    results = []
    cases = []
    grid = list(range(-5, 6))
    first = populations(data, d, f, grid, True)
    second = populations(data, 150.0, f, grid, True)
    for central in range(128, 159):
        x, tags = populations(data, d, f, grid, True, central / 100, first)
        y, small = populations(
            data, 150.0, f, grid, True, central / 100, second
        )
        if tags != small:
            raise ValueError("Size-dependent labels")
        for test, pair in [
            ("max550", False),
            ("with550", False),
            ("all", False),
            ("all", True),
        ]:
            stats, rows = optimize(
                np.column_stack([x, y]) if pair else x,
                tags,
                paired=True,
                local=test != "max550",
                error=0.1,
                test=test,
            )
            job = len(results) + 1
            results.append(
                dict(
                    job=job,
                    centre=central / 100,
                    both_sizes=pair,
                    test=test,
                    feasible=stats is not None,
                    **(stats or {}),
                )
            )
            if central in (131, 137, 143, 149) and rows:
                cases.extend({"job": job, **r} for r in rows)
    pl.DataFrame(results, infer_schema_length=None).write_csv(
        out / "index_scan.csv"
    )
    pl.DataFrame(cases, infer_schema_length=None).write_csv(
        out / "index_examples.csv"
    )


def path_scan(data, out, d, f):
    """Compare independent and common EELS path errors, holding size fixed."""
    rows, examples = [], []
    grid = list(range(-5, 6))
    fire = pl.read_csv(data / "wildfire.csv")
    k = fire.filter((pl.col("sample") == "C3_16") & (pl.col("wave") == 550))[
        "k"
    ].item()
    base = np.array([1.31 + 1j * k, 1.49 + 0.056j])

    def prepare(path):
        args = dict(fire_path=path, host_path=path)
        x, tags = populations(data, d, f, grid, True, **args)
        y, small = populations(data, 150.0, f, grid, True, **args)
        if small != tags:
            raise ValueError("Size-dependent labels")
        return x, y, tags

    reference, small_ref, tags = prepare(1)
    is_fire = np.array([s == "fire" for s, _, _ in tags])[:, None]
    for multiplier in range(750, 1251, 25):
        path = multiplier / 1000
        shifted = rescale_loss(base, path)
        np.testing.assert_allclose(
            rescale_loss(shifted, 1 / path), base, rtol=1e-12
        )
        rescaled, small_rescaled, keys = prepare(path)
        if keys != tags:
            raise ValueError("Inconsistent path scan grid")
        for scenario in ("joint", "fire", "host"):
            fp = 1 if scenario == "host" else path
            hp = 1 if scenario == "fire" else path
            use = np.where(is_fire, fp != 1, hp != 1)
            x = np.where(use, rescaled, reference)
            y = np.where(use, small_rescaled, small_ref)
            for test, pair in [
                ("max550", False),
                ("with550", False),
                ("all", False),
                ("all", True),
            ]:
                stats, case = optimize(
                    np.column_stack([x, y]) if pair else x,
                    tags,
                    paired=True,
                    local=False,
                    error=0.1,
                    test=test,
                )
                job = len(rows) + 1
                m1 = base[0] if fp == 1 else shifted[0]
                m2 = base[1] if hp == 1 else shifted[1]
                rows.append(
                    dict(
                        job=job,
                        scenario=scenario,
                        path=path,
                        both_sizes=pair,
                        test=test,
                        fire_n=m1.real,
                        fire_k=m1.imag,
                        host_n=m2.real,
                        host_k=m2.imag,
                        feasible=stats is not None,
                        **(stats or {}),
                    )
                )
                if test == "all" and case:
                    examples.extend(dict(job=job, **z) for z in case)
    pl.DataFrame(rows, infer_schema_length=None).write_csv(
        out / "path_scan.csv"
    )
    if examples:
        pl.DataFrame(examples, infer_schema_length=None).write_csv(
            out / "path_examples.csv"
        )


def single_particle(data, out, d, f):
    """Test one material against one internal layout without mixing weights."""
    rows = []
    for varied in (False, True):
        cache = {}
        for p in range(750, 1001, 25):
            path = p / 1000
            args = dict(fire_path=path, host_path=path)
            x, tags = populations(data, d, f, [0], varied, **args)
            y, small = populations(data, 150.0, f, [0], varied, **args)
            if small != tags:
                raise ValueError("Size-dependent label")
            cache[p] = np.column_stack([x, y])
        alternatives = [i for i, (s, _, k) in enumerate(tags) if s == "fire"]
        assigned = [
            i
            for i, (s, _, k) in enumerate(tags)
            if s == "assigned" and not k.startswith("external/")
        ]
        for fp, hp in product(cache, repeat=2):
            a = cache[fp][alternatives, None, :]
            b = cache[hp][None, assigned, :]
            err = np.abs(a - b) / (a + b)
            for channels in (8, 16):
                e = err[:, :, :channels].max(axis=2)
                ai, bi = np.unravel_index(e.argmin(), e.shape)
                j = err[ai, bi, :channels].argmax()
                rows.append(
                    dict(
                        varied=varied,
                        fire_path=fp / 1000,
                        host_path=hp / 1000,
                        channels=channels,
                        passing=int(np.sum(e <= 0.1)),
                        pairs=e.size,
                        minimum=e[ai, bi],
                        fire=tags[alternatives[ai]][2],
                        assigned=tags[assigned[bi]][2],
                        limit=["a", "s", "small_a", "small_s"][j // 4]
                        + str(int(WAVES[j % 4])),
                        fire_value=a[ai, 0, j],
                        assigned_value=b[0, bi, j],
                    )
                )
    pl.DataFrame(rows).write_csv(out / "single.csv")
