"""Which two or three signals separate the hosts over an unknown common scale?"""

from itertools import combinations

import numpy as np
import polars as pl
from scipy.stats import rankdata
from sheridan import scale

END = 5 * np.exp(-0.43 * 3)
MARKER = "C6H10O5"


def screen(source, temp=298.0):
    """Sorted measured pairs and their extrapolation to one temperature."""
    t = source["matched_formulas"]
    assert t["allowed"].all()
    lg = (
        source["mixtures"]
        .filter(pl.col("sample").is_in(["W1c", "F11"]))
        .select(
            "sample",
            pl.lit(MARKER).alias("formula"),
            "log_c",
            pl.col("h_kj_mol").alias("h"),
        )
    )
    table = pl.concat([t.select(lg.columns), lg]).sort("sample", "formula")
    w, f = [table.filter(pl.col("sample") == s) for s in ("W1c", "F11")]
    assert w["formula"].equals(f["formula"])
    names = w["formula"].to_list()
    log_k = np.array(
        [
            s["log_c"].to_numpy() + np.log10(scale(temp, s["h"].to_numpy()))
            for s in (w, f)
        ]
    )
    return names, log_k


def eligible_intervals(log_k, mass, gap, entry=0.0, species=0.0):
    """Interval of log10 scale guaranteeing a given absolute phase gap.

    At any scale, the worst opposing errors move both K endpoints toward
    each other. An independent shift shared by a formula in both hosts
    then erodes the usable interval at each end.
    """
    middle = np.log10(mass) - log_k.mean(axis=0)
    distance = np.maximum(0.0, np.ptp(log_k, axis=0) / 2 - entry) * np.log(10)
    bound = np.sinh(distance) / gap - np.cosh(distance)
    half = np.arccosh(np.maximum(1, bound)) / np.log(10) - species
    half = np.where(bound >= 1, half, -1.0)
    return middle - half, middle + half


def cover(lo, hi, left, right, count):
    """Greedy minimum interval cover, returning None for a gap."""
    active = []
    point = left
    for _ in range(count):
        index = int(np.argmax(np.where(lo <= point, hi, -np.inf)))
        if lo[index] > point or hi[index] <= point:
            return None
        active.append(index)
        point = hi[index]
        if point >= right:
            return active
    return None


def optimum(
    log_k, count, left=-3.0, right=0.0, mass=END, entry=0.0, species=0.0
):
    """Bisect on attainable contrast, covering the full continuous range."""
    low, high = 0.0, 1.0
    chosen = []
    for _ in range(50):
        gap = (low + high) / 2
        a, b = eligible_intervals(log_k, mass, gap, entry, species)
        panel = cover(a, b, left, right, count)
        if panel is None:
            high = gap
        else:
            low = gap
            chosen = panel
    return low, chosen


def curves(log_k, log_factor, mass=END, entry=0.0, species=0.0):
    """Smallest difference at each common scale after residual errors."""
    lo = log_k.min(axis=0) + entry
    hi = log_k.max(axis=0) - entry
    parts = []
    for shift in (-species, species):
        q = 10 ** (log_factor[:, None] + shift) / mass
        parts.append(1 / (1 + q * 10**lo) - 1 / (1 + q * 10**hi))
    return np.maximum(0, np.minimum(*parts))


def crossing_test(log_k):
    """Independent direct calculation at pair intersections and endpoints."""
    # Difference = d u / (1 + a u + b u^2), u = scale / mass.
    k = 10**log_k
    d = np.ptp(k, axis=0)
    a, b = k.sum(axis=0), k.prod(axis=0)
    anchors = [-3.0, 0.0]
    for i, j in combinations(range(len(d)), 2):
        eq = [d[i] * b[j] - d[j] * b[i], d[i] * a[j] - d[j] * a[i], d[i] - d[j]]
        for root in np.roots(eq):
            if np.isreal(root) and 0.001 < root.real * END < 1.0:
                anchors.append(np.log10(root.real * END))
    gaps = curves(log_k, np.array(sorted(anchors)))
    return gaps


def select(source):
    names, raw = screen(source)
    anchors = crossing_test(raw)
    grid = np.linspace(-3, 0, 301)
    nominal = curves(raw, grid)
    summary = []
    guide = []
    picked = []
    for size in (1, 2, 3, 4):
        best, j = optimum(raw, size)
        exact = anchors[:, j].max(axis=1).min()
        sampled = nominal[:, j].max(axis=1).min()
        assert (
            abs(exact - best) < 1.0e-10 and 0 <= sampled - best + 1e-12 < 0.003
        )
        if size <= 3:
            exhaustive = max(
                anchors[:, idx].max(axis=1).min()
                for idx in combinations(range(len(names)), size)
            )
            assert abs(exhaustive - best) < 1.0e-10
        picked.append(j)
    selected = set(i for j in picked for i in j) | {names.index(MARKER)}
    for i in sorted(selected):
        for z, d in zip(grid, nominal[:, i], strict=True):
            guide.append(dict(formula=names[i], log_factor=z, gap=d))
    for scenario, temp, load, left, right, entry, species in [
        ("base", 298.0, END, -3.0, 0.0, 0.0, 0.0),
        ("low_T", 288.0, END, -3.0, 0.0, 0.0, 0.0),
        ("high_T", 308.0, END, -3.0, 0.0, 0.0, 0.0),
        ("dense", 298.0, 10 * END, -3.0, 0.0, 0.0, 0.0),
        ("high_scale", 298.0, END, -3.0, 1.0, 0.0, 0.0),
        ("wider", 298.0, END, -4.0, 1.0, 0.0, 0.0),
        ("entry_02", 298.0, END, -3.0, 0.0, 0.2, 0.0),
        ("entry_05", 298.0, END, -3.0, 0.0, 0.5, 0.0),
        ("formula_02", 298.0, END, -3.0, 0.0, 0.0, 0.2),
        ("formula_05", 298.0, END, -3.0, 0.0, 0.0, 0.5),
        ("formula_10", 298.0, END, -3.0, 0.0, 0.0, 1.0),
        ("joint", 298.0, END, -3.0, 0.0, 0.2, 0.2),
    ]:
        _, k = screen(source, temp)
        for count, j in enumerate(picked, 1):
            best, choice = optimum(k, count, left, right, load, entry, species)
            frozen = optimum(k[:, j], count, left, right, load, entry, species)[
                0
            ]
            arbitrary = (
                curves(k[:, j], np.array([left, right]), load, entry)
                .min(axis=0)
                .max()
            )
            summary.append(
                dict(
                    scenario=scenario,
                    count=count,
                    temp=temp,
                    mass=load,
                    left=left,
                    right=right,
                    entry=entry,
                    species=species,
                    optimal=best,
                    original=frozen,
                    independent=arbitrary,
                    names=" ".join(names[i] for i in choice),
                )
            )
    c7 = raw[:, [names.index("C7H6O4")]]
    lines = []
    for m in (2.5, np.sqrt(0.001 * 10 ** c7.sum()), 50.0):
        for value, gap in zip(grid, curves(c7, grid, m)[:, 0], strict=True):
            lines.append(dict(mass=m, log_factor=value, gap=gap))
    return {
        "selection": pl.DataFrame(summary),
        "gaps": pl.DataFrame(guide),
        "loading_curves": pl.DataFrame(lines),
    }


def loading_choices(source):
    """Choose repeated loadings for one resolved marker under a shared K scale."""
    rows = []
    for temp in (298.0, 288.0, 308.0):
        names, raw = screen(source, temp)
        center = raw.mean(axis=0)
        for a, b, case in [(1.0, 50.0, "chamber"), (END, 10 * END, "dilution")]:
            for low, high in ((-3.0, 0.0), (-4.0, 1.0)):
                for count in (1, 2, 3):
                    ideal = (
                        low + (np.arange(count) + 0.5) * (high - low) / count
                    )
                    loads = np.clip(10 ** (center[:, None] + ideal), a, b)
                    radius = np.maximum.reduce(
                        [
                            np.full(len(names), (high - low) / 2 / count),
                            np.log10(a) - center - low,
                            high - np.log10(b) + center,
                        ]
                    )
                    for entry in (0.0, 0.2, 0.5):
                        dist = np.maximum(
                            0.0, np.ptp(raw, axis=0) / 2 - entry
                        ) * np.log(10)
                        gap = np.sinh(dist) / (
                            np.cosh(dist) + np.cosh(np.log(10) * radius)
                        )
                        order = rankdata(-gap, method="min")
                        for ix in range(len(names)):
                            if order[ix] == 1 or names[ix] in (
                                MARKER,
                                "C7H6O4",
                                "C16H14O4",
                                "C9H6O4",
                            ):
                                v = np.log10(loads[ix]) - center[ix]
                                exact_radius = max(
                                    v[0] - low,
                                    high - v[-1],
                                    max(np.diff(v) / 2, default=0.0),
                                )
                                assert abs(exact_radius - radius[ix]) < 1e-10
                                rows.append(
                                    dict(
                                        formula=names[ix],
                                        scenario=case,
                                        temp=temp,
                                        count=count,
                                        low=low,
                                        high=high,
                                        entry=entry,
                                        first=loads[ix, 0],
                                        last=loads[ix, -1],
                                        middle=loads[ix, count // 2],
                                        radius=radius[ix],
                                        gap=gap[ix],
                                        rank=int(order[ix]),
                                    )
                                )
    return pl.DataFrame(rows)
