"""Finite-box observables for two equal-density, neutral material tags."""

from math import fsum, pi

import numpy as np

EDGES = (11.5, 13.5, 15.0, 19.5, 20.4)
V0 = 4 * pi / 3 * 1e-24
S0 = 4 * pi * 1e-16
NAMES = (
    ("number", "area_m2", "volume_second_m6", "mixed")
    + tuple(
        f"{kind}_{edge}"
        for kind in ("count", "mass", "A", "B")
        for edge in EDGES
    )
    + ("bin1", "bin2", "bin3", "bin4", "bin5", "overflow")
)


def individual(counts, ratio):
    """Reduce the continuous-time state using integer material volumes."""
    rows = [(n, a, ratio * b, a + ratio * b) for (a, b), n in counts.items()]
    number = sum(row[0] for row in rows)
    area = S0 * fsum(n * size ** (2 / 3) for n, _, _, size in rows)
    second = V0**2 * sum(n * size**2 for n, _, _, size in rows)
    mixed = sum(n for n, a, b, size in rows if 10 * min(a, b) >= size)
    result = [number, area, second, mixed / number]
    bins = [0] * (len(EDGES) + 1)
    for n, _, _, size in rows:
        bins[sum(1000 * size > edge**3 for edge in EDGES)] += n
    for column in (None, 3, 1, 2):
        values = [
            (r[0] if column is None else r[0] * r[column], r[3]) for r in rows
        ]
        total = sum(x for x, _ in values)
        for edge in EDGES:
            result.append(
                sum(x for x, s in values if 1000 * s <= edge**3) / total
            )
    return np.array([*result, *(x / number for x in bins)])


def grouped(state, monomer_mass, ratio):
    """Use actual particle radii and masses, independently of the reference."""
    live = state.population[0] > 0
    weights = state.population[0, live]
    mass = state.masses[0, live]
    if np.any(state.charge):
        raise ArithmeticError("non-neutral state")
    radius = state.radii[0, live]
    units = mass / np.array([monomer_mass, ratio * monomer_mass])
    tags = np.rint(units)
    if not np.allclose(units, tags, rtol=2e-12, atol=0):
        raise ArithmeticError("off-lattice mass")
    fraction = tags * np.array([1, ratio])
    mixed = np.min(fraction, axis=1) * 10 >= fraction.sum(axis=1)
    number = weights.sum()
    volume = mass.sum(axis=1) / 1400
    result = [
        number,
        weights @ (4 * pi * radius**2),
        weights @ volume**2,
        weights[mixed].sum() / number,
    ]
    index = np.searchsorted(EDGES, radius * 1e9, side="left")
    for measure in (
        weights,
        weights * volume,
        weights * mass[:, 0],
        weights * mass[:, 1],
    ):
        total = measure.sum()
        if total <= 0:
            raise ArithmeticError("missing material")
        result.extend(
            measure[index <= i].sum() / total for i in range(len(EDGES))
        )
    result.extend(
        np.bincount(index, weights, minlength=len(EDGES) + 1) / number
    )
    return np.array(result)
