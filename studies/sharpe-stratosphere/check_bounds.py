"""Check the 550 nm bounds by solving directly for EC mass shares.

Uses the same single-particle optics as the study. This independent
population formulation has no flight-assignment variables. Each unknown
already identifies the flight, host bin, core diameter and displacement.
It starts from published bar heights and positions, and reads the reported
objective values only for the last comparison.
"""

import csv
from functools import lru_cache
from io import StringIO
from math import pi
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from eccentric import cross_sections
from scipy import sparse
from scipy.optimize import linprog

DATA = (
    Path(__file__).resolve().parents[2]
    / "website/public/study-data/sharpe-stratosphere"
)


def read(name, archive="digitizations"):
    with ZipFile(DATA / (archive + ".zip")) as z:
        return list(csv.DictReader(StringIO(z.read(name + ".csv").decode())))


def incidence(flights):
    """Read the EC heights in Figure 3A and condition on Table S1 counts."""
    axes = {
        int(r["flight"]): float(r["inset_bottom"]) - float(r["inset_top"])
        for r in read("frame")
    }
    groups = {}
    bars = read("bars")
    for f, rec in flights.items():
        pixels = {
            int(r["j"]): min(1, float(r["ec_px"]) / axes[f])
            * max(1, float(r["height_px"]))
            for r in bars
            if int(r["flight"]) == f
            and int(r["occupied"])
            and -16 <= int(r["j"]) <= -2
            and float(r["ec_px"]) > 0
        }
        for j, v in pixels.items():
            groups[f, j] = v / sum(pixels.values()) * int(rec["ec"]) / 135
    assert abs(sum(groups.values()) - 1) < 1e-9
    return groups


@lru_cache(None)
def optics(j):
    """Return the responses in one populated size bin, using nm and m²/g EC."""
    diameter = 1000 * 10 ** ((j + 0.5) / 16)
    table = []
    for c in range(40, 301, 10):
        q = c / diameter
        if q > 0.875:
            continue
        stop = 0.975 - q
        offsets = {round(k / 40, 12) for k in range(40) if k / 40 < stop}
        offsets.add(round(stop, 12))
        u = np.array(sorted(offsets))
        area = cross_sections(diameter, 550, q, u, order=28, inner=14)[:, 2]
        mac = area * 1000 / (pi / 6 * 1.8 * c**3)
        load = 1.8 * c**3 / (1.8 * c**3 + 1.65 * (diameter**3 - c**3))
        table.extend(
            (c, load, dist, value) for dist, value in zip(u, mac, strict=True)
        )
    return table


def certify(name, cost, eq, targets, ub, added, max_scale):
    """Bound primal cost using inequality signs and residual reduced costs."""
    a = sparse.vstack(eq + added, format="csr")
    y = np.r_[targets, np.zeros(len(added))]
    res = linprog(
        cost,
        ub,
        np.zeros(ub.shape[0]),
        a,
        y,
        method="highs-ipm",
        options={
            "primal_feasibility_tolerance": 1e-8,
            "dual_feasibility_tolerance": 1e-8,
        },
    )
    if not res.success:
        raise RuntimeError(res.message)
    v = res.x
    error = max(abs(a @ v - y).max(), (ub @ v).max(), -v.min())
    # Nonpositive inequality prices are dual feasible up to the reduced
    # costs below. Each population has unit mass and t cannot exceed
    # (100/40)^3, so even negative residuals have a bounded effect.
    p = res.eqlin.marginals
    r = cost - a.T @ p - ub.T @ np.minimum(0, res.ineqlin.marginals)
    first, second = np.split(r[:-1], 2)
    upper = (
        -y @ p
        - min(0, first.min())
        - min(0, second.min())
        - max_scale * min(0, r[-1])
    )
    found = -cost @ v
    expected = next(
        float(t["width"])
        for t in read("widths", "figure-data")
        if t["case"] == "nominal"
        and t["test"] == name
        and t["wave_nm"] == "550"
    )
    print(
        name,
        "attained",
        round(found, 9),
        "dual upper",
        round(upper, 9),
        "reference",
        round(expected, 9),
        "residual",
        error,
        flush=True,
    )
    assert (
        error < 3e-7
        and abs(found - expected) < 1e-5
        and abs(upper - found) < 1e-5
    )


def main():
    flights = {int(r["flight"]): r for r in read("flights")}
    groups = incidence(flights)
    obs = [int(r["radial_bin"]) for r in read("marks")]
    assert len(obs) == 136
    states = [(f, j, *r) for f, j in groups for r in optics(j)]
    flight, host, core, load, u, mac = np.array(states).T
    inverse = (100 / core) ** 3
    # Each variable w is a fraction of the total EC mass. One extra
    # variable t equals the sum of inverse*w on either side. Using one t
    # imposes equal EC mass per carrier, hence equal total EC mass.
    n = len(states)
    print(n, "states per population in", len(groups), "flight and host bins")
    eq, targets, limits = [], [], []

    def row(z, side, const):
        population = sparse.csr_matrix(z)
        zero = sparse.csr_matrix((1, n))
        blocks = [zero, population] if side else [population, zero]
        return sparse.hstack([*blocks, sparse.csr_matrix([[const]])])

    def same(z):
        return sparse.csr_matrix(np.r_[z, -z, 0.0])

    def projection(k):
        return 1 - np.sqrt(
            np.maximum(0, 1 - ((k / 10) / np.maximum(u, 1e-15)) ** 2)
        )

    for side in range(2):
        eq.append(row(np.ones(n), side, 0))
        targets.append(1)
        for (f, j), freq in groups.items():
            eq.append(row(((flight == f) & (host == j)) * inverse, side, -freq))
            targets.append(0)
        for f, rec in flights.items():
            share = float(rec["ec_pct"]) / 100
            count = int(rec["n_stxm"]) / 135
            z = inverse * load * (flight == f)
            limits.append(row(z, side, -(share + 0.0005) * count))
            limits.append(row(-z, side, (share - 0.0005) * count))
        for k in range(1, 10):
            prob = sum(j < k for j in obs) / len(obs)
            z = inverse * projection(k)
            limits.append(row(z, side, -prob - 0.116))
            limits.append(row(-z, side, prob - 0.116))
    # One host mass equality is implied by the unit sums.
    for j in sorted(set(host))[:-1]:
        eq.append(same((host == j).astype(float)))
        targets.append(0)
    ub = sparse.vstack(limits, format="csr")
    cost = np.r_[-mac, mac, 0.0]
    tests = {
        "mass": [],
        "mass_d43": [same(core / 100)],
        "mass_shared_cdf": [
            same(inverse * projection(k)) for k in range(1, 10)
        ],
        "mass_radial": [same(u**2 * (host == j)) for j in sorted(set(host))],
    }
    for name, added in tests.items():
        certify(name, cost, eq, targets, ub, added, max(inverse))


if __name__ == "__main__":
    main()
