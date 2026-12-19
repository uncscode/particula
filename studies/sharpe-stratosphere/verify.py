"""Verify saved extremal populations using independent MSTM efficiencies.

This reduction uses neither the study's optical code nor the constraint
generator. It checks the attainable gaps. The upper certificate is computed
by separate one-sided optimizations in estimator.py.
"""

import argparse
import csv
from collections import Counter, defaultdict
from io import TextIOWrapper
from math import isclose, log, pi, sqrt
from pathlib import Path
from zipfile import ZipFile

DATA = (
    Path(__file__).resolve().parents[2]
    / "website/public/study-data/sharpe-stratosphere"
)


def read(path, key):
    with ZipFile(path) as z, z.open(key + ".csv") as source:
        return list(csv.DictReader(TextIOWrapper(source, encoding="utf-8")))


def compare(a, b, tol=1.0e-6):
    assert isclose(a, b, abs_tol=tol, rel_tol=0), (a, b, tol)


def same(a, b):
    for k in set(a) | set(b):
        compare(a.get(k, 0), b.get(k, 0))


def check(results=DATA / "figure-data.zip", source=DATA / "digitizations.zip"):
    def xyz(row):
        return tuple(float(row[key]) for key in ("d_nm", "core_nm", "u"))

    reference = {
        xyz(row): float(row["qabs"]) for row in read(source, "mstm_witness")
    }
    records = read(results, "populations")
    flights = read(source, "flights")
    assigned = read(results, "assignments")
    marks = read(source, "marks")
    target = [
        sum(int(r["radial_bin"]) < j for r in marks) / len(marks)
        for j in range(1, 10)
    ]
    panels = read(results, "sizes")
    for item in read(results, "widths"):
        test = item["test"]
        if item["case"] != "nominal" or int(item["wave_nm"]) != 550:
            continue
        if not any(r["test"] == test for r in records):
            continue
        pop = []
        for side in ("A", "B"):
            weights = defaultdict(float)
            allocated = defaultdict(float)
            by_flight = defaultdict(float)
            load = defaultdict(float)
            mass = defaultdict(float)
            pooled = defaultdict(float)
            total = area = diameter = entropy = number = 0.0
            cdf = [0.0] * 9
            for r in records:
                if r["test"] != test or r["side"] != side:
                    continue
                d, c, u = key = xyz(r)
                x = float(r["carrier_share"])
                assert x >= 0 and 40 <= c <= 300 and c / d + u <= 0.97500001
                number += x
                weights[d, c] += x
                # nm² and fg. 1 nm²/fg = 0.001 m²/g.
                area += x * reference[key] * pi * d * d / 4
                e = 1.8 * pi * c**3 / 6 * 1e-6
                h = 1.65 * pi * (d**3 - c**3) / 6 * 1e-6
                total += x * e
                diameter += x * e * c
                entropy -= x * (e * log(e / (h + e)) + h * log(h / (h + e)))
                bucket = (
                    sum(d >= edge for edge in [200, 300, 400, 500])
                    if test.startswith("five_")
                    else d
                )
                mass[bucket] += x * e
                pooled[c] += x
                for j in range(9):
                    edge = (j + 1) * 0.1
                    cdf[j] += x * (
                        1.0 if u <= edge else 1 - sqrt(1 - (edge / u) ** 2)
                    )
            compare(number, 1.0)
            assert (
                max(abs(a - b) for a, b in zip(cdf, target, strict=True))
                <= 0.1160001
            )
            for r in assigned:
                if r["test"] != test or r["side"] != side:
                    continue
                d, c = float(r["d_nm"]), float(r["core_nm"])
                x = float(r["carrier_share"])
                allocated[d, c] += x
                by_flight[r["flight"], d] += x
                load[r["flight"]] += (
                    x * 1.8 * c**3 / (1.65 * d**3 + 0.15 * c**3)
                )
            same(weights, allocated)
            for row in flights:
                f = row["flight"]
                n = float(row["ec"])
                sizes = {
                    float(r["d_nm"]): float(r["ec"])
                    for r in panels
                    if r["flight"] == f and -16 <= int(r["j"]) <= -2
                }
                for d, x in sizes.items():
                    compare(by_flight[f, d], n * x / sum(sizes.values()) / 135)
                mean = load[f] * 135 / float(row["n_stxm"])
                assert abs(mean - float(row["ec_pct"]) / 100) <= 0.0005001
            mac = 0.001 * area / total
            compare(mac, float(item[f"mac_{side.lower()}"]), 0.003)
            pop.append(
                (
                    mac,
                    total,
                    diameter / total,
                    entropy / total,
                    mass,
                    pooled,
                    weights,
                )
            )
        a, b = pop
        compare(a[1], b[1])
        if test in (
            "mass",
            "five_mass",
            "mass_binary",
            "mass_d43",
            "five_d43",
            "joint",
        ):
            same(a[4], b[4])
        if test.endswith("d43"):
            compare(a[2], b[2], 1e-4)
        if test == "mass_binary":
            compare(a[3], b[3])
        if test == "core_spectrum":
            same(a[5], b[5])
        if test == "joint":
            same(a[6], b[6])
        gap = a[0] - b[0]
        compare(gap, float(item["width"]), 0.004)
        print(f"{test} MSTM {gap:.6f} reference {float(item['width']):.6f}")


def linkage(
    results=DATA / "figure-data.zip", source=DATA / "digitizations.zip"
):
    """Check primal feasibility and an upper bound on every allowed pairing."""
    flights = read(source, "flights")
    sizes = read(results, "sizes")
    bands = [200.0, 300.0, 400.0, 500.0]

    def group(d):
        return sum(d >= b for b in bands)

    frequency = []
    means = []
    errors = []
    for flight in flights:
        carrier = int(flight["ec"])
        count = int(flight["n_stxm"])
        scale = count / carrier
        means.append(scale * float(flight["ec_pct"]) * 0.01)
        errors.append(scale * 0.0005)
        weights = [0.0] * 5
        for row in sizes:
            if row["flight"] == flight["flight"] and -16 <= int(row["j"]) <= -2:
                weights[group(float(row["d_nm"]))] += float(row["ec"])
        frequency.extend(w / sum(weights) * carrier / 135 for w in weights)
    library = {}
    for j, row in enumerate(read(source, "adda"), start=2):
        m = float(row["mass"]) * 1e15
        r = float(row["Rbc"])
        c = (6.0e6 * m / (pi * 1.8)) ** (1 / 3)
        d = c * (1 + 1.5 * r) ** (1 / 3)
        if 40 <= c <= 300 and 100 <= d < 866 and c / d <= 0.875 and r > 0:
            library[j] = (
                m,
                r,
                c,
                d,
                int(float(row["Df"]) == 3),
                1000 * float(row["Cabs"]) / m,
            )
    assert len(library) == 284
    for test in ("none", "pooled", "linked"):
        coeff = sorted(
            (int(row["index"]), float(row["value"]))
            for row in read(results, "dual")
            if row["test"] == test
        )
        key = {
            (int(row["flight"]), int(row["row_a"]), int(row["row_b"])): float(
                row["bc_share"]
            )
            for row in read(results, "coupling")
            if row["test"] == test
        }
        vec = [value for j, value in coeff]
        equal = 72 + int(test == "pooled")
        assert len(vec) == equal + 24 and min(vec[equal:]) >= -1e-9
        total = [0.0] * len(vec)
        gap = 0.0
        slack = float("inf")
        n = 0
        for i, (m, r, c, d, a, y) in library.items():
            band = group(d)
            for j, (p, s, h, k, b, z) in library.items():
                if group(k) != band or (test == "linked" and a != b):
                    continue
                if 2 * abs(c - h) > 0.02 * (c + h) or 2 * abs(d - k) > 0.02 * (
                    d + k
                ):
                    continue
                for f, flight in enumerate(flights):
                    slot = f * 5 + band
                    if frequency[slot] == 0:
                        continue
                    n += 1
                    lhs = [1.0] + [0.0] * 10 + [(c - h) / 100]
                    lhs[1 + band] = r - s
                    lhs[6 + band] = 1 / m - 1 / p
                    for mass in (m, p):
                        lhs.extend(
                            ((u == slot) - w) / mass
                            for u, w in enumerate(frequency)
                        )
                    if test == "pooled":
                        lhs.append(a - b)
                    for mass, ratio in ((m, r), (p, s)):
                        residual = 1 / (1 + ratio) - means[f]
                        for sign in (1, -1):
                            lhs.extend(
                                (sign * residual - errors[f]) / mass
                                if f == t
                                else 0.0
                                for t in range(6)
                            )
                    price = sum(u * v for u, v in zip(lhs, vec, strict=True))
                    slack = min(slack, price - (y - z))
                    x = key.pop((int(flight["flight"]), i, j), 0.0)
                    assert x >= 0.0
                    if x:
                        gap += x * (y - z)
                        total = [
                            t + x * v for t, v in zip(total, lhs, strict=True)
                        ]
        assert not key
        compare(total[0], 1.0)
        assert max(map(abs, total[1:equal])) < 1.0e-6
        assert max(total[equal:]) < 1.0e-6 and slack >= -1.0e-6
        compare(gap, vec[0])
        selected = [
            row
            for row in read(results, "linkage")
            if row["test"] == test
            and row["case"] == "range"
            and float(row["tol"]) == 0.02
        ]
        assert len(selected) == 1 and n == int(selected[0]["n_pairs"])
        compare(gap, float(selected[0]["width"]))
        print(
            f"{test} {n} pairs, attained {gap:.7f}, upper {vec[0]:.7f}, slack {slack:.2g}"
        )


def check_whole(
    results=DATA / "figure-data.zip", source=DATA / "digitizations.zip"
):
    """Verify matched hosts, mass and independent optics for integer pairs."""

    def key(d, c, u):
        return tuple(float(v) for v in (d, c, u))

    reference = {
        key(row["d_nm"], row["core_nm"], row["u"]): float(row["qabs"])
        for row in read(source, "mstm_whole")
    }
    assert len(reference) == 758
    states = read(results, "whole_carriers")
    differences = []
    for model in read(results, "whole"):
        if not model["mac_a"]:
            continue
        selected = [r for r in states if r["index"] == model["index"]]
        assert len(selected) == 135
        assert sum(float(r["observed_fraction"]) > 0 for r in selected) == 89
        macs = []
        cells = []
        for side in ("a", "b"):
            mass = area = 0
            assigned = defaultdict(float)
            for r in selected:
                d, c, u = float(r["d_nm"]), float(r["c_" + side]), float(r["u"])
                assert 0 <= u and c / d + u <= 1.0000001
                assert float(model["minimum"]) - 1e-7 <= c <= 300.0000001
                if float(r["observed_fraction"]) > 0:
                    compare(float(r["c_a"]), float(r["c_b"]))
                    load = 1.8 * c**3 / (1.65 * d**3 + 0.15 * c**3)
                    compare(load, float(r["observed_fraction"]), 0.0250001)
                m = 1.8 * pi / 6 * c**3 * 1e-6
                mass += m
                assigned[r["flight"], d] += m
                area += pi / 4 * d * d * reference[key(d, c, u)]
            cells.append(assigned)
            macs.append(0.001 * area / mass)
            compare(macs[-1], float(model["mac_" + side]), 0.002)
        same(*cells)
        differences.append(abs(macs[0] - macs[1] - float(model["gap"])))
    assert len(differences) == 12 and max(differences) < 0.0001
    print("12 whole pairs, maximum gap difference", max(differences))


def compare_replay(candidate):
    """Check every stored CSV field exactly, allowing permutations of rows."""

    def table(archive, name):
        with archive.open(name) as member:
            reader = csv.reader(TextIOWrapper(member, encoding="utf-8"))
            header = next(reader)
            return header, Counter(tuple(row) for row in reader)

    with (
        ZipFile(DATA / "figure-data.zip") as expected,
        ZipFile(candidate) as replay,
    ):
        names = expected.namelist()
        assert len(names) == len(set(names))
        assert sorted(names) == sorted(replay.namelist())
        count = 0
        for name in names:
            columns, rows = table(expected, name)
            if (columns, rows) != table(replay, name):
                raise ValueError(
                    f"Changed headings, values or duplicate counts in {name}"
                )
            count += rows.total()
        print(
            f"Exact agreement for {count} rows in {len(names)} tables, ignoring row order."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay",
        type=Path,
        help="Also check all fields against a complete replay ZIP",
    )
    args = parser.parse_args()
    results = args.replay or DATA / "figure-data.zip"
    if args.replay:
        compare_replay(results)
    check_whole(results)
    check(results)
    linkage(results)
