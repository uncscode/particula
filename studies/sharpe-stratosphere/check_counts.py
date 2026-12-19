"""Alternate formulation. Eliminate the continuous counts-per-pixel variable."""

import numpy as np
from scipy.optimize import LinearConstraint, milp
from verify import DATA, read


def source(name):
    return read(DATA / "digitizations.zip", name)


def check(f, r, expect):
    """Verify the count box and least number of false large positives."""
    limits = next(
        row
        for row in read(DATA / "figure-data.zip", "count_limits")
        if int(row["flight"]) == f and row["ovf"] == "8"
    )
    bars = [
        v
        for v in source("bars")
        if int(v["flight"]) == f and v["occupied"] == "1"
    ]
    metadata = [row for row in source("frame") if int(row["flight"]) == f][0]
    width = float(metadata["inset_bottom"]) - float(metadata["inset_top"])
    s2 = [v for v in source("s2") if int(v["flight"]) == f][0]

    def columns(name):
        return {v["j"]: v for v in source(name) if int(v["flight"]) == f}

    classes = columns("classes")
    org = columns("ovf2")
    # Per bar total, OC, inorganic, EC and five of the six OVF bin counts.
    x = np.eye(len(bars) * 9).reshape((len(bars), 9, -1))
    n, oc, ino, ec = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
    var = x[:, 4:]
    lower = []
    upper = []
    rows = []

    def add(obj, lo, hi):
        rows.append(obj)
        lower.append(lo)
        upper.append(hi)

    def interval(s, amount, target, margin):
        add(amount - s * (target - margin), 0, np.inf)
        add(amount - s * (target + margin), -np.inf, 0)

    # The intervals for a common counts-per-pixel scale intersect exactly
    # when every lower limit lies below every upper limit. Cross-multiply
    # positive denominators. A nonpositive lower bar height gives no upper
    # limit and the corresponding pairwise condition holds automatically.
    for k, b in enumerate(bars):
        S = n[k]
        j = b["j"]
        h = float(b["height_px"])
        add(S, 1, np.inf)
        for q, b2 in enumerate(bars):
            add((h + 3) * n[q] - (float(b2["height_px"]) - 3) * S, 0, np.inf)
        add(S - oc[k] - ino[k] - ec[k], 0, np.inf)
        w = classes[j]
        tot = sum(float(v) for key, v in w.items() if key.endswith("_px"))
        frac = float(b["ec_px"]) / width
        interval(S, ec[k], frac, 3 / width)
        if frac == 0:
            add(ec[k], 0, 0)
        interval(S, oc[k], float(w["oc_px"]) / tot, 3 / width)
        interval(S, ec[k] + ino[k], frac + float(w["in_px"]) / tot, 3 / width)
        add(S - var[k].sum(0), 0, np.inf)
        for idx in range(5):
            interval(
                S,
                var[k, : idx + 1].sum(0),
                sum(int(org[j][f"b{i}"]) for i in range(idx + 1)) / 135,
                8 / 135,
            )
    N = int(r["n_stxm"])
    E = int(r["ec"])
    for key, z in [("n_stxm", n), ("ec", ec), ("oc", oc), ("inorganic", ino)]:
        add(z.sum(0), int(r[key]), int(r[key]))
    for i, z in enumerate(list(var.sum(0)) + [n.sum(0) - var.sum((0, 1))]):
        y = float(s2[f"b{i}"])
        add(z, (y - 0.5) * N / 100, (y + 0.5) * N / 100)
    s = sum(n[k] for k, b in enumerate(bars) if -16 <= int(b["j"]) < -8)
    large = sum(n[k] for k, b in enumerate(bars) if int(b["j"]) >= -8)
    t = sum(ec[k] for k, b in enumerate(bars) if int(b["j"]) >= -8)
    matrix = LinearConstraint(np.array(rows), np.array(lower), np.array(upper))

    # Leave presolve off for this alternate system. In SciPy 1.16.2 the
    # reduction reported infeasibility for a known RF17 solution at t=20.
    def solve(objective, extra=()):
        v = milp(
            objective,
            integrality=1,
            constraints=[matrix, *extra],
            options={"presolve": False, "mip_rel_gap": 0, "time_limit": 20},
        )
        if v.status == 2:
            return None
        assert v.success, v.message
        choice = np.rint(v.x).astype(int)
        assert np.min(choice) >= 0
        for condition in [matrix, *extra]:
            residual = condition.residual(choice)
            assert min(np.min(part) for part in residual) > -1e-6
        return choice

    for label, objective in [("small", s), ("large", large), ("large_ec", t)]:
        for suffix, direction in [("min", 1), ("max", -1)]:
            value = int(solve(objective * direction) @ objective)
            assert value == int(limits[label + "_" + suffix]), (
                f,
                label,
                suffix,
                value,
            )
    smallest = int(limits["large_ec_min"])
    maxL = int(limits["large_max"])
    minS = int(limits["small_min"])
    optimum = E
    for count in range(smallest, E + 1):
        if count - (E - count) * maxL // minS >= optimum:
            break
        # Maximize ratio L/S by successive integer linear objectives.
        a, b = 0, 1
        for _ in range(100):
            choice = solve(
                a * s - b * large, [LinearConstraint(t, count, count)]
            )
            if choice is None:
                break
            nl, ns = int(choice @ large), int(choice @ s)
            if nl * b <= ns * a:
                optimum = min(optimum, count - (E - count) * a // b)
                break
            a, b = nl, ns
        else:
            raise RuntimeError()
    print(f, smallest, minS, maxL, optimum, expect, flush=True)
    assert optimum == expect


if __name__ == "__main__":
    for row, want in zip(source("flights"), [5, 16, 7, 20, 2, 19], strict=True):
        check(int(row["flight"]), row, want)
    print("All six sets of count limits and 69 disputed labels verified.")
