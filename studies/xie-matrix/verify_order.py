"""Independent LP bound over total orders. All label pairs including the missing are variables."""

import hashlib
import math
import sys
from itertools import combinations
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def records(filename):
    """Read the two oil samples independently of the main workbook parser."""
    path = Path(filename)
    expected = (
        "96f776b99e8eadb16f7f6322185f985cd46e0426498c2ae5d501c69d6a847545"
    )
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Supply the original Dataset S1 workbook.")
    return parse(path)


def parse(path):
    """Order B1 features by implied C* at 623 K and retain missing ratios."""
    with ZipFile(path) as f:
        strings = [
            "".join(a.itertext())
            for a in ET.fromstring(f.read("xl/sharedStrings.xml"))
        ]
        data = ET.fromstring(f.read("xl/worksheets/sheet2.xml"))
    oil = {"B1": {}, "B2": {}}
    for row in data.findall(".//{*}row")[1:]:
        d = {c.get("r").rstrip("0123456789"): c.findtext("{*}v") for c in row}
        if (
            not d.get("B")
            or strings[int(d["B"])] not in oil
            or int(row.get("r")) in (203, 208)
        ):
            continue
        key = strings[int(d["E"])]
        press = 10 ** float(d["AA"])
        ref = 21278.25 / (int(d["F"]) + int(d["G"]) / 4 - int(d["I"]) / 2)
        p623 = press * math.exp(
            float(d["Z"]) * 1e3 / 8.3145 * (1 / 298 - 1 / 623)
        )
        xi = float(d["K"])
        oil[strings[int(d["B"])]][key] = (
            press <= ref <= p623,
            p623 * float(d["J"]),
            xi,
        )
    selected = sorted(
        (p, key, oil["B2"][key][-1] / v if key in oil["B2"] else None)
        for key, (ok, p, v) in oil["B1"].items()
        if ok
    )
    return selected


def verify(group):
    """Constrain every pair by interval precedence and all triangle relations."""
    n = len(group)
    pairs = list(combinations(range(n), 2))
    # binary x[i,j] = 1 when i comes first. Transitivity 0<=xij+xjk-xik<=1.
    row = []
    col = []
    v = []
    for j, (a, b, c) in enumerate(combinations(range(n), 3)):
        row.extend([j] * 3)
        col.extend(
            [pairs.index((a, b)), pairs.index((b, c)), pairs.index((a, c))]
        )
        v.extend([1, 1, -1])
    a = coo_matrix((v, (row, col))).toarray()
    ub = np.vstack([a, -a])
    b = np.r_[np.ones(a.shape[0]), np.zeros(a.shape[0])]

    def extreme(factor, sign):
        space = []
        for i, j in pairs:
            h, k = group[i][2], group[j][2]
            if h is None or k is None:
                space.append((0, 1))
            elif h * factor**2 < k:
                space.append((1, 1))
            elif k * factor**2 < h:
                space.append((0, 0))
            else:
                space.append((0, 1))
        ans = linprog(
            np.full(len(pairs), sign),
            A_ub=ub,
            b_ub=b,
            bounds=space,
            method="highs-ds",
        )
        # Relaxation allows fractional assignments. An integral optimizer supplies a witness.
        assert ans.success and max(abs(ans.x - np.rint(ans.x))) < 1e-10
        return round(2 * sum(ans.x) - len(pairs))

    print(n, extreme(1.0, 1), extreme(1.0, -1), extreme(1.0414, -1))
    left, right = 1.0, 1.2
    for i in range(32):
        m = (left + right) * 0.5
        if extreme(m, -1) < 0:
            left = m
        else:
            right = m
    print(n, left, right, extreme(left, -1), extreme(right, -1))

    target = {24: 1.06800570928, 20: 1.16691643230}[n]
    assert abs(left - target) < 1.0e-9 and extreme(left, -1) < 0 <= extreme(
        right, -1
    )


if __name__ == "__main__":
    data = records(sys.argv[1])
    verify(data)
    verify([x for x in data if x[2] is not None])
