"""Check all six reference sampling designs independently with SciPy."""

import numpy as np
from scipy.stats import hypergeom
from verify import DATA, read


def check(row, bulk):
    L = int(row["large_max"] if bulk else row["large"])
    S = int(row["small_min"] if bulk else row["small"])
    Smax = int(row["small_max"]) if bulk else S
    t = int(row["large_ec_min"] if bulk else row["large_ec"])
    tmax = int(row["large_ec_max"]) if bulk else t
    E = int(row["ec"]) if bulk else t + int(row["small_ec"])
    rule = int(row["allowed"])
    if not row["total"]:
        assert rule == 2 and (t - 1) * S <= (E - t + 1) * L
        return
    x, y = int(row["take_large"]), int(row["take_small"])

    def eval_all(ss, tt, a, x, y):
        # Compute the least number of missed small positives under the null.
        m = ss - (E - tt)
        b = np.maximum(0, np.ceil((tt - a) * ss / L).astype(int) - (E - tt))
        y = np.minimum(y, m)
        p = hypergeom.pmf(0, tt, a, x)
        pp = hypergeom.pmf(1, tt, a, x)
        r = hypergeom.pmf(0, m, b, y)
        rr = hypergeom.pmf(1, m, b, y)
        return (
            p * r
            + (p * rr + pp * r if rule else 0)
            + (pp * rr if rule == 2 else 0)
        )

    tt, ss, a = np.meshgrid(
        np.arange(t, tmax + 1), np.arange(S, Smax + 1), np.arange(tmax + 1)
    )
    sel = tt >= a
    worst = np.max(eval_all(ss[sel], tt[sel], a[sel], x, y))
    assert abs(float(row["worst"]) - worst) < 1.0e-10 and worst <= 0.05 + 1e-10
    xx = np.arange(min(t, x + y - 1) + 1)
    ss, a = np.meshgrid(np.arange(S, Smax + 1), np.arange(t + 1))
    v = eval_all(
        ss.ravel()[:, None],
        t,
        a.ravel()[:, None],
        xx[None, :],
        (x + y - 1 - xx)[None, :],
    )
    best_less = v.max(axis=0).min()
    assert best_less > 0.05, (row, best_less)
    return worst, best_less


if __name__ == "__main__":
    count = 0
    for key in ["relabel", "envelope"]:
        for row in read(DATA / "figure-data.zip", key):
            check(row, key == "envelope")
            count += 1
    assert count == 90
    print("Verified", count, "designs including the infeasible case.")
