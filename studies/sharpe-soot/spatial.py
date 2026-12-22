"""Randomization test of the measured spatial labels in the flaming example."""

import numpy as np
import polars as pl
from scipy import sparse
from scipy.ndimage import distance_transform_edt
from scipy.spatial.distance import cdist


def read(root):
    """Return eligible site coordinates, labels and edge distances."""
    f = pl.read_csv(root / "sites.csv").filter(pl.col("panel") == "4b")
    return (
        f.select("row", "column").to_numpy(),
        f["soot"].to_numpy(),
        f["edge"].to_numpy(),
    )


def tosparse(m):
    """Store only the active neighbors for each site."""
    return sparse.csr_matrix(m, dtype=np.float64)


def diskstats(dist, k, painted):
    """Calculate the sampling variance at eligible disk centers."""
    mask = dist <= k
    n = mask.sum(1)
    coords = np.arange(-k, k + 1) ** 2
    area = (np.add.outer(coords, coords) <= k * k).sum()
    keep = n >= area / 2
    mask = mask[keep]
    n = n[keep]
    total = len(dist)
    return tosparse(mask), np.sqrt(
        n * (total - n) / (total - 1) * painted * (1 - painted)
    )


def measure(  # noqa: C901 (joint permutation statistics)
    pos, z, edge, draws=19999, seed=66359, group="none", details=None
):
    """Compare spatial statistics with fixed-count permutations."""
    n = len(z)
    p = z.mean()
    y, x = pos.T
    a = np.zeros((y.max() + 3, x.max() + 3), bool)
    a[y + 1, x + 1] = True
    near = distance_transform_edt(a)[y + 1, x + 1]
    dist = cdist(pos, pos)
    # scale all score families using the same exchangeable randomization
    vectors = np.column_stack([x, y, edge, near]).astype(float)
    vectors -= vectors.mean(0)
    ij = np.triu_indices(n, 1)
    i, j = ij
    d = dist[ij]

    # adjacent pairs, disjoint annuli and axial lags
    def neighbors(ok):
        return i[ok], j[ok]

    e, f = neighbors(d == 1)
    lags = {
        f"{'row' if k else 'column'}_{s}": neighbors(
            (d == s) & (pos[i, k] == pos[j, k])
        )
        for k in [0, 1]
        for s in range(1, 11)
    }
    rings = {
        f"band_{s}": tosparse(np.triu((dist >= s - 1) & (dist < s + 1), 1))
        for s in range(2, 15, 2)
    }
    disks = {f"disk_{s}": diskstats(dist, s, p) for s in [2, 4, 8]}
    rng = np.random.default_rng(seed)
    levels = {
        "none": np.zeros(n),
        "whole": np.floor(edge),
        "ec": np.floor(near),
        "both": np.floor(edge) * 100 + np.floor(near),
        "whole2": np.floor((edge - 1) / 2),
        "whole4": np.floor((edge - 1) / 4),
    }[group]
    strata = [np.flatnonzero(levels == i) for i in np.unique(levels)]

    def perm():
        new = z.copy()
        for indices in strata:
            new[indices] = rng.permutation(z[indices])
        return new

    def stream(b):
        if b == 0:
            yield z
        for _ in range(128 if b else 127):
            yield rng.permutation(z) if group == "none" else perm()

    out = []
    for b in range(0, draws + 1, 128):
        labels = np.array(list(stream(b))[: draws + 1 - b], float).T.copy(
            order="C"
        )
        v = labels - p
        sums = {"boundaries": np.sum(labels[e] != labels[f], axis=0)}
        sums.update(
            zip(["x", "y", "whole_edge", "ec_edge"], vectors.T @ v, strict=True)
        )
        for key, (r, c) in lags.items():
            sums[key] = (v[r] * v[c]).mean(axis=0) / (p * (1 - p))
        for key, mat in rings.items():
            sums[key] = (v * (mat @ v)).sum(axis=0) / (mat.nnz * p * (1 - p))
        for key, (mat, se) in disks.items():
            sums[key] = np.abs((mat @ v) / se[:, None]).max(axis=0)
        out.append(np.array(list(sums.values())).T)
    w = np.round(np.concatenate(out), 10)
    np.testing.assert_equal(w.shape, (draws + 1, len(sums)))
    # use all rows, including observed, for exchangeable studentization
    ctr = w.mean(0)
    sd = w.std(0, ddof=1)
    score = np.abs((w - ctr) / sd)
    extreme = score[:, 1:].max(1)
    result = []
    for idx, key in enumerate(sums):
        target = w[0, idx]
        result.append(
            dict(
                test=key,
                observed=target,
                mean=ctr[idx],
                sd=sd[idx],
                lo=np.quantile(w[:, idx], 0.025),
                hi=np.quantile(w[:, idx], 0.975),
                raw=(score[:, idx] >= score[0, idx] - 1e-9).mean(),
                family=(extreme >= score[0, idx] - 1e-9).mean()
                if idx
                else None,
            )
        )
    exact = len(e) * 2 * p * (1 - p) * n / (n - 1)
    if group == "none":
        result[0]["raw"] = (
            abs(w[:, 0] - exact) >= abs(w[0, 0] - exact) - 1e-9
        ).mean()
    print(
        n,
        p,
        len(e),
        exact,
        "max",
        extreme[0],
        "p",
        np.mean(extreme >= extreme[0] - 1e-9),
    )
    if details is not None:
        details.update(
            extreme=extreme, ctr=ctr, sd=sd, raw=w.copy(), flags=list(sums)
        )
    return pl.DataFrame(result)


def experiment(root):
    """Check the primary randomization and post hoc restricted permutations."""
    info = {}
    initial = measure(*read(root), details=info)
    initial.write_csv(root / "shuffle.csv")
    vals = []
    for i, key in enumerate(["whole", "ec", "whole2", "whole4", "both"]):
        t = measure(*read(root), draws=9999, seed=72389 + i, group=key)
        vals.append(t.with_columns(pl.lit(key).alias("group")))
    pl.concat(vals).write_csv(root / "condition.csv")
    return info
