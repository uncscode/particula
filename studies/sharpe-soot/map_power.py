"""What structure could an adjacency statistic detect at fixed occupancy?"""

from pathlib import Path

import numpy as np
import polars as pl
from repeat import wilson
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist
from spatial import diskstats, measure, read


def powers(pos, z, edge, reference, nsim=2000):
    """Permute a subset of each synthetic correlated binary map."""
    n = len(z)
    dist = cdist(pos, pos)
    u, v = np.nonzero(np.triu(dist == 1, 1))
    expected = len(u) * 2 * z.mean() * (1 - z.mean()) * n / (n - 1)
    null = np.sort(np.abs(reference["raw"][:, 0] - expected))
    y, x = pos.T
    labels = int(z.sum())
    rng = np.random.default_rng(37419)
    for name in ["patch", "edge", "smooth1", "smooth3", "iid"]:
        probs = np.arange(11) / 10
        hits = np.zeros(11, dtype=int)
        pairs = np.zeros(11)
        for start in range(0, nsim, 50):
            b = min(nsim - start, 50)
            if name == "edge":
                a = -edge + rng.random((b, n)) * 0.1
            elif name == "patch":
                centers = rng.integers(n, size=b)
                a = -dist[centers] + rng.random((b, n)) * 0.01
            elif name == "iid":
                a = rng.standard_normal((b, n))
            else:
                noise = rng.standard_normal((b, y.max() + 9, x.max() + 9))
                a = gaussian_filter(
                    noise, (0.0, int(name[-1]), int(name[-1])), mode="wrap"
                )[:, y + 4, x + 4]
            threshold = np.partition(a, n - labels, axis=1)[:, n - labels]
            flags = a >= threshold[:, None]
            np.testing.assert_array_equal(flags.sum(1), labels)
            rows = np.arange(b)[:, None]
            order = np.argsort(rng.random((b, n)), axis=1)
            for k, p in enumerate(probs):
                exchange = order[:, round(p * n) :]
                draw = flags.copy()
                draw[rows, exchange] = rng.permuted(
                    flags[rows, exchange], axis=1
                )
                count = np.sum(draw[:, u] != draw[:, v], axis=1)
                prob = 1 - np.searchsorted(
                    null, abs(count - expected) - 1e-9
                ) / len(null)
                hits[k] += np.count_nonzero(prob <= 0.05)
                pairs[k] += count.sum()
        for i, p in enumerate(probs):
            low, high = wilson(hits[i], nsim)
            yield dict(
                model=name,
                retained=p,
                trials=nsim,
                power=hits[i] / nsim,
                low=low,
                high=high,
                mean=pairs[i] / nsim,
            )


def perturb(pos, z, stats):
    """Reuse the same Monte Carlo null after exchanging labels at two sites."""
    p = z.mean()
    x = cdist(pos, pos)
    m, se = diskstats(x, 4, p)
    k = stats["flags"].index("disk_4")
    eligible = np.where((x <= 4).sum(1) >= 25)[0]
    # Exchange innermost marked labels with the nearest unmarked annulus
    # labels. This is an adversarial check, not an error estimate.
    r = np.linalg.norm(pos - [44, 34], axis=1)
    src = np.argsort(np.where((z == 1) & (r <= 4), r, np.inf), kind="stable")
    dst = np.argsort(
        np.where((z == 0) & (r > 5) & (r <= 9), r, np.inf), kind="stable"
    )
    for j in range(4):
        v = z.copy()
        v[src[:j]] = 0
        v[dst[:j]] = 1
        np.testing.assert_equal(v.sum(), z.sum())
        raw = np.abs((m @ (v - p)) / se)
        best = np.argmax(raw)
        y, x = pos[eligible[best]]
        score = abs((raw[best] - stats["ctr"][k]) / stats["sd"][k])
        yield dict(
            swaps=j,
            maximum=raw[best],
            row=y,
            column=x,
            original_count=int(v[r <= 4].sum()),
            family=(stats["extreme"] >= score - 1e-8).mean(),
        )


def main(root, stats=None):
    """Estimate map sensitivity and check label perturbations."""
    pos, z, edge = read(root)
    if stats is None:
        stats = {}
        measure(pos, z, edge, details=stats)
    pl.DataFrame(list(perturb(pos, z, stats))).write_csv(
        root / "site_swaps.csv"
    )
    t = pl.DataFrame(list(powers(pos, z, edge, stats)))
    t.write_csv(root / "map_power.csv")
    print(
        t.filter(pl.col("power") >= 0.8)
        .group_by("model")
        .agg(pl.col("retained").min())
    )


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
