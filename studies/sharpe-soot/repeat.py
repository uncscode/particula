"""Prospective test for persistent spectral variation in a selected patch.

All reference counts are effective independent events per blank site and
energy in a new acquisition. The model acts on transmitted intensity.
"""

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from scipy import ndimage as ndi

CENTER = (44, 34)
N_BLANK = 100
COUNTS = (64, 256, 1024, 4096)
TRIALS = 5000


@dataclass(frozen=True)
class Setup:
    """One geometry and registration assumption for the repeat map."""

    shape: str
    height: float
    shift: float = 0.0
    width: float = 1.0
    base: float = 0.15
    damage: float = 0.0
    stray: float = 0.0


def masks(folder):
    """Construct fixed apertures before simulating any new measurements."""
    t = pl.read_csv(folder / "flaming.csv")
    row, col, ec = t.select("row", "column", "eligible").to_numpy().T
    grid = np.zeros((100, 70), dtype=int)
    grid[row, col] = ec + 1
    y, x = np.indices(grid.shape)
    radius = np.hypot(y - CENTER[0], x - CENTER[1])
    disk = (radius <= 4) & (grid == 2)
    ring = (radius > 5) & (radius <= 9) & (grid == 2)
    if disk.sum() != 49 or ring.sum() != 161:
        raise ValueError("Unexpected dimensions of the registered apertures")
    return grid, disk, ring


def transmissions(apertures, ratio, setup, contrast):
    """Model a known change in the 288.5-to-307 ratio at fixed totals."""
    grid, disk, ring = apertures
    distance = ndi.distance_transform_edt(grid > 0)
    if setup.shape == "step":
        height = np.choose(grid, [0.0, 1 / 3, 1.0])
    elif setup.shape == "taper":
        height = np.sqrt(distance / distance.max())
    elif setup.shape == "steep":
        height = (distance / distance.max()) ** 2
    else:
        raise ValueError(setup.shape)
    g = setup.height * height
    c = g * (ratio + contrast * (g[disk].sum() / g.sum() - disk))
    np.testing.assert_allclose(c.sum(), ratio * g.sum())
    # An unmodelled differential spectral loss confined to the disk.
    c[disk] *= 1.0 - setup.damage
    p = setup.base * g
    raw = np.exp(-np.stack([p, p + c, p + g]))
    raw = ndi.gaussian_filter(
        raw, (0, setup.width / 2.35482, setup.width / 2.35482)
    )
    raw[1] = ndi.shift(raw[1], (0, setup.shift), order=1, mode="nearest")
    raw = (1 - setup.stray) * raw + setup.stray
    return np.hstack([raw[:, disk], raw[:, ring]])


def statistic(counts, blank, size):
    """Studentize the ring-minus-disk ratio using a common fitted ratio."""
    # Half-count correction reduces the first-order log bias.
    optical = np.log((blank[:, :, None] + 0.5) / N_BLANK) - np.log(counts + 0.5)
    var = 1.0 / (counts + 0.5)
    means = np.stack(
        [optical[:, :, :size].mean(2), optical[:, :, size:].mean(2)]
    )
    n = np.array([size, counts.shape[2] - size])
    p, c, g = means.transpose(2, 0, 1)
    c, g = c - p, g - p
    with np.errstate(divide="ignore", invalid="ignore"):
        common = (n @ c) / (n @ g)
        observed = c[1] / g[1] - c[0] / g[0]
        w2 = np.column_stack(
            [(common - 1) ** 2, np.ones_like(common), common**2]
        )
        local = (var * w2[:, :, None]).sum(1)
        independent = local[:, :size].mean(1) / (n[0] * g[0] ** 2) + local[
            :, size:
        ].mean(1) / (n[1] * g[1] ** 2)
        shared = (w2 / (blank + 0.5)).sum(1) * (1 / g[1] - 1 / g[0]) ** 2
        z = observed / np.sqrt(independent + shared)
    valid = (g > 0).all(0) & np.isfinite(z)
    return np.where(valid, z, -np.inf)


def simulate(rng, apertures, ratio, setup, contrast, count, repeats):
    """Simulate a whole prospective experiment per row of the batch."""
    prob = transmissions(apertures, ratio, setup, contrast)
    batch = 256
    values = []
    for start in range(0, repeats, batch):
        n = min(repeats - start, batch)
        counts = rng.poisson(prob * count, size=(n, *prob.shape))
        blank = rng.poisson(N_BLANK * count, size=(n, 3))
        values.append(statistic(counts, blank, apertures[1].sum()))
    return np.concatenate(values)


def nominal():
    """Enumerate the primary thickness and registration scenarios."""
    for a, b, c in product(("step", "taper"), (0.25, 0.5), (0.0, 0.25, -0.25)):
        yield Setup(a, b, c)


def experiment(folder):
    """Calibrate first, save the decision boundary, then simulate new trials."""
    t = pl.read_csv(folder / "anchors.csv")
    ref = t.filter((pl.col("panel") == 2) & (pl.col("kind") == "blue"))
    c, g = ref.filter(pl.col("energy").is_in([288.5, 307.0]))["od"]
    apertures = masks(folder)
    rng = np.random.default_rng(107021)
    runs = []
    for k, s in enumerate(nominal()):
        for count in COUNTS:
            z = simulate(rng, apertures, c / g, s, 0, count, TRIALS)
            runs.append(
                dict(case=k, count=count, quantile=np.quantile(z, 0.975))
            )
    t = pl.DataFrame(runs)
    t.write_csv(folder / "repeat_calibration.csv")
    limit = t["quantile"].max()
    print("calibrated z", limit, flush=True)
    return apertures, c / g, limit


def wilson(hits, n):
    """Two-sided 95 percent score interval for Monte Carlo precision."""
    z = 1.95996398454
    p = hits / n
    mid = p + z**2 / (2 * n)
    radius = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    return (mid - radius) / (1 + z**2 / n), (mid + radius) / (1 + z**2 / n)


def tests(config, seed, cases, effects, counts=COUNTS):
    """Count rejections including inconclusive runs in the denominator."""
    aper, ratio, limit = config
    rng = np.random.default_rng(seed)
    for k, s in enumerate(cases):
        for count in counts:
            for effect in effects:
                z = simulate(rng, aper, ratio, s, effect, count, TRIALS)
                hits = (z > limit).sum()
                lo, hi = wilson(hits, len(z))
                yield dict(
                    case=k,
                    **vars(s),
                    count=count,
                    effect=effect,
                    threshold=limit,
                    hits=hits,
                    trials=len(z),
                    unresolved=np.isneginf(z).sum(),
                    rate=hits / len(z),
                    low=lo,
                    high=hi,
                )


def cases():  # noqa: C901 (explicit experimental design)
    """Specify deliberate departures from the calibration model."""
    for fx in [0, 0.15]:
        for h in [0.25, 0.5]:
            for shape in ["taper", "steep"]:
                for dx in [-1, -0.5, 0.5, 1]:
                    yield fx, Setup(shape, h, dx)
            for dx in [-0.25, 0.25]:
                for shape in ["step", "taper", "steep"]:
                    yield fx, Setup(shape, h, dx, width=2)
                    yield fx, Setup(shape, h, dx, base=0.35, stray=0.03)
            for dmg in [0.02, 0.05, 0.1, 0.15, 0.2]:
                yield fx, Setup("taper", h, 0.25, damage=dmg)
    for fx in [0, 0.05, 0.1, 0.15, 0.2]:
        for h in [0.125, 0.25, 0.5, 1]:
            for shape in ["step", "taper", "steep"]:
                yield fx, Setup(shape, h)


def allrows(root):
    """Evaluate stresses on the single frozen cutoff."""
    t = pl.read_csv(root / "anchors.csv")
    c, g = t.filter(
        (pl.col("panel") == 2)
        & (pl.col("kind") == "blue")
        & pl.col("energy").is_in([288.5, 307.0])
    )["od"]
    limit = pl.read_csv(root / "repeat_calibration.csv")["quantile"].max()
    config = masks(root), c / g, limit
    for k, (fx, s) in enumerate(cases()):
        grid = (
            (1024, 4096)
            if s.damage or (s.shape == "steep" and s.shift == 0.5)
            else (1024,)
        )
        for row in tests(config, 728079 + k, [s], [fx], grid):
            yield dict(row, case=k)


def main(folder):
    """Calibrate once and test primary and stress scenarios."""
    config = experiment(folder)
    t = pl.DataFrame(list(tests(config, 160091, nominal(), [0.0, 0.15])))
    t.write_csv(folder / "repeat_test.csv")
    pl.DataFrame(list(allrows(folder)), infer_schema_length=None).write_csv(
        folder / "repeat_stress.csv"
    )
    print(
        t.group_by("count", "effect")
        .agg(pl.col("rate").min(), pl.col("rate").max().alias("upper"))
        .sort("count", "effect")
    )


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
