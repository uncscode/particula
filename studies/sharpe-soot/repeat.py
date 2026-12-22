"""Calibrate the disk and annulus contrast under the null hypothesis.

All reference counts are effective independent events per blank site and
energy in a new acquisition. The model acts on transmitted intensity.
"""

from dataclasses import dataclass
from itertools import product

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


def transmissions(apertures, ratio, setup):
    """Hold the 288.5-to-307 ratio fixed across both apertures."""
    grid, disk, ring = apertures
    distance = ndi.distance_transform_edt(grid > 0)
    if setup.shape == "step":
        height = np.choose(grid, [0.0, 1 / 3, 1.0])
    elif setup.shape == "taper":
        height = np.sqrt(distance / distance.max())
    else:
        raise ValueError(setup.shape)
    g = setup.height * height
    c = g * ratio
    p = 0.15 * g
    raw = np.exp(-np.stack([p, p + c, p + g]))
    raw = ndi.gaussian_filter(raw, (0, 1.0 / 2.35482, 1.0 / 2.35482))
    raw[1] = ndi.shift(raw[1], (0, setup.shift), order=1, mode="nearest")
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


def simulate(rng, apertures, ratio, setup, count, repeats):
    """Simulate a whole prospective experiment per row of the batch."""
    prob = transmissions(apertures, ratio, setup)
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
    """Save the null quantiles used to choose the common cutoff of 2.371."""
    t = pl.read_csv(folder / "anchors.csv")
    ref = t.filter((pl.col("panel") == 2) & (pl.col("kind") == "blue"))
    c, g = ref.filter(pl.col("energy").is_in([288.5, 307.0]))["od"]
    apertures = masks(folder)
    rng = np.random.default_rng(107021)
    runs = []
    for k, s in enumerate(nominal()):
        for count in COUNTS:
            z = simulate(rng, apertures, c / g, s, count, TRIALS)
            runs.append(
                dict(case=k, count=count, quantile=np.quantile(z, 0.975))
            )
    t = pl.DataFrame(runs)
    t.write_csv(folder / "repeat_calibration.csv")
    limit = t["quantile"].max()
    print("calibrated z", limit, flush=True)
    return limit


def wilson(hits, n):
    """Two-sided 95 percent score interval for Monte Carlo precision."""
    z = 1.95996398454
    p = hits / n
    mid = p + z**2 / (2 * n)
    radius = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    return (mid - radius) / (1 + z**2 / n), (mid + radius) / (1 + z**2 / n)
