"""Simulate carbon-edge maps of the same spheres used in optical calculations.

A spectral library defines a *conditional* material assignment. X-ray edge
jump per material volume, optical constants and the deposited geometry are
independent inputs. No area-to-mass conversion or X-ray-to-RI conversion.
"""

from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from scipy.ndimage import label
from scipy.optimize import brentq
from scipy.special import i0e, roots_legendre
from spectra import BROWN, FLAMES, normalized, read_panels

E = 278.0 + np.arange(421) / 10
BANDS = [74, 105, 290, 420]
MODES = ("peak", "four", "jump")
PRIMARY = (9, 31)
PITCH = 35.0
MIN_J = 0.05


def references(folder):
    """Get normalized, fitted OD on a grid including the four readings."""
    panels = read_panels(folder)
    return {i: normalized(panel, E) for i, panel in panels.items() if i <= 37}


def front(s, b):
    """Retain all possible peak energies under monotone transmission mixing."""
    # If one pair of ODs dominates another at both endpoints, the latter
    # never exceeds the former through a positive, achromatic beam kernel.
    order = np.lexsort((-b, -s))
    keep = np.r_[True, np.diff(np.maximum.accumulate(b[order])) > 0]
    return np.array(BANDS + sorted(set(order[keep]) - set(BANDS)))


def score(od, ref, mode="peak"):
    """Apply the aromatic gate variables and three index scales."""
    a, c, g, j = np.moveaxis(od[..., :4], -1, 0)
    scale = {"peak": od.max(-1), "four": od[..., :4].max(-1), "jump": j}[mode]
    with np.errstate(divide="ignore", invalid="ignore"):
        aromatic = a / j / ref
        si = (g - c) / (g + c) * (g / scale) * (a / j)
    return aromatic, si, j


def crossing(s, b, h, mode):
    """Find the first threshold along a jump-weighted line of spectra."""
    ids = front(s, b)

    def metric(x):
        v = np.asarray(x)[..., None]
        od = v * s[ids] + (1 - v) * b[ids]
        a, t, _ = score(od, h, mode)
        return np.minimum(a - 0.35, t - 0.10)

    step = np.linspace(0, 1, 1001)
    flag = metric(step) > 0
    rises = np.flatnonzero(flag[1:] & ~flag[:-1]) + 1
    drops = np.count_nonzero((~flag[1:]) & flag[:-1])
    if flag[0]:
        return 0.0, drops
    if not flag.any():
        return None, drops
    k = rises[0]
    return brentq(metric, step[k - 1], step[k]), drops


def threshold_table(refs):
    """Translate a weighted spectrum into bulk and pencil thresholds."""
    h = refs[3][74]
    for a, b in product(FLAMES, BROWN):
        for mode in MODES:
            x, drops = crossing(refs[a], refs[b], h, mode)
            for q in [1.0, 2.0, 3.0]:
                vol = x / (q + (1 - q) * x) if x is not None else None
                yield dict(
                    soot=a,
                    organic=b,
                    scale=mode,
                    q=q,
                    edge_fraction=x,
                    reversals=drops,
                    bulk_fraction=vol,
                    center_fraction=vol**3 if vol is not None else None,
                )


@lru_cache(maxsize=None)
def nodes(n):
    """Gauss nodes with extra resolution near end points."""
    x, w = roots_legendre(n)
    t = (x + 1) * np.pi / 4
    return np.sin(t) ** 2, w * np.sin(2 * t) * np.pi / 4


def chords(d, f, mode, r):
    """Return material chord lengths in nm for a free sphere."""
    u = f if mode == "core" else 1 - f
    total = np.sqrt(np.maximum(d * d - 4 * r * r, 0.0))
    inner = np.sqrt(np.maximum(d * d * np.cbrt(u) ** 2 - 4 * r * r, 0.0))
    if mode == "core":
        return inner, total - inner
    if mode == "skin":
        return total - inner, inner
    if mode == "dispersed":
        return f * total, (1 - f) * total
    raise ValueError(mode)


def projection(d, f, q, mode, r, curves, beam=35.0, tau=0.5, n=64):
    """Return pre-edge-corrected spectra measured by a circular Gaussian.

    tau is the host jump across 200 nm. The pre-edge background is zero.
    Integrate transmission, including blank outside the sphere. Split at
    the inner limb. The offset Gaussian radial density uses scaled I0.
    """
    r = np.atleast_1d(r)

    def od(x):
        s, b = chords(d, f, mode, x)
        return (tau / 200) * np.column_stack([s * q, b]) @ curves

    if beam == 0:
        return od(r)
    sigma = beam / np.sqrt(8 * np.log(2))
    u = f if mode == "core" else 1 - f
    c = d / 2 * np.cbrt(u)
    t, w = nodes(n)
    rho = np.r_[c * t, c + (d / 2 - c) * t]
    dr = np.r_[c * w, (d / 2 - c) * w]
    kernel = (
        np.exp(-0.5 * ((r[:, None] - rho) / sigma) ** 2)
        * i0e(r[:, None] * rho / sigma**2)
        * (rho * dr / sigma**2)
    )
    if kernel.sum(1).max() > 1 + 1e-8:
        raise ArithmeticError("Beam quadrature")
    return -np.log1p(kernel @ np.expm1(-od(rho)))


def pixels(d, offset):
    """Square sampling grid, shifted in both coordinates by offset sites."""
    axis = (
        np.arange(-np.ceil(d / PITCH) - 2, np.ceil(d / PITCH) + 3) + offset
    ) * PITCH
    return np.hypot(axis[:, None], axis)


def single(
    d, f, q, mode, refs, pair=PRIMARY, beam=35.0, tau=0.5, offset=0.0, n=64
):
    """Score a sampled sphere at one phase and beam width."""
    s, b = [refs[k] for k in pair]
    ids = front(s, b)
    curves = np.stack([s[ids], b[ids]])
    grid = pixels(d, offset)
    r, order = np.unique(grid.ravel(), return_inverse=True)
    spec = projection(d, f, q, mode, r, curves, beam, tau, n)
    for scale in MODES:
        a, si, j = score(spec, refs[3][74], scale)
        good = j >= MIN_J
        gate = (a > 0.35) & good
        positive = (gate & (si > 0.10))[order].reshape(grid.shape)
        tags, k = label(positive)
        largest = np.bincount(tags.ravel())[1:].max(initial=0)
        yield dict(
            diameter=d,
            f=f,
            q=q,
            mode=mode,
            soot=pair[0],
            organic=pair[1],
            width=beam,
            tau=tau,
            offset=offset,
            scale=scale,
            minimum=MIN_J,
            max_si=si[gate].max(initial=-np.inf),
            center_si=si[0],
            center_gate=a[0],
            area=good[order].sum(),
            eligible=gate[order].sum(),
            positive=positive.sum(),
            components=k,
            largest=largest,
        )


def study(refs):
    """Enumerate the reference pairs and beam sensitivities."""
    for d, f, q, mode, offset in product(
        [100, 150, 200, 300, 400],
        [0.05, 0.1, 0.15, 0.2, 0.25, 0.4, 0.6],
        [1.0, 2.0, 3.0],
        ["core", "skin", "dispersed"],
        [0.0, 0.5],
    ):
        yield from single(d, f, q, mode, refs, offset=offset)
    for f, q, beam, tau, offset in product(
        [0.1, 0.2],
        [1.0, 2.0, 3.0],
        [0.0, 25.0, 35.0, 50.0, 70.0],
        [0.125, 0.25, 0.5, 1.0],
        [0.0, 0.25, 0.5],
    ):
        if beam == 35 and tau == 0.5 and offset != 0.25:
            continue
        yield from single(
            200, f, q, "core", refs, beam=beam, tau=tau, offset=offset
        )
    for pair in product(FLAMES, BROWN):
        if pair == PRIMARY:
            continue
        yield from single(200, 0.1, 2.0, "core", refs, pair)


def main(folder):
    """Write the mixture thresholds and apparent map counts."""
    refs = references(folder)
    pl.DataFrame(list(threshold_table(refs))).write_csv(
        folder / "edge_thresholds.csv"
    )
    t = pl.DataFrame(list(study(refs)))
    t.write_csv(folder / "projection.csv")
    for row in t.filter(
        (pl.col("diameter") == 200)
        & (pl.col("f") == 0.1)
        & (pl.col("q") == 2)
        & (pl.col("soot") == 9)
        & (pl.col("organic") == 31)
        & (pl.col("offset") == 0)
        & (pl.col("width").is_in([0.0, 35.0]))
        & (pl.col("tau") == 0.5)
    ).iter_rows(named=True):
        print(
            row["mode"],
            row["scale"],
            row["width"],
            row["area"],
            row["eligible"],
            row["positive"],
            row["largest"],
            row["max_si"],
        )


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
