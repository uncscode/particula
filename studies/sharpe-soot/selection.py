"""Projected-offset selection for a synthetic eccentric sphere experiment.

Only the geometry is shared with the full-wave optical displacement check.
At each projected displacement integrate over instrument phase and angle.
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl
from rival import CORE
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.stats import qmc
from visibility import MIN_J, PITCH, PRIMARY, front, references, score


def coordinates(d, exponent=10):
    """A square sampling pattern with random phase and azimuth."""
    points = qmc.Sobol(3, scramble=True, seed=102738).random_base2(exponent)
    phase = points[:, :2] - 0.5
    angle = points[:, 2] * np.pi / 2
    axis = np.arange(-int(d / 70) - 2, int(d / 70) + 3)
    x, y = np.meshgrid(axis, axis)
    z = (
        (
            (x + 1j * y).ravel()[None, :]
            + (phase[:, 0] + 1j * phase[:, 1])[:, None]
        )
        * PITCH
        * np.exp(1j * angle[:, None])
    )
    return np.stack([z.imag, z.real]), x.shape


def maps(x, d, c, q, r, columns, sigma):
    """Convolve the shifted core and outer shell in transmission."""
    y2 = (x**2)[:, None]
    half = np.sqrt(np.maximum(0.0, (d / 2) ** 2 - y2 - x[None, :] ** 2))
    chord = np.sqrt(
        np.maximum(0.0, (c / 2) ** 2 - y2 - (x[None, :] - r * d / 2) ** 2)
    )
    if (chord - half).max() > 1e-5:
        raise ArithmeticError("Core outside host")
    # q is the ratio of carbon jump per volume; the jump through
    # a 200 nm host chord is 0.5 under the primary prescription.
    u = np.stack([q * chord, half - chord], axis=-1) * 0.005
    v = np.expm1(-(u @ columns))
    return gaussian_filter(
        v, (sigma, sigma, 0.0), mode="constant", truncate=5.0
    )


def resolution(grid, shape, od, reference):
    """Measure one-site hits, triples and apparent centroid offsets."""
    for scale in ["peak", "four", "jump", "aromatic"]:
        a, si, j = score(
            od, reference, "peak" if scale == "aromatic" else scale
        )
        eligible = (a > 0.35) & (j >= MIN_J)
        pos = eligible if scale == "aromatic" else eligible & (si > 0.1)
        n = pos.sum(1)
        hit = n > 0
        b = pos.reshape(len(pos), *shape)
        # An orthogonally connected triple exists exactly when one
        # foreground site has at least two foreground neighbors.
        pad = np.pad(b.astype(np.int8), ((0, 0), (1, 1), (1, 1)))
        adjacent = (
            pad[:, :-2, 1:-1]
            + pad[:, 2:, 1:-1]
            + pad[:, 1:-1, :-2]
            + pad[:, 1:-1, 2:]
        )
        cluster = (b & (adjacent >= 2)).any((1, 2))
        # Report both unweighted and OD-weighted positive-site centroids.
        # Neither is the unknown material centroid.
        centroid = np.linalg.norm((grid * pos).sum(-1), axis=0) / np.maximum(
            n, 1
        )
        weighted = pos * od[..., 0]
        w_center = np.linalg.norm(
            (grid * weighted).sum(-1), axis=0
        ) / np.maximum(weighted.sum(1), 1.0e-12)
        yield dict(
            scale=scale,
            eligible=eligible.sum(1).mean(),
            any=hit.mean(),
            triple=cluster.mean(),
            observed=centroid[hit].mean() if hit.any() else None,
            weighted=w_center[hit].mean() if hit.any() else None,
            mean=n.mean(),
            max_si=si[eligible].max(),
        )


def simulate(refs, d, c, q, step=1.75, bins=32, exp=10):
    """Average over sampling phases within each radial bin."""
    s, b = [refs[k] for k in PRIMARY]
    spectra = np.stack([s, b])[:, front(s, b)]
    grid, shape = coordinates(d, exp)
    extent = int(np.ceil((d / 2 + 6 * 35 / 2.35482) / step))
    x = np.arange(-extent, extent + 1) * step
    sigma = 35 / 2.35482 / step
    coords = grid / step + extent
    limit = 1 - c / d
    # Equal-radius bins weighted by the marginal of a uniform ball.
    cut = np.linspace(0, 1, bins + 1)
    weights = -np.diff((1 - cut**2) ** 1.5)
    for k in range(bins + 1):
        r = 0.0 if k == 0 else (k - 0.5) / bins * limit
        img = maps(x, d, c, q, r, spectra, sigma)
        tr = np.stack(
            [
                map_coordinates(ch, coords, order=1, mode="constant")
                for ch in img.transpose(2, 0, 1)
            ],
            axis=-1,
        )
        od = -np.log1p(tr)
        for row in resolution(grid, shape, od, refs[3][74]):
            yield dict(
                diameter=d,
                core=c,
                q=q,
                step=step,
                bins=bins,
                phases=2**exp,
                offset=r,
                weight=0.0 if k == 0 else weights[k - 1],
                **row,
            )


def summarize(t):
    """Compare true and detected projected radii on the chosen prior."""
    for s in t.partition_by("diameter", "core", "q", "step", "scale", "bins"):
        r = s.row(0, named=True)
        w = s["weight"].to_numpy()
        a = s["any"].to_numpy()
        offset = s["offset"].to_numpy()
        np.testing.assert_allclose(w.sum(), 1.0)
        obs = np.nan_to_num(s["observed"].to_numpy()) * 2 / r["diameter"]
        weight = np.nan_to_num(s["weighted"].to_numpy()) * 2 / r["diameter"]
        yield dict(
            **{
                key: r[key]
                for key in ["diameter", "core", "q", "step", "scale", "bins"]
            },
            center=a[0],
            prob=w @ a,
            triple=w @ s["triple"].to_numpy(),
            expected=3 * np.pi / 16 * (1 - r["core"] / r["diameter"]),
            detected=w @ (a * offset) / (w @ a) if w @ a else None,
            observed=w @ (a * obs) / (w @ a) if w @ a else None,
            weighted=w @ (a * weight) / (w @ a) if w @ a else None,
        )


def main(folder, out):
    """Simulate the assumed offsets and repeat on a finer grid."""
    refs = references(folder)
    rows = []
    for d, c in [(200, CORE), (320, 169.0)]:
        for q in [1.5, 2.0, 2.5, 3.0]:
            rows.extend(simulate(refs, d, c, q))
            print("scanned", d, q, flush=True)
        for q in [2.0, 2.5]:
            rows.extend(simulate(refs, d, c, q, step=0.875, bins=48))
            print("refined", d, q, flush=True)
    t = pl.DataFrame(rows, infer_schema_length=None)
    t.write_csv(out / "selection.csv")
    pl.DataFrame(list(summarize(t)), infer_schema_length=None).write_csv(
        out / "selection_summary.csv"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
