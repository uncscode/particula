"""A prospective, pooled transmission check for the selected disk.

Compare the original band ratio to local curvature at 307 eV. Holding
integrated OD fixed does not hold aperture transmission fixed. For this
design the estimand is minus log mean transmission in each aperture.
"""

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from repeat import N_BLANK, masks, wilson
from scipy.ndimage import distance_transform_edt, gaussian_filter, shift
from scipy.optimize import brentq

ENERGY = np.array([278, 288.5, 301, 307, 315, 320])
# Maps measured log intensities to C, G, chord excess and J.
RATIO = np.array([[-1, 1, 0, 0, 0, 0], [-1, 0, 0, 1, 0, 0]], float)
CURVE = np.array([[0, 0, -8 / 14, 1, -6 / 14, 0], [-1, 0, 0, 0, 0, 1]], float)
N = 5000
CUT = 2.371


@dataclass(frozen=True)
class Scene:
    """One absorption, damage and registration scenario."""

    shape: str
    height: float
    effect: float = 0.0
    loss: float = 0.0
    shift_c: float = 0.0
    shift_g: float = 0.0
    reverse: bool = False
    bias_g: float = 0.0


def spectra(folder):
    """Anchor the synthetic gradient to the two Figure 1 spectra."""
    t = pl.read_csv(folder / "anchors.csv")
    a = []
    for k in [1, 2]:
        v = t.filter((pl.col("panel") == k) & (pl.col("kind") == "blue"))
        levels = np.interp(ENERGY, v["energy"], v["od"])
        a.append((levels - levels[0]) / (levels[-1] - levels[0]))
    return a[1], a[1] - a[0]


def ratio(v):
    """Read the pre-edge-subtracted 288.5 to 307 eV ratio."""
    c, g = RATIO @ v
    return c / g


def aperture_means(scene, apertures, curve):
    """Extrapolate the A-to-B gradient across B at constant integrated OD."""
    grid, disk, ring = apertures
    y, x = np.indices(grid.shape)
    distance = distance_transform_edt(grid > 0)
    t = distance / distance.max()
    if scene.shape == "step":
        thick = np.choose(grid, [0.0, 1 / 3, 1.0])
    elif scene.shape == "taper":
        thick = np.sqrt(t)
    elif scene.shape == "boundary":
        thick = (grid > 0) * np.where(x > 37, 0.30, 1.0)
    elif scene.shape == "steep":
        thick = t**2
    else:
        raise ValueError(scene.shape)
    base, diff = curve
    j = scene.height * thick / base[3]
    f = j[disk].sum() / j.sum()

    def contrast(s):
        return ratio(base - s * f * diff) - ratio(base + s * (1 - f) * diff)

    scale = brentq(lambda s: contrast(s) - scene.effect, 0, 2)
    dk = scale * (CURVE[0] @ diff)
    latent = (
        base[:, None, None] + scale * (disk - f) * diff[:, None, None]
    ) * j
    np.testing.assert_allclose(latent.sum(axis=(1, 2)), base * j.sum())
    if latent.min() < -1e-10:
        raise ValueError("Negative depth")
    latent[1, disk] *= 1 - scene.loss
    latent[3, disk] *= 1 + scene.bias_g
    p = 0.15 * j * base[3]
    raw = gaussian_filter(np.exp(-p - latent), (0, 1 / 2.35482, 1 / 2.35482))
    for k, dx in [(1, scene.shift_c), (3, scene.shift_g)]:
        if not dx:
            continue
        plus = shift(raw[k], (0, dx), order=1, mode="nearest")
        if scene.reverse:
            minus = shift(raw[k], (0, -dx), order=1, mode="nearest")
            plus = (plus + minus) / 2
        raw[k] = plus
    prob = np.stack([raw[:, disk].mean(1), raw[:, ring].mean(1)])
    return prob, scale, dk


def scores(means, variance, blank, n, mat, sign):
    """Propagate Poisson and pooled background errors using the common ratio."""
    a, b = (means @ mat.T).transpose(2, 0, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (a @ n) / (b @ n)
        deriv = mat[0] - ratio[:, None] * mat[1]
        diff = np.diff(a / b, axis=1).ravel()
        var = (variance / b[:, :, None] ** 2).sum(1) + np.diff(
            1 / b, axis=1
        ) ** 2 / (blank + 0.5)
        z = sign * diff / np.sqrt((var * deriv**2).sum(1))
    return np.where((b > 0).all(1) & np.isfinite(z), z, -np.inf)


def scenarios():
    """Return primary trials and explicit artifact challenges."""
    for shape, h, eff, dx in product(
        ["step", "taper"], [0.25, 0.5], [0.0, 0.15], [-0.25, 0.0, 0.25]
    ):
        yield Scene(shape, h, eff, shift_g=dx)
    for shape, h in product(
        ["step", "taper", "steep", "boundary"], [0.25, 0.5]
    ):
        for loss in [0.05, 0.2]:
            yield Scene(shape, h, loss=loss)
        for dx in [-0.5, -0.25, 0.25, 0.5]:
            for rev in [False, True]:
                yield Scene(shape, h, shift_g=dx, reverse=rev)
                yield Scene(shape, h, shift_c=-dx, shift_g=dx, reverse=rev)
        for bias in [0.02, 0.05, 0.1]:
            yield Scene(shape, h, bias_g=bias)
        for eff in [0.05, 0.10, 0.15]:
            yield Scene(shape, h, effect=eff, shift_g=0.25, reverse=True)


def simulation(folder):
    """Apply both contrasts to the same pooled photon draws."""
    aper = masks(folder)
    curve = spectra(folder)
    n = np.array([a.sum() for a in aper[1:]])
    rng = np.random.default_rng(219512)
    for k, s in enumerate(scenarios()):
        prob, scale, dk = aperture_means(s, aper, curve)
        d = -np.log(prob)
        for count in [256, 1024, 4096, 16384]:
            obs = rng.poisson(prob * count * n[:, None], size=(N, 2, 6))
            blank = rng.poisson(N_BLANK * count, size=(N, 6))
            od = np.log((blank[:, None, :] + 0.5) / N_BLANK) - np.log(
                (obs + 0.5) / n[:, None]
            )
            v = 1 / (obs + 0.5)
            a = scores(od, v, blank, n, RATIO, 1) > CUT
            b = scores(od, v, blank, n, CURVE, -1) > CUT
            joint = (a & b).sum()
            lo, hi = wilson(joint, N)
            yield dict(
                case=k,
                **vars(s),
                scale=scale,
                delta_k=dk,
                expected_r=ratio(d[1]) - ratio(d[0]),
                expected_k=np.diff((d @ CURVE[0]) / (d @ CURVE[1]))[0] * -1,
                count=count,
                trials=N,
                ratio=a.sum() / N,
                chord=b.sum() / N,
                both=joint / N,
                low=lo,
                high=hi,
            )


def main(folder):
    """Write power for the two correlated ratios."""
    t = pl.DataFrame(list(simulation(folder)))
    t.write_csv(folder / "band_joint.csv")
    for label, sub in [
        ("primary", t.filter(pl.col("case") < 24)),
        ("stress", t.filter(pl.col("case") >= 24)),
    ]:
        print(
            label,
            sub.group_by("effect", "count")
            .agg(pl.col("both").min(), pl.col("both").max().alias("upper"))
            .sort("effect", "count"),
        )


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
