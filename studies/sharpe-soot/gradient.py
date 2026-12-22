"""Monte Carlo design for a calibration series on fresh particles.

Independent unit is a deposited sphere in a specified production state.
This estimates power to see a radial spectral contrast in an idealized
population. The same projected contrast can arise without a soot core.
"""

from dataclasses import dataclass

import numpy as np
from joint import N
from repeat import N_BLANK
from visibility import PITCH, projection


@dataclass(frozen=True)
class Design:
    """One known preparation and its imaging conditions."""

    geometry: str
    shift: float = 0.0
    balance: bool = False
    beam: float = 35.0
    bias: float = 0.0
    host: int = 31
    q: float = 2.0


def ideal(refs, v):
    """Tabulate transmission vs radial distance, including a smooth pre-edge."""
    # At fixed host jump .5 per 200 nm, pre-edge OD is .15 of the jump.
    # Change only the aromatic channel in PSF and response challenges.
    pure = np.stack([refs[i][[0, 74, -1]] for i in [9, v.host]]) + 0.15
    f, mode = (
        (0.0, "dispersed") if v.geometry == "organic" else (0.1, v.geometry)
    )
    radial = np.linspace(0, 180, 1801)
    tr = np.exp(-projection(200, f, v.q, mode, radial, pure))
    if v.beam != 35.0:
        tr[:, 1] = np.exp(
            -projection(200, f, v.q, mode, radial, pure, beam=v.beam)[:, 1]
        )
    return radial, tr


def aperture(refs, condition, steps=16):
    """Numerically average over iid sub-site phase in x and y."""
    radial, tr = ideal(refs, condition)
    p = (np.arange(steps) + 0.5) / steps - 0.5
    dx, dy = np.meshgrid(p, p)
    y, x = np.indices((7, 7)) - 3
    r = PITCH * np.hypot(x, y)
    inner = r <= PITCH
    outer = (50 < r) & (r <= 80)
    n = np.array([inner.sum(), outer.sum()])

    def sample(t):
        return np.r_[t[inner], t[outer]][None, :]

    xx = sample(x) + dx.reshape(-1, 1)
    yy = sample(y) + dy.reshape(-1, 1)

    def get(i, off):
        return np.interp(PITCH * np.hypot(xx + off, yy), radial, tr[:, i])

    a = get(1, condition.shift)
    if condition.balance:
        a = (a + get(1, -condition.shift)) / 2
    b = get(0, 0)
    a[:, : n[0]] *= (a[:, : n[0]] / b[:, : n[0]]) ** condition.bias
    total = np.stack([b, a, get(2, 0)], axis=2)
    return np.stack(
        [total[:, : n[0]].sum(1), total[:, n[0] :].sum(1)], axis=1
    ), n


def draws(rng, prob, n, count):
    """Pooled aperture intensities per specimen with their own blank."""
    idx = rng.integers(len(prob), size=(N, 64))
    obs = rng.poisson(prob[idx] * count)
    blank = rng.poisson(count * N_BLANK, size=(N, 64, 1, 3))
    od = np.log((blank + 0.5) / N_BLANK) - np.log((obs + 0.5) / n[:, None])
    ratio = (od[:, :, :, 1] - od[:, :, :, 0]) / (
        od[:, :, :, 2] - od[:, :, :, 0]
    )
    return ratio[:, :, 0] - ratio[:, :, 1]
