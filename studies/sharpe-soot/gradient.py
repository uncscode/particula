"""Monte Carlo design for a calibration series on fresh particles.

Independent unit is a deposited sphere in a specified production state.
This estimates power to see a radial spectral contrast in an idealized
population. The same projected contrast can arise without a soot core.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from joint import CUT, N_BLANK, N, wilson
from visibility import PITCH, projection, references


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


def conditions():
    """Specify isolated shifts, beam widths and material changes."""
    for mode in ["core", "dispersed", "skin", "organic"]:
        yield Design(mode)
        for dx in [0.10, 0.25, 0.50]:
            for reverse in [False, True]:
                yield Design(mode, shift=dx, balance=reverse)
        for width in [30.0, 40.0, 50.0]:
            yield Design(mode, beam=width)
        for b in [21, 30, 32]:
            yield Design(mode, host=b)
        for q in [1.0, 3.0]:
            yield Design(mode, q=q)
        if mode in ["organic", "dispersed"]:
            for bias in [0.02, 0.05, 0.1]:
                yield Design(mode, bias=bias)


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


def trials(refs):
    """Test fresh specimens for a central aromatic excess."""
    rng = np.random.default_rng(381213)
    for k, v in enumerate(conditions()):
        prob, n = aperture(refs, v)
        for count in [1024, 4096]:
            x = draws(rng, prob, n, count)
            for size in [8, 16, 32, 64]:
                z = x[:, :size]
                t = z.mean(1) / z.std(1, ddof=1) * np.sqrt(size)
                hits = np.count_nonzero(t > CUT)
                lo, hi = wilson(hits, N)
                yield dict(
                    case=k,
                    **vars(v),
                    count=count,
                    size=size,
                    trials=N,
                    mean=z.mean(),
                    sd=z.std(),
                    hit=hits / N,
                    low=lo,
                    high=hi,
                )


def main(folder):
    """Write sensitivity to the laboratory imaging assumptions."""
    pl.DataFrame(list(trials(references(folder)))).write_csv(
        folder / "gradient.csv"
    )


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
