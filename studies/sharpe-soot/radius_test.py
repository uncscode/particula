"""Prospective test on a *known-center* calibration particle, diameter 200 nm.

Separate from the disk discovered in the published map. Test whether the
two continuous contrasts can detect a central change on fewer sites. The
location and material pair must be supplied independently of the test.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from guard import CJ
from joint import CURVE, CUT, N, scores
from repeat import N_BLANK, wilson
from visibility import PITCH, PRIMARY, projection, references

# 278, 288.5, 301, 307, 315, 320, 285.4 eV
CHANNELS = [0, 105, 230, 290, 370, 420, 74]


@dataclass(frozen=True)
class View:
    """One test of phase, attenuation, drift or spectral change."""

    geometry: str
    phase: float = 0.0
    c_shift: float = 0.0
    g_shift: float = 0.0
    c_loss: float = 0.0
    g_gain: float = 0.0
    width: float = 35.0
    q: float = 2.0


def views():
    """Specify the calibration particle and its controls."""
    for mode in ["core", "dispersed", "organic", "skin"]:
        for p in [0.0, 0.25, 0.5]:
            for dx in [0.0, -0.25, 0.25]:
                yield View(mode, p, dx, -dx)
        for q in [1.0, 3.0]:
            yield View(mode, q=q)
        for w in [25.0, 50.0, 70.0]:
            yield View(mode, width=w)
        for loss, gain in [(0.05, 0.0), (0.0, 0.05), (0.05, 0.05), (0.1, 0.1)]:
            yield View(mode, c_loss=loss, g_gain=gain)


def instrument(setup, s, b):
    """Add a pre-edge jump of .15 per unit edge step, before blurring."""
    y, x = np.indices((7, 7)) - 3
    r = np.hypot(x, y)
    close = r <= 1
    surround = (r * PITCH > 50) & (r * PITCH <= 80)
    n = np.array([close.sum(), surround.sum()])
    np.testing.assert_array_equal(n, [5, 12])

    def select(a):
        return np.r_[a[close], a[surround]]

    samples = np.stack([s, b]) + 0.15
    mode = setup.geometry
    if mode == "organic":
        mode = "dispersed"
        f = 0.0
    else:
        f = 0.1

    def measure(dx):
        rad = PITCH * select(np.hypot(x + setup.phase + dx, y + setup.phase))
        return projection(200, f, setup.q, mode, rad, samples, beam=setup.width)

    raw = measure(0)
    peak = (raw - raw[:, 0, None]).max(axis=1)
    selected = raw[:, CHANNELS]
    for j, dx in [(1, setup.c_shift), (3, setup.g_shift)]:
        if dx:
            selected[:, j] = measure(dx)[:, CHANNELS[j]]
    selected[: n[0], 1] -= setup.c_loss * (
        selected[: n[0], 1] - selected[: n[0], 0]
    )
    selected[: n[0], 3] += setup.g_gain * (
        selected[: n[0], 3] - selected[: n[0], 0]
    )
    return n, np.exp(-selected.T), peak


def accept(od, ref, peak):
    """Report the single-path decision under two alternative OD scales."""
    a, c, g, j = [od[:, i] - od[:, 0] for i in [6, 1, 3, 5]]
    with np.errstate(divide="ignore", invalid="ignore"):
        num = (g - c) / (g + c) * g * a / j
        eligible = (j >= 0.05) & (a > 0.35 * ref * j) & (c > 0) & (g > 0)
        four = np.maximum.reduce([a, c, g, j])
        return eligible & (num > peak * 0.10), eligible & (num > four * 0.10)


def trials(refs):
    """Compare per-ray labels and pooled contrasts on the same counts."""
    s, b = [refs[k] for k in PRIMARY]
    rng = np.random.default_rng(168112)
    for k, v in enumerate(views()):
        n, prob, peak = instrument(v, s, b)
        for count in [1024, 4096, 16384, 65536]:
            blank = rng.poisson(N_BLANK * count, size=(N, 7))
            obs = rng.poisson(count * prob, size=(N, *prob.shape))
            od = np.log((blank[:, :, None] + 0.5) / N_BLANK) - np.log(obs + 0.5)
            oracle, four = accept(od, refs[3][74], peak)
            sums = np.stack(
                [obs[:, :, : n[0]].sum(2), obs[:, :, n[0] :].sum(2)], axis=1
            )
            pooled = np.log((blank[:, None, :] + 0.5) / N_BLANK) - np.log(
                (sums + 0.5) / n[:, None]
            )

            def test(matrix, sign, pooled=pooled, sums=sums, blank=blank, n=n):
                return (
                    scores(
                        pooled[:, :, :6],
                        1 / (sums[:, :, :6] + 0.5),
                        blank[:, :6],
                        n,
                        matrix,
                        sign,
                    )
                    > CUT
                )

            high = test(CURVE, -1)
            low = test(CJ, 1)
            hits = (high & low).sum()
            lo, hi = wilson(hits, N)
            yield dict(
                case=k,
                **vars(v),
                count=count,
                trials=N,
                both=hits / N,
                low=lo,
                high=hi,
                carboxyl=low.mean(),
                curve=high.mean(),
                any_peak=oracle.any(1).mean(),
                any_four=four.any(1).mean(),
                middle_peak=oracle[:, 2].mean(),
                middle_four=four[:, 2].mean(),
            )


def main(folder):
    """Write single-specimen power and pixel-hit rates."""
    pl.DataFrame(list(trials(references(folder)))).write_csv(
        folder / "radial_test.csv"
    )


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
