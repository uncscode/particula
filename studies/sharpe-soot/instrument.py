"""Signal levels for a laboratory test with size-selected bare seeds.

The test uses total scattering at 450 nm. Model a finite aperture separately
from the stated total-scattering noise. No angular correction is counted
twice. Concentration N cm⁻³ times area in µm² gives the signal in Mm⁻¹.
"""

from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from particula.optics import get_mie_coefficients, get_scattering_amplitudes
from rival import CORE

from optics import sphere

WAVE = 450.0
NOISE = 0.51
SCALE = 0.04


def truncated(d, m, lo, hi):
    """Integrate a rectangular angular acceptance for unpolarized light."""
    c = get_mie_coefficients(m, np.pi * d / WAVE)
    x, w = np.polynomial.legendre.leggauss(24)
    a, b = np.cos(np.deg2rad([hi, lo]))
    th = np.arccos((b + a + (b - a) * x) / 2)
    s = get_scattering_amplitudes(c, th)
    p = (abs(s.perpendicular) ** 2 + abs(s.parallel) ** 2) / 2
    return (p @ w) * (b - a) / 2 * (WAVE / 1000) ** 2 / (2 * np.pi)


def signals(folder):
    """Use number-weighted lognormal spreads or monodisperse particles."""
    data = pl.read_csv(folder / "witnesses.csv").filter(wave=WAVE)
    z, weight = np.polynomial.hermite.hermgauss(24)
    weight = weight / np.sqrt(np.pi)
    for row in data.iter_rows(named=True):
        m = row["core_n"] + 1j * row["core_k"]
        for delta, spread in product(
            [-2.0, -1.0, 0.0, 1.0, 2.0], [1.0, 1.03, 1.08]
        ):
            d = (CORE + delta) * np.exp(np.sqrt(2) * np.log(spread) * z)
            ab, ex = sphere(d, WAVE, m)
            sca = (ex - ab) * 1e12
            np.testing.assert_allclose(sca, truncated(d, m, 0, 180), rtol=1e-9)
            yield dict(
                model=row["model"],
                shift=delta,
                spread=spread,
                sca=weight @ sca,
                narrow=weight @ truncated(d, m, 10, 170),
                abs_um2=weight @ ab * 1e12,
            )


def thresholds(t):
    """Require disjoint opposing intervals for the two named rivals."""
    for model in ["fit", "third"]:
        for delta, wide, blocks in product(
            [0.0, 1.0, 2.0], [1.0, 1.03, 1.08], [1, 6, 30]
        ):
            u = t.filter(
                (pl.col("shift").abs() <= delta) & (pl.col("spread") <= wide)
            )
            a = u.filter(model="base")["sca"].min()
            b = u.filter(model=model)["sca"].max()
            count = 0.02
            diff = a * (1 - count) * (1 - SCALE) - b * (1 + count) * (1 + SCALE)
            margin = 1.96 * NOISE / np.sqrt(blocks)
            yield dict(
                model=model,
                delta=delta,
                wide=wide,
                blocks=blocks,
                min_base=a,
                max_rival=b,
                gap=diff,
                margin=margin,
                minimum=2 * margin / diff if diff > 0 else None,
            )


def main(folder):
    """Preserve the assumed observation error and the size perturbations."""
    t = pl.DataFrame(list(signals(folder)))
    t.write_csv(folder / "seed_signals.csv")
    pl.DataFrame(list(thresholds(t)), infer_schema_length=None).write_csv(
        folder / "seed_thresholds.csv"
    )


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
