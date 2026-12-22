"""Challenge candidate explanations with observations on a common scale."""

from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from rival import CORE
from scipy.stats import hypergeom
from triple import readings
from witnesses import HC, PHASES, coefficients, powers, response


def optical(folder):
    """Hold the alternative fixed while varying how calibration is shared."""
    g = coefficients(folder)
    lines = pl.read_csv(folder / "triple_lines.csv").filter(
        limit=0.5, shift=1, dk=0.2
    )
    wave = np.arange(450.0, 871.0)
    models = []
    for trial in [0, 1]:
        material = []
        for phase in ["core", "host", "isolated"]:
            name = phase if phase in PHASES else "host"
            if trial:
                g[name, "trial"] = (
                    lines.filter(phase=phase)
                    .select("energy", "strength")
                    .to_numpy()
                    .T
                )
            material.append(
                response(HC / wave, g, name, "trial" if trial else "base")
            )
        m = np.stack(material, 1)
        channels, q = readings(wave, m, trial)
        ex = [
            powers(wave, m[:, 0], m[:, 1], CORE + 2 * trial, d + 2 * trial)[
                :, :2
            ]
            for d in [300.0, 400.0, 500.0]
        ]
        models.append((np.column_stack([channels, *ex]), q, m))
    (base, q0, _), (candidate, q1, idx) = models
    ratio = candidate / base
    signed = (ratio - 1) / (ratio + 1)
    np.testing.assert_allclose(abs(signed[:, :6]).max(), 0.04533186, atol=1e-6)
    if np.max(q1) >= 0.5 or np.min(q0) <= 0.6:
        raise ArithmeticError("Phase assignment changed")
    result = {"wave": wave, "q0": q0, "q1": q1}
    for i, arm in enumerate(
        ["coated", "bare", "control", "d300", "d400", "d500"]
    ):
        for k, band in enumerate(["a", "s"]):
            result[f"{arm}_{band}"] = ratio[:, 2 * i + k]
    for k, band in enumerate(["a", "s"]):
        # Free multiplier per channel, shared between all three arms.
        # The minimax midpoint lies at the mean of the log extremes.
        gap = np.ptp(np.log(ratio[:, k:6:2]), axis=1)
        result["shared_" + band] = np.tanh(gap / 4)
    for i, phase in enumerate(["core", "host", "isolated"]):
        result[phase + "_n"] = idx[:, i].real
        result[phase + "_k"] = idx[:, i].imag
    return pl.DataFrame(result)


def repeat_map(folder):
    """Compare an exact repeat with registration and edge-conditioned nulls."""
    t = pl.read_csv(folder / "flaming.csv").filter(eligible=1)
    grid = {
        (r, c): (v, int(e))
        for r, c, v, e in t.select("row", "column", "soot", "edge").iter_rows()
    }
    for dx, dy in product([-1, 0, 1], repeat=2):
        pairs = []
        for (r, c), (v, e) in grid.items():
            if (r + dy, c + dx) in grid:
                pairs.append((v, grid[r + dy, c + dx][0], e))
        a, b, edge = np.array(pairs).T
        for stratified in [False, True]:
            group = edge if stratified else edge * 0
            pmf = np.ones(1)
            for k in np.unique(group):
                at = group == k
                n = int(at.sum())
                m = a[at].sum()
                other = b[at].sum()
                z = np.arange(min(m, other) + 1)
                pmf = np.convolve(pmf, hypergeom.pmf(z, n, m, other))
            np.testing.assert_allclose(pmf.sum(), 1.0)
            matches = len(a) - a.sum() - b.sum() + 2 * np.arange(len(pmf))
            actual = np.sum(a == b)
            tail = np.cumsum(pmf[::-1])[::-1]
            crit = np.flatnonzero(tail <= 0.05)[0]
            yield dict(
                dx=dx,
                dy=dy,
                strata=stratified,
                n=len(a),
                groups=len(np.unique(group)),
                mean=pmf @ matches / len(a),
                critical=matches[crit],
                actual=actual,
                agreement=actual / len(a),
                p=pmf[matches >= actual].sum(),
            )


def main(folder):
    """Check gain and registration on fixed examples."""
    optical(folder).write_csv(folder / "shared.csv")
    pl.DataFrame(list(repeat_map(folder))).write_csv(folder / "registered.csv")


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
