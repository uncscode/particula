"""Can two causal optical responses support the conditional counterexample?

Construct passive Lorentz dielectric functions with equal total valence
strength in a given phase across two scenarios. The oscillators, widths,
strength budgets and target optical range are constructed constraints,
not a retrieval. Energies and widths in eV, strengths in eV².
"""

from pathlib import Path

import numpy as np
import polars as pl
from rival import CORE, D, W, materials, result
from scipy.constants import c, e, h
from spectra import _solve

from optics import index

HC = h * c / e * 1e9


def susceptibility(energy, resonances, gamma):
    """e^(-iwt) convention, all positive-energy losses nonnegative."""
    x = np.asarray(energy)[:, None]
    return 1.0 / (resonances**2 - x * x - 1j * x * gamma)


def fit(total, gamma, phase, soot, host, edge=None):
    """Fit a passive response to complex permittivity on a finite band."""
    wave = HC / np.linspace(HC / 1064, HC / 405, 81)
    eps = (
        np.full_like(wave, soot, dtype=complex)
        if phase == "core"
        else index(wave, host)
    ) ** 2
    if edge is not None:
        eps -= edge(HC / wave)
    centers = np.r_[
        np.linspace(0.05, 4.0, 80),
        np.arange(4.2, 9.0, 0.3),
        10.0,
        12.0,
        15.0,
        20.0,
        25.0,
        30.0,
    ]
    u = susceptibility(HC / wave, centers, gamma)
    mat = np.vstack([u.real, u.imag])
    target = np.r_[eps.real - 1, eps.imag]
    matrix = np.c_[np.vstack([mat, -mat]), -np.ones(2 * len(target))]
    ans = _solve(
        np.r_[np.zeros(len(centers)), 1.0],
        A_ub=matrix,
        b_ub=np.r_[target, -target],
        A_eq=np.r_[np.ones(len(centers)), 0][None, :],
        b_eq=[total],
    )
    if not ans.success:
        raise ValueError(ans.message)
    weights = ans.x[:-1]
    if weights.min() < -1e-8:
        raise ArithmeticError("Negative oscillator")
    keep = weights > 0
    np.testing.assert_allclose(weights[keep].sum(), total, atol=1e-7, rtol=1e-9)
    return centers[keep], weights[keep], ans.fun


def evaluate(wave, lines, gamma):
    """Principal square root in the passive upper half-plane of epsilon."""
    p, v, _ = lines
    eps = 1 + susceptibility(HC / wave, p, gamma) @ v
    if not (eps.imag > 0).all():
        raise ArithmeticError("Nonpassive mode")
    return np.sqrt(eps)


def cases():
    """Return common widths and relative oscillator budgets."""
    for gamma in [0.35, 0.8]:
        for factor in [1.0, 0.75, 1.25]:
            yield gamma, factor


def analyze():
    """Check fitted functions on a denser grid than the fit itself."""
    wave = np.linspace(405, 1064, 660)
    visible = (wave >= 450) & (wave <= 870)
    xray = HC / np.linspace(278, 320, 421)
    line_table, summary, band = [], [], []
    for width, factor in cases():
        outputs = []
        tails = []
        for label, soot, host in materials():
            shape = {"width": width, "factor": factor, "model": label}
            phases = []
            xray_ods = []
            for phase, budget in [("core", 400.0), ("host", 250.0)]:
                lines = fit(budget * factor, width, phase, soot, host)
                for center, weight in zip(*lines[:2], strict=True):
                    line_table.append(
                        dict(
                            **shape,
                            phase=phase,
                            center=center,
                            strength=weight,
                            total=budget * factor,
                            l_inf=lines[-1],
                        )
                    )
                m = evaluate(wave, lines, width)
                ref = soot if phase == "core" else index(wave, host)
                delta = np.abs(m - ref)
                phases.append(m)
                xray_ods.append(
                    4 * np.pi * D / xray * evaluate(xray, lines, width).imag
                )
                for j in np.flatnonzero(np.isin(wave, W)):
                    band.append(
                        dict(
                            **shape,
                            phase=phase,
                            wave=wave[j],
                            n=m[j].real,
                            k=m[j].imag,
                            max_error=delta.max(),
                            max_tail=xray_ods[-1].max(),
                        )
                    )
            tails.append(np.array(xray_ods))
            outputs.append(result(D, CORE, wave, phases[1], phases[0]))
        a, b = outputs
        ratio = b / a
        for where, mask in [
            ("visible", visible),
            ("full", np.ones_like(visible)),
        ]:
            summary.append(
                dict(
                    width=width,
                    factor=factor,
                    span=where,
                    core_min=a[mask, 2].min(),
                    core_max=a[mask, 2].max(),
                    rival_min=b[mask, 2].min(),
                    rival_max=b[mask, 2].max(),
                    abs_error=np.abs(ratio[mask, 0] - 1).max(),
                    sca_error=np.abs(ratio[mask, 1] - 1).max(),
                    bare_gap=(a[mask, 3] - b[mask, 3]).min(),
                    max_tail=np.max(tails),
                    delta_tail=np.abs(tails[0] - tails[1]).max(),
                )
            )
    return dict(oscillators=line_table, dispersion=summary, causal_index=band)


def main(folder):
    """Save the valence oscillators and dense spectral comparison."""
    for name, rows in analyze().items():
        pl.DataFrame(rows).write_csv(folder / (name + ".csv"))


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
