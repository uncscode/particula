"""Challenge three optical arms with a single dispersive rival.

Use local linear approximations only for proposal. Score the final passive
spectra with the nonlinear solver on an independent wavelength mesh.
"""

from pathlib import Path

import numpy as np
import polars as pl
from dispersion import HC, susceptibility
from rival import CORE, D
from spectra import _solve
from witnesses import PHASES, coefficients, powers, response

from optics import sphere

CENTERS = np.r_[
    np.arange(0.05, 4.01, 0.05), 5.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0
]


def layout(energy, groups, count):
    """Affine map from nonnegative oscillator strengths to complex epsilon."""
    basis = susceptibility(energy, CENTERS, 0.35)
    b = np.zeros((len(energy), 2 * count, len(CENTERS) * count))
    offset = np.zeros((len(energy), 2 * count))
    sums = np.zeros((count, b.shape[2]))
    for i in range(count):
        pos = slice(i * len(CENTERS), (i + 1) * len(CENTERS))
        sums[i, pos] = 1.0
        poles, s = groups[PHASES[min(i, 1)], "common"]
        fixed = 1 + susceptibility(energy, poles, 0.25) @ s
        offset[:, 2 * i] = fixed.real
        offset[:, 2 * i + 1] = fixed.imag
        b[:, 2 * i, pos] = basis.real
        b[:, 2 * i + 1, pos] = basis.imag
    return offset, b, sums


def readings(wave, m, shift):
    """Six cross sections in µm² and the coated core share before gains."""
    y = powers(wave, m[:, 0], m[:, 1], CORE + 2 * shift, D + 2 * shift)
    a, e = sphere(D - 2 * shift, wave, m[:, -1])
    out = np.column_stack((y[:, :4], 1e12 * a, 1e12 * (e - a)))
    out[:, 2:4] *= 1 + 0.05 * shift
    out[:, 4:] *= 1 - 0.05 * shift
    return out, y[:, -1]


def root(z):
    """Passive index for dielectric components in real, imaginary order."""
    return np.sqrt(z[:, ::2] + 1j * z[:, 1::2])


def propose(groups, shift, dk, limit):
    """Sequential linear programming, fixed grid and geometry per search."""
    wave = HC / np.linspace(HC / 870, HC / 450, 23)
    n = 3 if dk else 2
    ref = np.stack([response(HC / wave, groups, p, "base") for p in PHASES], 1)
    target = readings(wave, ref, 0)[0]
    start = ref[:, [0, 1, 1][:n]] ** 2
    z = np.stack([start.real, start.imag], axis=2).reshape(len(wave), -1)
    offset, b, sums = layout(HC / wave, groups, n)
    eq = np.column_stack([sums, np.zeros(n)])
    cost = np.r_[np.zeros(b.shape[2]), 1.0]

    def errors(point):
        m = root(point)
        vals, share = readings(wave, m, shift)
        err = (vals - target) / (vals + target)
        con = np.column_stack([err, -err, share - limit + 0.003])
        if dk:
            dn = m[:, 2].real - m[:, 1].real
            k = m[:, 1].imag
            diff = m[:, 2].imag - k
            con = np.column_stack(
                [
                    con,
                    dn - 0.0190,
                    -dn - 0.0190,
                    diff - (dk - 0.010) * k,
                    -diff - (dk - 0.010) * k,
                ]
            )
        return con

    for _ in range(9):
        err = errors(z)
        jac = np.stack(
            [
                (errors(z + step) - errors(z - step)) / 2e-5
                for step in np.eye(2 * n) * 1e-5
            ],
            axis=-1,
        )
        rhs = (jac @ (z - offset)[..., None])[..., 0] - err
        coef = np.zeros_like(err)
        coef[:, :12] = -1.0
        mat = np.concatenate([jac @ b, coef[..., None]], axis=2)
        trust = np.column_stack([b.reshape(-1, b.shape[-1]), np.zeros(z.size)])
        delta = (z - offset).ravel()
        sol = _solve(
            cost,
            np.vstack([mat.reshape(-1, len(cost)), trust, -trust]),
            np.r_[rhs.ravel(), 0.85 + delta, 0.85 - delta],
            eq,
            [400.0, 250.0, 250.0][:n],
        )
        if not sol.success:
            raise ArithmeticError(sol.message)
        weights = np.maximum(sol.x[:-1], 0.0)
        z = offset + b @ weights
    np.testing.assert_allclose(sums @ weights, [400, 250, 250][:n], rtol=1e-8)
    return weights


def evaluate(groups, weights, shift, dk, limit):
    """Assess the candidate, including control mismatch, power and OD drift."""
    n = 3 if dk else 2
    wave = np.arange(450.0, 871.0)
    base = np.stack([response(HC / wave, groups, p, "base") for p in PHASES], 1)
    target, q = readings(wave, base, 0)
    off, b, _ = layout(HC / wave, groups, n)
    m = root(off + b @ weights)
    val, share = readings(wave, m, shift)
    err = np.abs((val - target) / (val + target))
    grid = 278 + np.arange(4201) / 100
    drift = 0.0
    for i in range(n):
        phase = PHASES[min(i, 1)]
        temp = {
            **groups,
            (phase, "trial"): (CENTERS, weights.reshape(n, -1)[i]),
        }
        diff = response(grid, temp, phase, "trial") - response(
            grid, groups, phase, "base"
        )
        drift = max(drift, np.max(abs(4 * np.pi * grid * D * diff.imag / HC)))
    summary = dict(
        shift=shift,
        dk=dk,
        limit=limit,
        peak=err.max(),
        coated=err[:, :2].max(),
        bare=err[:, 2:4].max(),
        isolated=err[:, 4:].max(),
        dn_max=max(abs(m[:, 1].real - m[:, -1].real)),
        dk_max=max(abs(m[:, -1].imag / m[:, 1].imag - 1)),
        q_min=q.min(),
        q_max=q.max(),
        share_min=share.min(),
        share_max=share.max(),
        od_drift=drift,
    )
    return summary


def main(folder):
    """Fit one optical family per target share and metrology scenario."""
    groups = coefficients(folder)
    rows = []
    records = []
    for limit in [0.5, 0.45]:
        for shift in [0, 1]:
            for dk in [0.0, 0.2, 0.4]:
                weights = propose(groups, shift, dk, limit)
                row = evaluate(groups, weights, shift, dk, limit)
                print(
                    limit,
                    shift,
                    dk,
                    row["peak"],
                    row["share_max"],
                    row["dk_max"],
                    flush=True,
                )
                for j, s in enumerate(weights):
                    if s > 0:
                        i, k = divmod(j, len(CENTERS))
                        records.append(
                            dict(
                                shift=shift,
                                dk=dk,
                                limit=limit,
                                phase=["core", "host", "isolated"][i],
                                energy=CENTERS[k],
                                strength=s,
                            )
                        )
                rows.append(row)
    pl.DataFrame(rows).write_csv(folder / "triple.csv")
    pl.DataFrame(records).write_csv(folder / "triple_lines.csv")


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
