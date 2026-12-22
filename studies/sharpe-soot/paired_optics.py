"""Test shared metrology, optical enhancement and scattering color jointly.

Widths, oscillator budgets, initial solutions and nuisance bounds are fixed
before fitting. These linearized searches supply attainable discrepancies
only. Dense verification of the actual nonlinear constraints is mandatory.
"""

from pathlib import Path

import numpy as np
import polars as pl
from rival import CORE, D
from spectra import _solve
from triple import CENTERS, layout, root
from witnesses import HC, PHASES, coefficients, powers, response

from optics import sphere

SIGNAL = 2 * np.arctanh(0.05)
RATIO = np.log(1.03)


def signals(wave, m, size):
    """Return log absolute cross sections and the core absorption share."""
    y = powers(wave, m[:, 0], m[:, 1], CORE + size[0], D + size[1])
    a, e = sphere(D + size[2], wave, m[:, 2])
    x = np.column_stack([y[:, :4], a * 1e12, (e - a) * 1e12])
    return np.log(x), y[:, -1]


def target(wave, g):
    """Reference spectra for matched materials and exact sizes."""
    ref = np.stack(
        [response(HC / wave, g, p, "base") for p in [*PHASES, "host"]], axis=1
    )
    return signals(wave, ref, np.zeros(3))[0]


def initial(folder, seed):
    """Reuse nonnegative weights from two previous six-signal solutions."""
    rows = pl.read_csv(folder / "triple_lines.csv").filter(
        limit=0.5, dk=0.2, shift=seed
    )
    out = []
    for phase in [*PHASES, "isolated"]:
        block = rows.filter(phase=phase).select("energy", "strength").to_numpy()
        out.append(
            np.array(
                [block[np.isclose(block[:, 0], v), 1].sum() for v in CENTERS]
            )
        )
    return np.concatenate(out)


def condition(z, wave, size, ref, cap):
    """Six log errors and five material restrictions at each wavelength."""
    m = root(z)
    x, q = signals(wave, m, size)
    dn = m[:, 2].real - m[:, 1].real
    k = m[:, 1].imag
    diff = m[:, 2].imag - k
    return np.column_stack(
        [
            x - ref,
            q - cap + 0.003,
            dn - 0.019,
            -dn - 0.019,
            diff - 0.19 * k,
            -diff - 0.19 * k,
        ]
    )


def search(folder, g, seed, gain, mode, cap):
    """Profile common calibration and the dielectric coefficients."""
    wave = HC / np.linspace(HC / 450, HC / 870, 23)
    ref = target(wave, g)
    offset, b, sums = layout(HC / wave, g, 3)
    eq = np.column_stack([sums, np.zeros((3, 7))])
    weights = initial(folder, seed)
    size = np.array([2.0, 2.0, -2.0]) * seed
    bounds = (
        [(0.0, None)] * len(weights)
        + [(-2, 2)] * 3
        + [(np.log(1 - gain), np.log(1 + gain))] * 3
        + [(0, None)]
    )
    cost = np.zeros(len(bounds))
    cost[-1] = 1
    for _ in range(9):
        z = offset + b @ weights

        def calc(zz, ss):
            return condition(zz, wave, ss, ref, cap)

        y = calc(z, size)
        jac = np.stack(
            [
                (calc(z + h, size) - calc(z - h, size)) / 2e-5
                for h in 1e-5 * np.eye(6)
            ],
            axis=-1,
        )
        ds = np.stack(
            [
                (calc(z, size + h) - calc(z, size - h)) / 2e-3
                for h in 1e-3 * np.eye(3)
            ],
            axis=-1,
        )
        const = y - (jac @ (z - offset)[..., None])[..., 0] - ds @ size
        # Variables are strengths, three sizes and three log gains.
        mat = np.zeros((*y.shape, len(cost)))
        mat[:, :, :-7] = jac @ b
        mat[:, :, -7:-4] = ds
        constraints = [mat[:, 6:].reshape(-1, len(cost))]
        rhs = [-const[:, 6:].ravel()]

        def mismatch(a, f, tol, constraints=constraints, rhs=rhs):
            for sign in [-1.0, 1.0]:
                ma = sign * a.reshape(-1, len(cost))
                ma[:, -1] = -tol
                constraints.append(ma)
                rhs.append(-sign * f.ravel())

        sig = mat[:, :6].copy()
        sig[:, :, -4:-1] = np.repeat(np.eye(3), 2, axis=0)
        mismatch(sig, const[:, :6], SIGNAL)
        if mode in ("paired", "both"):
            mismatch(mat[:, 0] - mat[:, 2], const[:, 0] - const[:, 2], RATIO)
        if mode in ("color", "both"):
            mismatch(
                mat[0, [1, 5]] - mat[-1, [1, 5]],
                const[0, [1, 5]] - const[-1, [1, 5]],
                RATIO,
            )
        delta = (z - offset).ravel()
        trust = np.column_stack(
            [b.reshape(-1, len(weights)), np.zeros((z.size, 7))]
        )
        constraints.extend([trust, -trust])
        rhs.extend([0.7 + delta, 0.7 - delta])
        sol = _solve(
            cost,
            np.vstack(constraints),
            np.concatenate(rhs),
            eq,
            [400.0, 250.0, 250.0],
            bounds=bounds,
        )
        if not sol.success:
            raise ArithmeticError(sol.message)
        weights = np.maximum(sol.x[:-7], 0.0)
        size = sol.x[-7:-4]
    np.testing.assert_allclose(sums @ weights, [400, 250, 250], rtol=1e-8)
    return weights, size, sol.x[-4:-1], sol.x[-1]


def check(g, weights, size, gains, mode):
    """Evaluate all metrics densely including metrics omitted during fitting."""
    wave = np.arange(450.0, 871.0)
    off, b, _ = layout(HC / wave, g, 3)
    idx = root(off + b @ weights)
    x, q = signals(wave, idx, size)
    diff = x - target(wave, g)
    log_error = abs(diff + np.repeat(gains, 2)).max()
    paired = abs(diff[:, 0] - diff[:, 2]).max()
    color = abs(diff[0, [1, 5]] - diff[-1, [1, 5]]).max()
    score = max(
        log_error / SIGNAL,
        paired / RATIO if mode in ("paired", "both") else 0.0,
        color / RATIO if mode in ("color", "both") else 0.0,
    )
    return dict(
        score=score,
        signal=np.tanh(log_error / 2),
        pair=np.expm1(paired),
        color=np.expm1(color),
        q_min=q.min(),
        q_max=q.max(),
        dn=abs(idx[:, 2].real - idx[:, 1].real).max(),
        dk=abs(idx[:, 2].imag / idx[:, 1].imag - 1).max(),
        core=size[0],
        coat=size[1],
        control=size[2],
        coated_gain=np.expm1(gains[0]),
        bare_gain=np.expm1(gains[1]),
        control_gain=np.expm1(gains[2]),
    )


def main(folder):
    """Repeat with exact number, and with two levels of number uncertainty."""
    g = coefficients(folder)
    results = []
    params = []
    for gain, cap in [(0.05, 0.5), (0.0, 0.5), (0.1, 0.5), (0.1, 0.45)]:
        for mode in ["signals", "paired", "color", "both"]:
            for seed in [0, 1]:
                w, size, y, cost = search(folder, g, seed, gain, mode, cap)
                row = check(g, w, size, y, mode)
                good = (
                    row["q_max"] < cap
                    and row["dn"] <= 0.02
                    and row["dk"] <= 0.2
                )
                job = len(results)
                results.append(
                    dict(
                        job=job,
                        gain=gain,
                        cap=cap,
                        mode=mode,
                        seed=seed,
                        objective=cost,
                        valid=good,
                        **row,
                    )
                )
                print(
                    job,
                    mode,
                    good,
                    row["score"],
                    row["signal"],
                    row["pair"],
                    row["color"],
                    flush=True,
                )
                for j in np.flatnonzero(w > 0):
                    i, k = divmod(j, len(CENTERS))
                    params.append(
                        dict(
                            job=job,
                            phase=[*PHASES, "isolated"][i],
                            energy=CENTERS[k],
                            strength=w[j],
                        )
                    )
    pl.DataFrame(results).write_csv(folder / "paired_optics.csv")
    pl.DataFrame(params).write_csv(folder / "paired_lines.csv")


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
