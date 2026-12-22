"""Verify three passive alternatives across both spectral domains.

The third case is an explicit independent counterexample, supplied as
positive oscillator coefficients. It is checked here without further fit.
"""

from pathlib import Path

import numpy as np
import polars as pl
from dispersion import HC, susceptibility
from dissipation import losses
from rival import CORE, D
from spectra import normalized, read_panels
from visibility import PRIMARY, projection, score

from optics import sphere

WIDTH = 0.35
EDGE = 0.25
MODELS = ["base", "fit", "third"]
PHASES = ["core", "host"]


def coefficients(folder, eg=EDGE, vg=WIDTH):
    """Verify common and valence budgets independently for each model."""
    t = pl.read_csv(folder / "dielectric.csv").filter(edge_width=eg)
    groups = {}
    if (eg, vg) == (EDGE, WIDTH):
        t = t.vstack(pl.read_csv(folder / "third.csv").select(t.columns))
    for (phase, model), a in t.partition_by(
        "phase", "model", as_dict=True
    ).items():
        b = a.filter(width=eg if model == "common" else vg)
        if not b.height:
            continue
        amount = (200.0, 100.0) if model == "common" else (400.0, 250.0)
        m = b.select("energy", "strength").to_numpy()
        if m.min() < 0:
            raise ArithmeticError("Negative strength")
        np.testing.assert_allclose(
            m[:, 1].sum(), amount[PHASES.index(phase)], rtol=1e-9
        )
        groups[phase, model] = m.T
    return groups


def response(energy, groups, phase, model, eg=EDGE, vg=WIDTH):
    """Sum the two groups in small batches and take the passive root."""
    eps = np.ones_like(energy, dtype=complex)
    for label, w in [("common", eg), (model, vg)]:
        x, s = groups[phase, label]
        for j in range(0, len(energy), 256):
            p = slice(j, j + 256)
            eps[p] += susceptibility(energy[p], x, w) @ s
    if eps.imag.min() <= 0:
        raise ArithmeticError("Nonpassive dielectric function")
    return np.sqrt(eps)


def powers(wave, core, host, dc=CORE, d=D):
    """Return absolute coated and bare cross sections and coated core share."""
    a, e, c = losses(d, wave, (dc / d) ** 3, core, host)
    b, be = sphere(dc, wave, core)
    return np.stack(
        [1e12 * a, 1e12 * (e - a), 1e12 * b, 1e12 * (be - b), c / a], axis=-1
    )


def scan(folder):
    """Evaluate between fitting knots. Each reference has fixed jump scale."""
    panels = read_panels(folder)
    eg_grid = 278 + np.arange(4201) / 100
    r = np.arange(5) * 35
    for eg in [0.1, 0.25, 0.5, 1.0]:
        for vg in [0.35, 0.8]:
            groups = coefficients(folder, eg, vg)
            for model in MODELS if (eg, vg) == (EDGE, WIDTH) else MODELS[:2]:
                traces = []
                err = []
                for i, phase in enumerate(PHASES):
                    ref = normalized(panels[PRIMARY[i]], eg_grid)
                    m = response(eg_grid, groups, phase, model, eg, vg)
                    od = 4 * np.pi * D * eg_grid / HC * m.imag
                    err.append(np.max(abs(od - (1 if i == 0 else 0.5) * ref)))
                    traces.append(od)
                t = np.stack(traces)
                if model == "base":
                    ref_t = t
                order = [740, 1050, 2900, 4200, *range(0, 4201, 10)]
                od = projection(D, 0.1, 1.0, "core", r, t[:, order], tau=1.0)
                spec = od - od[:, [4]]
                _, full, _ = score(spec, 1.0)
                _, four, _ = score(spec, 1.0, "four")
                yield dict(
                    edge_width=eg,
                    width=vg,
                    model=model,
                    core_error=err[0],
                    host_error=err[1],
                    drift=np.max(np.abs(t - ref_t)),
                    central_full=full[0],
                    central_four=four[0],
                )


def curves(folder):
    """Generate the intact and bare predictions for the three witnesses."""
    groups = coefficients(folder)
    wave = np.arange(450.0, 871.0)
    for model in MODELS:
        c, h = [response(HC / wave, groups, p, model) for p in PHASES]
        y = powers(wave, c, h)
        if model == "base":
            ref = y
        error = abs(y[:, :4] / ref[:, :4] - 1)
        if error[:, :2].max() > 0.03:
            raise ArithmeticError("Intact cross sections diverged")
        if model == "third":
            np.testing.assert_allclose(
                y[[0, -1], :3], ref[[0, -1], :3], rtol=1e-7
            )
        for i, w in enumerate(wave):
            a, s, b, g, q = y[i]
            yield dict(
                model=model,
                wave=w,
                core_n=c[i].real,
                core_k=c[i].imag,
                host_n=h[i].real,
                host_k=h[i].imag,
                total_abs=a,
                total_sca=s,
                bare_abs=b,
                bare_sca=g,
                share=q,
                bare_ratio=b / a,
                enhancement=q * a / b,
                relative_abs=a / ref[i, 0],
                relative_sca=s / ref[i, 1],
                relative_bare=g / ref[i, 3],
            )


def main(folder):
    """Save the checks separately from the spectral observations."""
    pl.DataFrame(list(scan(folder))).write_csv(folder / "edge_fine.csv")
    pl.DataFrame(list(curves(folder))).write_csv(folder / "witnesses.csv")


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
