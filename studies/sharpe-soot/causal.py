"""Construct two passive spectra that also include the carbon edge.

The Lorentz parameters demonstrate existence within this model. They are
neither measured transitions nor unique estimates. The signal strength is
fixed by phase. Each edge fit is common to both cases, with a positive
spectator contribution at 500 eV outside the measured band.
"""

from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
from dispersion import HC, fit, susceptibility
from rival import CORE, D, materials, result
from scipy.optimize import nnls
from visibility import PRIMARY, E, projection, references, score


def epsilon_term(energy, center, strength, gamma):
    """Compute the susceptibility of one oscillator family."""
    return susceptibility(energy, center, gamma) @ strength


def edge_lines(reference, phase, gamma):
    """First-order absorption fit; results always use complex square roots."""
    scale = 1.0 if phase == "core" else 0.5
    budget = 200.0 * scale
    center = np.r_[E, 500.0]
    a = 2 * np.pi * D * E[:, None] / HC * susceptibility(E, center, gamma).imag
    v, _ = nnls(a[:, :-1] - a[:, [-1]], reference * scale - budget * a[:, -1])
    strength = np.r_[v, budget - v.sum()]
    if strength.min() < 0:
        raise ArithmeticError("Insufficient edge strength")
    return center[strength > 0], strength[strength > 0]


def composite(eg, vg, refs, edges):
    """Combine the shared edge with separate valence responses."""
    grid = np.arange(450, 871)
    modes = {}
    tails = {}
    constants = []
    rows = []
    for label, soot, host in materials():
        vis = []
        full = []
        for key, ref, budget in zip(
            ("core", "host"), PRIMARY, [400.0, 250.0], strict=True
        ):
            center, strength = edges[key]
            edge = partial(
                epsilon_term, center=center, strength=strength, gamma=eg
            )
            p, v, _ = fit(budget, vg, key, soot, host, edge=edge)
            valence = partial(epsilon_term, center=p, strength=v, gamma=vg)
            for e0, s0 in zip(p, v, strict=True):
                constants.append(
                    dict(
                        edge_width=eg,
                        width=vg,
                        phase=key,
                        model=label,
                        energy=e0,
                        strength=s0,
                    )
                )
            vis.append(np.sqrt(1 + valence(HC / grid) + edge(HC / grid)))
            m = np.sqrt(1 + valence(E) + edge(E))
            od = 4 * np.pi * D * E / HC * m.imag
            scale = budget == 400.0
            norm = (od - od[0]) / (od[-1] - od[0])
            rows.append(
                dict(
                    edge_width=eg,
                    width=vg,
                    phase=key,
                    model=label,
                    maximum=abs(od - refs[ref] * (1 if scale else 0.5)).max(),
                    normalized=abs(norm - refs[ref]).max(),
                    rms=np.mean((norm - refs[ref]) ** 2) ** 0.5,
                    pre=od[0],
                    jump=od[-1] - od[0],
                    delta=1 - m.real.min(),
                )
            )
            full.append(od)
        modes[label] = result(D, CORE, grid, vis[1], vis[0])
        tails[label] = np.stack(full)
    data = {}
    x, y = modes["base"], modes["fit"]
    data.update(
        edge_width=eg,
        width=vg,
        core_min=x[:, 2].min(),
        core_max=x[:, 2].max(),
        rival_min=y[:, 2].min(),
        rival_max=y[:, 2].max(),
        abs_error=np.abs(y[:, 0] / x[:, 0] - 1).max(),
        sca_error=np.abs(y[:, 1] / x[:, 1] - 1).max(),
        bare_gap=(x[:, 3] - y[:, 3]).min(),
        difference=np.abs(tails["base"] - tails["fit"]).max(),
    )
    ax = np.arange(-140, 141, 35)
    r = np.unique(np.hypot(ax[:, None], ax))
    for label, t in tails.items():
        # Here the inputs already give the total OD for each material
        # per 200 nm. Use unit scale and subtraction *after* beam averaging.
        wanted = [74, 105, 290, 420] + [
            j for j in range(len(E)) if j not in [74, 105, 290, 420]
        ]
        od = projection(D, 0.1, 1.0, "core", r, t[:, wanted], tau=1.0)
        spec = od - od[:, [4]]
        aromatic, si, jump = score(spec, refs[3][74])
        good = (aromatic > 0.35) & (jump > 0.05)
        data[label + "_peak"] = si[good].max()
        data[label + "_four"] = score(spec, refs[3][74], "four")[1][good].max()
    data["worst_od"] = max(r["maximum"] for r in rows)
    data["worst_scaled"] = max(r["normalized"] for r in rows)
    return data, constants, rows


def run(refs):
    """Evaluate every pair of linewidth assumptions on the same grid."""
    band, checks, lines = [], [], []
    for eg in [0.1, 0.25, 0.5, 1.0]:
        edges = {}
        for i, phase in zip(PRIMARY, ["core", "host"], strict=True):
            e, s = edge_lines(refs[i], phase, eg)
            edges[phase] = e, s
            for a, b in zip(e, s, strict=True):
                lines.append(
                    dict(
                        edge_width=eg,
                        width=eg,
                        phase=phase,
                        model="common",
                        energy=a,
                        strength=b,
                    )
                )
        for vg in [0.35, 0.8]:
            result, constants, rows = composite(eg, vg, refs, edges)
            band.append(result)
            lines.extend(constants)
            checks.extend(rows)
    return dict(causal=band, edge_residual=checks, dielectric=lines)


def main(folder):
    """Write coupled dielectric functions and residual checks."""
    for name, rows in run(references(folder)).items():
        pl.DataFrame(rows).write_csv(folder / (name + ".csv"))


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
