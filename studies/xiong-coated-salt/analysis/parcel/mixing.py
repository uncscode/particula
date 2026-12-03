"""Place the coated population alongside an identical background in the same updraft."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import ndtr
from optics import HEIGHT, NUMBER, mie_table
from growth import ALPHA, AIR, G, GAMMA, R_WATER, S0, material
from cutoff import locate


def mixed(job):
    chain, share, source, kappa, bins = job
    w, nodes = 0.5, 3201
    labels = [f"fixed_kappa={kappa:.12g}", "fixed_kappa=0.3"]
    portions = np.array([share, 1 - share])
    mats = [material(label, chain, "AS", 0.7, bins, nodes) for label in labels]
    edges, dry = mats[0][:2]
    weights = np.diff(ndtr(np.log(edges / 75.0) / np.log(1.5)))
    weights /= weights.sum()
    number = (NUMBER * 1e6 * portions[:, None] * weights[None, :]).ravel()
    assert np.isclose(number.sum(), NUMBER * 1e6)
    mass = 4 * np.pi / 3 * R_WATER * 1e-18 * number / AIR
    x0 = np.concatenate([m[3] for m in mats])
    base = mass @ x0**1.5

    def supersat(t, x):
        return S0 + ALPHA * w * t - GAMMA * (mass @ np.maximum(x, 0.0) ** 1.5 - base)

    def equilibrium(x, index):
        pairs = [m[2](r) for m, r in zip(mats, x.reshape(2, bins))]
        return np.concatenate([p[index] for p in pairs])

    def rhs(t, x):
        return 2e12 * G * (supersat(t, x) - equilibrium(x, 0))

    def jac(t, x):
        gradient = -1.5 * GAMMA * mass * np.sqrt(np.maximum(x, 0.0))
        matrix = np.broadcast_to(gradient, (len(x), len(x))).copy()
        matrix.flat[:: len(x) + 1] -= equilibrium(x, 1)
        return 2e12 * G * matrix

    sol = solve_ivp(
        rhs,
        (0, HEIGHT / w),
        x0,
        method="BDF",
        jac=jac,
        rtol=2e-6,
        atol=1e-10,
        max_step=1.5,
        dense_output=True,
    )
    assert sol.success and np.min(sol.y) > 0
    ss = supersat(sol.t, sol.y)
    counts = []
    ntrace = 0
    for i, (label, mat) in enumerate(zip(labels, mats)):
        if not portions[i]:
            counts.append(0.0)
            continue
        path = sol.t, ss, dry, sol.y[i * bins : (i + 1) * bins].max(axis=1) / mat[4]
        single = label, chain, "AS", 0.7, NUMBER, 75.0, 1.5, w, HEIGHT, bins, nodes
        result = locate(single, path)
        counts.append(NUMBER * portions[i] * result["activated_fraction"])
        ntrace += result["tracer_runs"]
    z = np.linspace(0.0, HEIGHT, 401)
    radii = np.sqrt(sol.sol(z / w))
    grid, q = mie_table(True)
    assert radii.max() < grid[-1]
    area = np.pi * 1e-12 * radii**2 * number[:, None] * (radii >= 1.0)
    extinction = np.sum(area * np.interp(radii, grid, q), axis=0)
    return dict(
        chain=chain,
        share=share,
        source=source,
        kappa=kappa,
        bins=bins,
        coated_activated_cm3=counts[0],
        background_activated_cm3=counts[1],
        activated_cm3=sum(counts),
        tau_550=np.trapezoid(extinction, z),
        reff_um=np.sum(area[:, -1] * radii[:, -1]) / np.sum(area[:, -1]),
        tracer_runs=ntrace,
    )
