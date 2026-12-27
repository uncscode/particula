"""Regenerate wave-pool trajectories on CUDA, preserving block seeds."""

import sys
import time
from pathlib import Path

import numpy as np
import particula as par
import warp as wp
from scipy.stats import qmc

from analysis import GRADIENTS, HEIGHTS, RADII

wp.init()
DEV = "cuda:0"
MU = par.gas.get_dynamic_viscosity(296.55)
LAM = par.gas.get_molecule_mean_free_path(0.0289652, 296.55, 101325.0, MU)


@wp.func
def fall(r: wp.float32, rho: wp.float32, mu: wp.float32, lam: wp.float32):
    """Return slip- and drag-corrected fall speed in m/s."""
    kn = lam / r
    cc = 1.0 + kn * (1.257 + 0.4 * wp.exp(-1.1 / kn))
    v = 2.0 * r * r * (rho - 1.19) * 9.80665 * cc / (9.0 * mu)
    for _ in range(12):
        re = 2.0 * r * v * 1.19 / mu
        v = 0.5 * v + 0.5 * (
            2.0 * r * r * (rho - 1.19) * 9.80665 * cc / (9.0 * mu)
        ) / (1.0 + 0.15 * wp.pow(re, 0.687))
    return v


@wp.kernel
def run(
    r80: wp.array(dtype=wp.float32),
    K: wp.array(dtype=wp.float32),
    H: wp.array(dtype=wp.float32),
    kv: wp.array(dtype=wp.float32),
    dr: wp.array(dtype=wp.float32),
    am: wp.array(dtype=wp.float32),
    tp: wp.array(dtype=wp.float32),
    np_: int,
    nr: int,
    dt: float,
    n: int,
    seed: int,
    beta: float,
    mu: float,
    lam: float,
    air: wp.array(dtype=wp.float32, ndim=2),
    cr: wp.array(dtype=wp.float32, ndim=2),
):
    """Accumulate residence and settling in three 20 cm layers."""
    i = wp.tid()
    g = i // np_
    c = g // nr
    s = wp.rand_init(seed, i)
    top = tp[c]
    ra = r80[g % nr] * am[c]
    rf = r80[g % nr] * 1.9  # ~75% RH ambient, seawater drop at formation
    z = float(-H[c] * wp.log(1.0 - 0.999999 * wp.randf(s)))
    k = K[c]
    t = float(0.0)
    if z > top:
        z = top * 0.999
    for j in range(n):
        # diffusion-limited drying: r^2 falls linearly, rate 1.0e-10*4 m2/s scale at (Seq-RH)~.23
        r2 = rf * rf - dr[c] * t
        r = ra
        if r2 > ra * ra:
            r = wp.sqrt(r2)
        x = ra / r
        rho = 1000.0 + 150.0 * x * x * x
        v = fall(r, rho, mu, lam)
        u = wp.tanh(z - 1.537)
        drift = k * beta * (1.0 - u * u)
        z = (
            z
            + (drift - v) * dt
            + wp.sqrt(2.0 * k * (1.0 + beta * u) * dt) * wp.randn(s)
        )
        if z > top:
            z = 2.0 * top - z
        for h in range(3):
            zh = 0.47
            if h == 1:
                zh = 1.537
            if h == 2:
                zh = 2.604
            if wp.abs(z - zh) < 0.1:
                wp.atomic_add(air, g, h, dt / 0.2 / float(np_))
                wp.atomic_add(cr, g, h, v * dt / 0.2 / float(np_))
        t = t + dt
        if z <= 0.0:
            return
        if wp.randf(s) < kv[c] * dt:
            return


def simulate(r80, cases, npart=4096, dt=0.02, tmax=600.0, seed=7, beta=0.0):
    """Simulate an eight-setting block on CUDA."""
    nr = len(r80)
    nc = len(cases)
    C = np.array(cases, np.float32)
    a = wp.zeros((nc * nr, 3), dtype=wp.float32, device=DEV)
    q = wp.zeros_like(a)
    t0 = time.time()

    def f(x):
        return wp.array(
            np.asarray(x, np.float32), dtype=wp.float32, device=DEV
        )

    wp.launch(
        run,
        dim=nc * nr * npart,
        inputs=[
            f(r80),
            f(C[:, 0]),
            f(C[:, 1]),
            f(C[:, 2]),
            f(C[:, 3]),
            f(C[:, 4]),
            f(C[:, 5]),
            npart,
            nr,
            dt,
            int(tmax / dt),
            seed,
            beta,
            float(MU),
            float(LAM),
            a,
            q,
        ],
        device=DEV,
    )
    wp.synchronize()
    return (
        a.numpy().reshape(nc, nr, 3),
        q.numpy().reshape(nc, nr, 3),
        time.time() - t0,
    )


def generate(folder):
    """Keep each eight-setting group intact across all three runs."""
    folder.mkdir(exist_ok=True, parents=True)
    u = qmc.Sobol(6, seed=101).random(64)

    def log_range(column, low, high):
        return low * (high / low) ** u[:, column]

    params = np.c_[
        log_range(0, 0.005, 0.3),
        log_range(1, 2e-4, 1e-2),
        log_range(2, 3e-11, 6e-10),
        0.9 + 0.15 * u[:, 3],
        3 + 5 * u[:, 4],
    ]
    for beta in GRADIENTS:
        for name, count, dt, delta in [
            ("main", 8, 0.005, 0),
            ("seed", 7 if beta == ".75" else 8, 0.005, 170000),
            ("fine", 3, 0.0025, 0),
        ]:
            air = []
            flux = []
            for block in range(count):
                cases = [
                    (p[0], h, *p[1:])
                    for p in params[8 * block : 8 * block + 8]
                    for h in HEIGHTS
                ]
                a, d, elapsed = simulate(
                    RADII,
                    cases,
                    8192,
                    dt,
                    480.0,
                    seed=1000 + 48 * block + delta,
                    beta=float(beta),
                )
                print(
                    name,
                    beta,
                    block,
                    elapsed,
                    wp.get_device(DEV).name,
                    flush=True,
                )
                air.append(a.reshape(8, 6, 31, 3))
                flux.append(d.reshape(8, 6, 31, 3))
                if name != "main":
                    np.savez_compressed(
                        folder / f"{name}_{beta}_{block}.npz",
                        air=air[-1],
                        dep=flux[-1],
                    )
            if name == "main":
                np.savez_compressed(
                    folder / f"main_{beta}.npz",
                    air=np.concatenate(air),
                    dep=np.concatenate(flux),
                )


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
