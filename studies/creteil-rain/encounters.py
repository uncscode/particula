"""Recompute the 6.8 µm dry salt response on CUDA, preserving the original streams."""

from pathlib import Path

import numpy as np
import warp as wp
from column import nodes, props, run, weather
from particula.particles import get_water_volume_from_kappa

F = wp.float64
V = wp.vec3d


@wp.func
def flow(x: V):
    # Potential flow in drop radii, with unit far-field speed along +z.
    ri = F(1.0) / wp.max(F(1.0), wp.length(x))
    q = ri * ri * ri
    g = F(1.5) * q
    return V(F(0.0), F(0.0), F(1.0) - q + g) - x * (g * x[2] * ri * ri)


@wp.kernel
def fall(
    inputs: wp.array2d(dtype=F),
    timescale: F,
    stop: F,
    seed: int,
    n: int,
    upstream: F,
    limit: F,
    hits: wp.array2d(dtype=F),
):
    i, j = wp.tid()
    # Within each original 128-row launch, case 6 of each group of
    # eight was potential flow at 6.8 µm. Keep that exact RNG indexing.
    row = i * 8 + 6
    state = wp.rand_init(seed + (row // 128) * 128, (row % 128) * n + j)
    one = F(1.0)
    zero = F(0.0)
    st = inputs[i, 0]
    target = one + inputs[i, 1]
    diff = inputs[i, 2]
    gravity = inputs[i, 3]
    rep = inputs[i, 4]
    u = (F(j) + F(wp.randf(state))) / F(n)
    b = limit * u * u
    weight = F(4.0) * limit * limit * u * u * u
    x = V(b, zero, -upstream)
    v = V(zero, zero, one - gravity)
    t = F(0.0)
    result = F(-1.0)
    while t < stop:
        r = wp.length(x)
        if r <= target:
            result = weight
            break
        if x[2] > F(2.0) or (x[2] > F(0.4) and r > F(1.4)):
            result = zero
            break
        h = timescale * wp.clamp((r - one) * F(3.0), F(0.25), F(6.0))
        # exponential midpoint, linearized Schiller-Naumann drag
        fluid = flow(x)
        f = one + F(0.15) * wp.pow(rep * wp.length(fluid - v), F(0.687))
        tau = st / f
        a = fluid - V(zero, zero, gravity / f)
        half = F(0.5) * h
        xm = x + half * a + (v - a) * (tau * (one - wp.exp(-half / tau)))
        vm = a + (v - a) * wp.exp(-half / tau)
        um = flow(xm)
        fm = one + F(0.15) * wp.pow(rep * wp.length(um - vm), F(0.687))
        tm = st / fm
        am = um - V(zero, zero, gravity / fm)
        decay = wp.exp(-h / tm)
        x = x + h * am + (v - am) * (tm * (one - decay))
        v = am + (v - am) * decay
        if diff > zero:
            x = x + wp.sqrt(F(2.0) * diff * h) * V(
                F(wp.randn(state)), F(wp.randn(state)), F(wp.randn(state))
            )
        t += h
    hits[i, j] = result


def parameters():
    """Map 80 ground sizes to midpoint properties in each of 16 layers."""
    diameters, _ = nodes(5)
    _, (z, dm, vel, _, rh) = run(diameters, nz=496)
    ix = np.arange(15, len(z), 31)
    rho, visc, *_ = props(z[ix], 1.0)
    T = weather(z[ix])[1]
    rows = []
    for k, a in enumerate(ix):
        water = float(get_water_volume_from_kappa(1.0, 1.1, min(0.995, rh[a])))
        dp = 6.8e-6 * (1 + water) ** (1 / 3)
        density = (2160 + 1000 * water) / (1 + water)
        kn = 2 * 66e-9 * (1.2 / rho[k]) / dp
        cc = 1 + kn * (1.257 + 0.4 * np.exp(-1.1 / kn))
        tau = cc * density * dp**2 / (18 * visc[k])
        diff = 1.380649e-23 * T[k] * cc / (3 * np.pi * visc[k] * dp)
        radius = dm[a] / 2
        speed = vel[a]
        rows.append(
            np.column_stack(
                (
                    tau * speed / radius,
                    dp / (2 * radius),
                    diff / (speed * radius),
                    tau * 9.80665 / speed,
                    dp * speed * rho[k] / visc[k],
                )
            )
        )
    return np.vstack(rows)


def simulate(seed, device="cuda:0"):
    """Estimate contact area per geometric cross section and correct incident flux."""
    arr = parameters()
    n = 16384
    inputs = wp.array(arr, dtype=F, device=device)
    out = wp.empty((len(arr), n), dtype=F, device=device)
    wp.launch(
        fall,
        dim=out.shape,
        inputs=[inputs, F(0.01), F(90.0), seed, n, F(8.0), F(1.35), out],
        device=device,
    )
    wp.synchronize_device(device)
    hits = out.numpy()
    assert np.isfinite(hits).all() and hits.min() >= 0
    assert not hits[:, int(0.97 * n) :].any()
    return (hits.mean(1) * (1 - arr[:, 3])).reshape(16, 80)


if __name__ == "__main__":
    wp.init()
    efficiencies = np.stack([simulate(seed) for seed in [120931, 240101]])
    np.save("efficiencies.npy", efficiencies)
    print("Saved", efficiencies.shape, "to", Path("efficiencies.npy").resolve())
