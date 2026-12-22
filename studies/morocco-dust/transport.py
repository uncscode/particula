"""Replay 1 km first passages on CUDA using common paths across grain sizes."""

import argparse
import math

import numpy as np
import particula as par
import warp as wp
from analysis import PATHS, diameters, read

DEVICE = "cuda:0"


def speeds():
    """Dry spherical grains in air at 273.15 K and 90 kPa."""
    d = diameters() * 1e-6
    viscosity = par.gas.get_dynamic_viscosity(273.15)
    mean_path = par.gas.get_molecule_mean_free_path(
        temperature=273.15, pressure=90000.0, dynamic_viscosity=viscosity
    )
    slip = par.particles.get_cunningham_slip_correction(2 * mean_path / d)
    v = par.particles.get_particle_settling_velocity_with_drag(
        particle_radius=d / 2,
        particle_density=np.full_like(d, 2600.0),
        fluid_density=90000.0 / (287.05 * 273.15),
        dynamic_viscosity=viscosity,
        slip_correction_factor=slip,
        tol=1e-10,
    )
    np.testing.assert_(np.all((v > 0) & (v < 0.15)) and np.all(np.diff(v) > 0))
    return v


def coefficients(dt, tau=60.0):
    """Joint normal increments of velocity and integrated displacement."""
    r = math.exp(-dt / tau)
    c = tau * (1 - r)
    sig = math.sqrt(1 - r * r)
    a = tau * (1 - r) ** 2 / sig
    b = math.sqrt(2 * tau * (dt - 2 * c) + tau**2 * (1 - r * r) - a * a)
    return r, sig, c, a, b


@wp.kernel
def passage(
    seed: int,
    steps: int,
    block: int,
    dt: wp.float64,
    z0: wp.float64,
    drift: wp.float64,
    sd: wp.array(dtype=wp.float64),
    r: wp.float64,
    sig: wp.float64,
    c: wp.float64,
    a: wp.float64,
    b: wp.float64,
    out: wp.array2d(dtype=wp.float64),
):
    """Track the settling speeds still between absorbing boundaries."""
    i = wp.tid()
    rng = wp.rand_init(seed, i)
    w = sd[0] * wp.sqrt(
        -wp.float64(2.0) * wp.log(wp.float64(1.0) - wp.float64(wp.randf(rng)))
    )
    z = z0
    top = wp.float64(-1.0)
    ground = wp.float64(1.0)
    for j in range(steps):
        scale = sd[j // block]
        x = wp.float64(wp.randn(rng))
        y = wp.float64(wp.randn(rng))
        z = z + drift * dt + c * w + scale * (a * x + b * y)
        w = r * w + scale * sig * x
        elapsed = wp.float64(j + 1) * dt
        # For settling speed v, height is z - v * elapsed. Keep the
        # interval of speeds that have not crossed either boundary yet.
        top = wp.max(top, wp.min(ground, (z - wp.float64(1000.0)) / elapsed))
        ground = wp.min(ground, wp.max(top, z / elapsed))
        if (
            top >= wp.float64(0.15)
            or ground <= wp.float64(0.0)
            or ground <= top
        ):
            break
    out[i, 0] = top
    out[i, 1] = ground


def track(row, v, dt):
    """Count arrivals at 1 km before deposition or the six-hour deadline."""
    wind = np.array([row[f"wind_{j}"] for j in range(24)])
    scale = wp.array(1.25 * wind, dtype=wp.float64, device=DEVICE)
    z0 = 2.58 if row["start_s"] < 296100 else 2.65
    block = int(900 / dt)
    args = [
        24 * block,
        block,
        wp.float64(dt),
        wp.float64(z0),
        wp.float64(0.02),
        scale,
        *(wp.float64(q) for q in coefficients(dt)),
    ]
    n = PATHS // 8
    out = wp.empty((n, 2), dtype=wp.float64, device=DEVICE)
    hits = np.zeros(len(v), dtype=int)
    for batch in range(8):
        seed = 1820000 + 100 * row["seed_index"] + batch
        wp.launch(
            passage, dim=n, inputs=[seed, *args], outputs=[out], device=DEVICE
        )
        wp.synchronize_device(DEVICE)
        top, ground = out.numpy().T
        np.testing.assert_(
            np.all(np.isfinite(top + ground)) and np.all(top <= ground)
        )
        up = n - np.searchsorted(np.sort(top), v, side="left")
        down = np.searchsorted(np.sort(ground), v, side="right")
        np.testing.assert_(np.all(up + down <= n))
        hits += up
    return hits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="run all 70 starts")
    parser.add_argument(
        "--refine", action="store_true", help="also halve the step"
    )
    options = parser.parse_args()
    v = speeds()
    saved = read("hits", "figure-data")
    wp.init()
    print(wp.get_device(DEVICE).name, v)
    for j, row in enumerate(read("releases").iter_rows(named=True)):
        np.testing.assert_(saved["seed_index"][j] == row["seed_index"])
        expected = np.array(saved.row(j)[1:])
        hits = track(row, v, 1.25)
        print(row["seed_index"], hits, flush=True)
        np.testing.assert_array_equal(hits, expected)
        if options.refine:
            fine = track(row, v, 0.625)
            print(
                "Maximum absolute passage fraction change",
                np.max(abs(fine - hits)) / PATHS,
            )
        if not options.all:
            break
