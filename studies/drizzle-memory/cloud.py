"""Size-dependent collection, a continuous sweep and discrete collision paths.

Study units are µm diameter, g per drop, m, s, g/m³ and count/m³.
Case columns are liquid water, background count, height, collector water,
diameter, log diameter cue, log water cue, multiplier and log multiplier cue.
State columns are collector water, count and distance fallen.
"""

import ctypes as ct
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
from particula.particles.properties.settling_velocity import (
    get_particle_settling_velocity_with_drag as drag,
)
from scipy.interpolate import RegularGridInterpolator

DATA = (
    Path(__file__).resolve().parents[2]
    / "website/public/study-data/drizzle-memory"
)
with (
    ZipFile(DATA / "source-data.zip") as archive,
    archive.open("hall.csv") as source,
):
    table = pl.read_csv(source)
radii = [10, 20, 30, 40, 50, 60, 70, 100, 150, 200, 300]
if not (table.columns == ["ratio", *map(str, reversed(radii))]):
    raise ValueError("Unexpected collector radii")
hall = table.to_numpy()
if not (hall.shape == (20, 12) and np.isfinite(hall).all()):
    raise ValueError("Incomplete efficiency table")
tab = RegularGridInterpolator((hall[:, 0], radii), hall[:, 1:][:, ::-1])
T = 263.15
mu = 1.458e-6 * T**1.5 / (T + 110.4)
grid = np.arange(1.0, 2049.0, 0.25)
speed = drag(
    grid * 5e-7, np.full_like(grid, 1000.0), 1.2, mu, np.ones_like(grid)
)


def v(d):
    """Interpolate Particula fall speed in m/s for diameter in µm."""
    if not (np.all((d >= 1) & (d <= grid[-1]))):
        raise ValueError("Diameter outside the drag lookup")
    return np.interp(d, grid, speed)


# mass g
def mass(d):
    """Return liquid drop mass in g for diameter in µm."""
    return np.pi / 6 * 1e-12 * d**3


def diam(m):
    """Convert individual drop mass in g to diameter in µm."""
    return np.cbrt(m / (np.pi / 6 * 1e-12))


def rate(d, b, number):
    """Compute the collision hazard in inverse seconds."""
    return (
        np.pi
        / 4
        * 1e-12
        * (d + b) ** 2
        * (v(d) - v(b))
        * tab((np.clip(b / d, 0.05, 1), np.clip(d / 2, 10, 300)))
        * number
    )


def cases(seed, pairs, high=False):
    """Draw shared forcing and two candidate diameters per group."""
    r = np.random.default_rng(seed)

    def uniform(a, b):
        return r.uniform(a, b, pairs).repeat(2)

    liquid = uniform(0.16, 0.47)
    number = (
        np.exp(
            uniform(np.log(300 if high else 55), np.log(650 if high else 240))
        )
        * 1e6
    )
    height = uniform(320, 660)
    seed_water = np.exp(uniform(np.log(0.0015), np.log(0.012)))
    diameter = uniform(53, 65) + np.tile([0, 1], pairs) * uniform(13, 28)
    cue = np.log(diameter) + r.normal(0, 0.17, len(diameter))
    # independent proxy for seed supply
    return np.c_[
        liquid,
        number,
        height,
        seed_water,
        diameter,
        cue,
        np.log(seed_water) + r.normal(0, 0.38, len(diameter)),
    ]


def sweep(x, dt=10, init=None):
    """Midpoint growth, integrating release heights uniformly over 200 m."""
    if not (dt > 0 and 150 % dt == 0 and 60 % dt == 0):
        raise ValueError("Time step must divide both sampling intervals")
    liquid, number, height, seed_water, diameter, *_ = x.T
    b = diam(liquid / number)
    if init is None:
        n = seed_water / mass(diameter)
        m = mass(diameter)
        z = np.zeros_like(m)
        factor = 1.0
    else:
        m, n, z, factor = init
    schedule = factor
    out = np.zeros_like(m)
    taken = out.copy()
    y = []
    s = []
    start = 0 if init is None else 600
    for t in range(start, 4200, dt):
        factor = schedule(t) if callable(schedule) else schedule
        if t <= 600 and t % 150 == 0:
            s.append(np.c_[m * n, n, z])
        if t == 600:
            if not ((z < height - 100).all()):
                raise ValueError("Export before issue")
        a = m + dt * 0.5 * factor * rate(diam(m), b, number) * mass(b)
        dz = dt * v(diam(a))
        dm = dt * factor * rate(diam(a), b, number) * mass(b)
        # uniform slab thickness 200 m. Integrate linear growth up to exit.
        lo = np.maximum(height - 100 - z, 0)
        hi = np.clip(height + 100 - z, 0, dz)
        span = np.maximum(0, hi - lo)
        mid = (hi + lo) * 0.5 / dz
        out += span * n * (m + dm * mid)
        taken += dm * n * (span * mid + np.clip(height + 100 - z - dz, 0, 200))
        previous = m
        m = m + dm
        z = z + dz
        if (t + dt) % 60 == 0 and t >= 600:
            y.append(out.copy())
        if init is None:
            residual = (
                out
                + n * m * np.clip(height + 100 - z, 0, 200)
                - taken
                - 200 * seed_water
            )
            if not (
                np.max(abs(residual) / seed_water / 200) < 1e-8
                and (dm >= 0).all()
            ):
                raise ValueError("Water budget or growth check failed")
        # stop following fully exported collectors
        m = np.where(z >= height + 100, previous, m)
    return np.array(s).transpose(1, 0, 2), np.array(y).T


def gen(seed, pairs, high=False):
    """Match the release size within pairs and vary collision efficiency."""
    r = np.random.default_rng(seed + 3100)
    a = cases(seed, pairs, high)
    # choose one of the original two sizes per group, independent of efficiency
    diameter = a[2 * np.arange(pairs) + r.integers(2, size=pairs), 4].repeat(2)
    a[:, 4] = diameter
    a[:, 5] = np.log(diameter) + r.normal(0, 0.17, len(diameter))
    e = np.tile([0.25, 1], pairs)
    return np.c_[a, e, np.log(e) + r.normal(0, 0.75, len(diameter))]


def scale(x, e):
    """Change collision frequency without changing a background drop's mass."""
    a = x.copy()
    a[:, :2] *= np.broadcast_to(e, len(a))[:, None]
    return a


def trajectories(a):
    """Return training histories and exports under both endpoint rules."""
    s, y = sweep(scale(a, a[:, 7]))
    water, number, z = s[:, -1].T
    reset = sweep(a, 10, (water / number, number, z, 1.0))[1]
    if not (np.allclose(reset[1::2], y[1::2])):
        raise ValueError("Fast arm changed after recovery")
    return s, y, reset


def jump_solver(library):
    """Declare the column solver ABI once, after compiling in scratch."""
    jump = ct.CDLL(str(library)).jump
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    jump.argtypes = (
        [ct.c_int, ct.c_uint64]
        + [ct.c_double] * 4
        + [ct.c_int]
        + [ptr] * 4
        + [ct.c_double] * 3
    )
    return jump


def stochastic(jump, x, seed, factor, change, reps=2048, depth=0.0):
    """Extend lookups on demand and restart that arm with the same stream."""
    s = np.zeros((len(x), 5, 3))
    y = np.zeros((len(x), 60))
    for i, (liquid, number, height, seed_water, diameter, *_) in enumerate(x):
        mb = liquid / number
        b = diam(mb)
        size = 256
        while True:
            d = diam(mass(diameter) + mb * np.arange(size))
            status = jump(
                reps,
                seed + i,
                seed_water,
                mass(diameter),
                mb,
                height,
                size,
                v(d),
                rate(d, b, number),
                s[i],
                y[i],
                factor,
                change,
                depth,
            )
            if status != -1:
                break
            size *= 2
            s[i] = 0
            y[i] = 0
        if status:
            raise ArithmeticError((status, i))
    if not (np.all(np.isfinite(y)) and np.diff(y, axis=1).min() > -1e-9):
        raise ValueError("Invalid cumulative export")
    return s[:, -1], y[:, -1]


DELAYS = np.arange(0, 61, 5)


def panel(jump, k):
    """Keep the same pre-issue path for every recovery time."""
    seed = 95000 + 10000 * k
    a = np.vstack([gen(65300 + 2 * k, 512), gen(65301 + 2 * k, 512, True)])
    state = np.empty((len(a), 3))
    target = np.empty((len(a), len(DELAYS)))
    state[1::2], fast = stochastic(jump, a[1::2], seed + 5000, 1.0, 600.0)
    target[1::2] = fast[:, None]
    for i, delay in enumerate(DELAYS):
        slow, target[::2, i] = stochastic(
            jump, scale(a[::2], 0.25), seed + 30000, 4.0, 600 + 60 * delay
        )
        if i:
            np.testing.assert_allclose(slow, state[::2], rtol=1e-12, atol=1e-12)
        else:
            state[::2] = slow
    return a, state, target


def gradual(jump, k, a, state, water):
    """Replace the clock switch by linear recovery over a 250 m fall."""
    issue, slow = stochastic(
        jump, scale(a[::2], 0.25), 125000 + 10000 * k, 4.0, 600.0, depth=250.0
    )
    np.testing.assert_allclose(issue, state[::2], rtol=1e-12, atol=1e-12)
    export = water[:, 0].copy()
    export[::2] = slow
    return export
