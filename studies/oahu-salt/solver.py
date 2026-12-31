"""Connect the Particula atmosphere to the study CUDA solver."""

# %%
import ctypes as ct
import itertools
import os
import time

import numpy as np
import polars as pl
from reference import M, air, dp, dt, p0, pa, t0

lib = ct.CDLL(os.environ["LIB"])
ptr = ct.c_void_p
lib.run.argtypes = [ptr, ptr, ct.c_int, ptr, ptr, ct.c_int, ct.c_int, ct.c_int]


def atmosphere(toff=0.0, poff=0.0):
    """Tabulate air and heat transfer coefficients on a one-metre grid."""
    z = np.arange(1202)
    temperature = t0 + dt * z + toff
    pressure = p0 + dp * z + poff
    es, mu, k, latent_heat, diffusivity = air(temperature, pressure)
    rv = 8.31446261815324 / M
    resistance = (
        pa.dynamics.get_thermal_resistance_factor(
            diffusivity, latent_heat, es, k, temperature, M
        )
        / (rv * temperature)
        - 1
    )
    return np.ascontiguousarray(
        np.array(
            [
                mu,
                pressure / (287.05 * temperature),
                0.378 * es / (287.05 * temperature),
                diffusivity * es * 1.0e9 / (rv * temperature),
                resistance,
            ]
        ).T
    )


fields = (
    "d kin start sw w0 w1 top end step bias tilt cap "
    "scale drag smooth wet phase mode seed amp tau noise corr delay"
).split()
out = (
    "t z r v peak peak_t passed first_turn low_r low_t wat cond evap excess"
).split()
defaults = [
    12.2,
    1,
    10,
    1010,
    1,
    0.22,
    1021,
    10800,
    1,
    0,
    0,
    0.999,
    1,
    0,
    0,
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
]


def cases(**params):
    """Construct the Cartesian product in the CUDA argument layout."""
    np.testing.assert_(not set(params) - set(fields))
    names = list(params)
    df = np.array(
        list(itertools.product(*[np.atleast_1d(x) for x in params.values()])),
        dtype=float,
    )
    x = np.tile(defaults, (len(df), 1))
    for j, n in enumerate(names):
        x[:, fields.index(n)] = df[:, j]
    return x


def run(x, gpu=True, forcing=None, atm=None):
    """Advance one batch and check all radii and water volume changes."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    n = len(x)
    np.testing.assert_(
        (
            x.shape == (n, len(fields))
            and np.isfinite(x).all()
            and (x[:, 8] > 0).all()
        )
    )
    if atm is None:
        atm = atmosphere()
    if forcing is None:
        forcing = np.zeros((1, 1, 2), np.float32)
    f = np.ascontiguousarray(forcing, dtype=np.float32)
    np.testing.assert_(
        f.shape[2] == 2 and x[:, 18].min() >= 0 and x[:, 18].max() < len(f)
    )
    np.testing.assert_(
        (
            atm.shape == (1202, 5)
            and atm.dtype == np.float64
            and atm.flags.c_contiguous
        )
    )
    y = np.empty((n, len(out)))
    t = time.monotonic()
    status = lib.run(
        x.ctypes.data,
        y.ctypes.data,
        n,
        atm.ctypes.data,
        f.ctypes.data,
        f.shape[1],
        len(f),
        gpu,
    )
    if status:
        raise RuntimeError(f"CUDA status {status}")
    elapsed = time.monotonic() - t
    np.testing.assert_(
        (
            np.isfinite(y).all()
            and (y[:, 2] >= x[:, 0]).all()
            and (y[:, 3] > 0).all()
        )
    )
    np.testing.assert_(
        (
            np.max(
                abs(y[:, 10] - y[:, 11] + y[:, 12])
                / np.maximum(1, y[:, 11] + y[:, 12])
            )
            < 1e-7
        )
    )
    return pl.DataFrame(
        np.column_stack((x, y)), schema=fields + out, orient="row"
    ), elapsed
