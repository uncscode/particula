"""Binary and two-salt native activity interpolation for repeated equilibrium curves."""

from functools import lru_cache
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
from common import model, masses_from_molality, log_aw, M_WATER, HERE, timed

# Natural log molalities. All declared activation configurations lie inside this
# domain except the intentional zero host axis, which uses an exact binary slice.
GRID = np.linspace(-19.0, 6.1, 251)
LEVELS = np.exp(GRID)
STEP = GRID[1] - GRID[0]


def make():
    tables = {}
    for host in ["AS", "NaCl"]:
        for chain in [2, 7, 8]:
            t, s = np.meshgrid(LEVELS, LEVELS, indexing="ij")
            a = np.empty_like(t)
            for j in range(0, len(t), 10):
                a[j : j + 10] = log_aw(
                    model(host, chain),
                    masses_from_molality(host, chain, t[j : j + 10], s[j : j + 10]),
                )
            nu = 3 if host == "AS" else 2
            tables[f"{host}_{chain}"] = spline_filter(
                -a / (M_WATER * (2 * t + nu * s)), mode="nearest"
            )
            pure = log_aw(
                model(host, chain), masses_from_molality(host, chain, LEVELS, 0)
            )
            tables[f"binary_{chain}"] = spline_filter(
                (-pure / (M_WATER * 2 * LEVELS))[:, None], mode="nearest"
            )[:, 0]
    np.savez_compressed(HERE / "native_activity.npz", **tables)


@lru_cache
def table(key):
    with np.load(HERE / "native_activity.npz") as f:
        return f[key]


def coords(m):
    return (np.log(np.maximum(m, LEVELS[0])) - GRID[0]) / STEP


def binary(chain, t):
    x = np.asarray(t, dtype=float)
    coord = np.array([coords(x).ravel()])
    val = map_coordinates(
        table(f"binary_{chain}"), coord, order=3, mode="nearest", prefilter=False
    )
    return -M_WATER * 2 * x * val.reshape(x.shape)


def mixed(host, chain, t, s):
    t, s = np.broadcast_arrays(t, s)
    if not np.any(s):
        return binary(chain, t)
    x = np.stack([coords(t).ravel(), coords(s).ravel()])
    v = map_coordinates(
        table(f"{host}_{chain}"), x, order=3, mode="nearest", prefilter=False
    ).reshape(t.shape)
    return -M_WATER * (2 * t + (3 if host == "AS" else 2) * s) * v


if __name__ == "__main__":
    with timed("activity tables"):
        make()
