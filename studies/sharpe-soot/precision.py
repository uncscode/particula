"""Shared optical parameters and number corrections for the phase tests."""

import numpy as np
from rival import CORE, D
from witnesses import powers

INDEX = ["core_n", "core_k", "host_n", "host_k"]
XT = ["total_abs", "total_sca", "bare_abs", "bare_sca"]
LIMITS = [(1.2, 2.6), (0.10, 1.50), (1.25, 1.8), (0.005, 0.3)]


def evaluate(wave, z):
    """Compute cross sections including possible number scale errors."""
    z = np.asarray(z)
    p = z[..., :-4].reshape(*z.shape[:-1], len(wave), 4)
    c, k, h, loss = np.moveaxis(p, -1, 0)
    x, y, coated, bare = np.moveaxis(z[..., -4:], -1, 0)[..., None]
    v = powers(wave, c + 1j * k, h + 1j * loss, CORE + 10 * x, D + 10 * y)
    v[..., :2] *= 1 + coated[..., None]
    v[..., 2:4] *= 1 + bare[..., None]
    return v
