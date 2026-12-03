"""Mass-conserving bulk and surface partitioning on a molal water basis."""

import json
from functools import lru_cache
from zipfile import ZipFile
from common import ARCHIVE
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from common import buffer_points, T, AVOGADRO

from bulk_association import speciate, mu_excess

# Separate binary section at zero added sodium. A regular log grid resolves the
# onset of association without building new thermodynamic parameters for each salt.
LOG_MIN, LOG_MAX = -18.0, 6.2


@lru_cache
def params(chain, profile):
    with ZipFile(ARCHIVE) as archive:
        choices = json.loads(archive.read("association.json"))
    return dict(choices[profile][str(chain)], chain=chain)


@lru_cache(maxsize=32)
def fraction_table(chain, profile, res):
    axis = np.exp(np.linspace(LOG_MIN, LOG_MAX, res))
    t, h = np.meshgrid(axis, axis, indexing="ij")
    par = params(chain, profile)
    if res > 401:
        raise ValueError("Unexpected refinement")
    table = np.column_stack(
        [
            speciate(axis, 0.0, par)["associated_fraction"],
            speciate(t, h, par)["associated_fraction"],
        ]
    )
    return table, axis


def phase(m, na, chain, assoc, profile="central", resolution=193, direct=False):
    if chain == 2:
        return np.zeros_like(m), m, m
    if assoc:
        par = params(chain, profile)
        if direct:
            state = speciate(m, na, par)
            return (
                state["associated_fraction"],
                state["effective_molality"],
                state["free_activity"],
            )
        tab, axis = fraction_table(chain, profile, resolution)
        t, h = np.broadcast_arrays(m, na)

        def coordinate(x):
            return np.maximum(
                0.0,
                (np.log(np.maximum(x, axis[0])) - LOG_MIN)
                * (resolution - 1)
                / (LOG_MAX - LOG_MIN),
            )

        x = coordinate(t)
        if np.any(h > 0):
            y = np.where(h == 0, 0.0, 1.0 + coordinate(h))
            f = map_coordinates(
                tab, np.stack([x.flatten(), y.flatten()]), order=1, mode="nearest"
            ).reshape(t.shape)
        else:
            f = np.interp(x, np.arange(len(axis)), tab[:, 0])
        f = np.clip(f, 0.0, 1.0)
        eff = m * (1.0 - 0.5 * (par["n"] + par["q"] - 1) / par["n"] * f)
    else:
        f = np.zeros_like(m)
        eff = m
    return f, eff, m * (1.0 - f) * np.exp(mu_excess(eff, chain))


def binding_activity(
    m, na, chain, assoc, profile, resolution, direct, law, host=None, host_m=0.0
):
    f, eff, a = phase(m, na, chain, assoc, profile, resolution, direct)
    return f, eff, a


@lru_cache
def interface(chain, assoc, law, profile="central", sodium_buffer=0.075):
    table = buffer_points(chain)
    rows = [
        r
        for r in table
        if r.get("pre_CMC_for_calibration", r.get("below_reported_CMC")) == "True"
    ]
    conc = np.array([float(r["c_M"]) for r in rows])
    tension = np.array([float(r["digitized_mN_m"]) for r in rows])
    mon = binding_activity(
        conc / 0.997, sodium_buffer / 0.997, chain, assoc, profile, 193, True, law
    )[2]

    def curve(x):
        K = x[0]
        b = 35.5 if law == "linear" else x[1]
        if law == "linear":
            return 72.0 - b * K * mon / (1 + K * mon)
        return 72.8 - b * np.log1p(K * mon)

    x0 = [20.0] if law == "linear" else [80.0, 10.0]
    opt = least_squares(lambda x: curve(x) - tension, x0, bounds=(1e-7, np.inf))
    k = opt.x[0]
    b = 35.5 if law == "linear" else opt.x[1]
    # Nominal retention matches a 1 nm² linear boundary. For Gibbs n=2.
    area = (
        1.0
        if law == "linear"
        else (1 if law.startswith("pair") else 2)
        * 8.314462618
        * T
        / (AVOGADRO * b * 0.001)
        * 1e18
    )
    cmc = 0.300 if chain == 7 else 0.143
    xcap = binding_activity(
        np.array([cmc / 0.997]),
        sodium_buffer / 0.997,
        chain,
        assoc,
        profile,
        193,
        True,
        law,
    )[2][0]
    return k, b, area, xcap, np.mean(opt.fun**2) ** 0.5


def partition(
    total,
    host_sodium,
    capacity,
    chain,
    assoc,
    law,
    *,
    profile="central",
    sodium_buffer=0.075,
    transfer=1.0,
    footprint=1.0,
    resolution=193,
    direct=False,
    host=None,
    host_m=0.0,
    cap_on=True,
):
    if law == "none" or chain == 2:
        f, eff, _ = phase(total, host_sodium, chain, assoc, profile, resolution, direct)
        return (
            total,
            f,
            eff,
            np.full_like(total, 72.0),
            np.zeros_like(total),
            np.zeros_like(total),
        )
    k, b, area, cap_activ, _ = interface(chain, assoc, law, profile, sodium_buffer)
    capacity = capacity / (area * footprint)
    k = k * transfer

    def state(x):
        f, eff, a = binding_activity(
            x, host_sodium, chain, assoc, profile, resolution, direct, law, host, host_m
        )
        binding = k * (np.minimum(a, cap_activ) if cap_on else a)
        theta = binding / (1.0 + binding)
        return x + capacity * theta - total, theta, f, eff

    # Bracket each independently, maintaining exact analytical total inventory.
    # First interpolate the root after bisection to avoid noisy finite differences.
    lo = np.zeros_like(total)
    hi = total.copy()
    for _ in range(21):
        mid = 0.5 * (lo + hi)
        pos = state(mid)[0] > 0
        hi = np.where(pos, mid, hi)
        lo = np.where(pos, lo, mid)
    yl = state(lo)[0]
    yr = state(hi)[0]
    root = lo - yl * (hi - lo) / np.maximum(yr - yl, 1e-25)
    error, theta, f, eff = state(root)
    tension = 72.0 - b * theta if law == "linear" else 72.8 + b * np.log1p(-theta)
    return root, f, eff, tension, capacity * theta, error
