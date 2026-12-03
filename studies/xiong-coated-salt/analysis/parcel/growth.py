"""Closed-water warm parcel scenarios comparing surface and bulk activation pathways."""

from functools import lru_cache
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from common import R_WATER, A, ROWS

# Local, near-saturation linearization at 298.15 K and 1000 hPa. Altitude and
# supersaturation are scenario variables; no parcel observations are in the archive.
T0 = 298.15
P0 = 100000.0
ES = 3168.0
LV = 2.442e6
CP = 1005.0
RV = 461.5
RD = 287.05
GRAV = 9.81
DV = 2.55e-5
KA = 0.0261
AIR = (P0 - ES) / (RD * T0)
QVS = 0.622 * ES / (P0 - ES)
ALPHA = GRAV * (LV / (CP * RV * T0**2) - 1 / (RD * T0))
GAMMA = 1 / QVS + LV**2 / (CP * RV * T0**2)
G = 1 / (
    R_WATER * RV * T0 / (ES * DV) + R_WATER * LV / (KA * T0) * (LV / (RV * T0) - 1)
)
S0 = -0.005


@lru_cache(maxsize=192)
def material(label, chain, host, v, bins, nodes, diam_override=None):
    # Active sizes are truncated at 24 and 360 nm; concentrations refer to the
    # retained size interval. Log-space cell midpoints and exact CDF bin counts.
    edges = np.geomspace(24.0, 360.0, bins + 1)
    dd = np.sqrt(edges[1:] * edges[:-1])
    if diam_override is not None:
        dd = np.asarray(diam_override)
    gg = np.geomspace(1.002, 3500.0, nodes)
    row = dict(host=host, chain=chain, v=v, sizes=dd)
    if label.startswith("size_kappa="):
        # Interpolate the four scenario values in log diameter and hold endpoints outside.
        knots, values = label.removeprefix("size_kappa=").split("|")
        k = np.interp(
            np.log(dd),
            np.log(np.fromstring(knots, sep=",")),
            np.fromstring(values, sep=","),
        )[:, None]
        h = -np.log1p(k / (gg[None, :] ** 3 - 1)) + A / (dd[:, None] * gg[None, :])
    elif label == "empirical" or label.startswith("fixed_kappa="):
        k = (
            float(label.partition("=")[2])
            if label.startswith("fixed_kappa=")
            else next(
                r["obs"]
                for r in ROWS
                if r["chain"] == chain and r["host"] == host and r["v"] == v
            )
        )
        h = -np.log1p(k / (gg[None, :] ** 3 - 1)) + A / (dd[:, None] * gg[None, :])
    else:
        raise ValueError("Expected a fixed or size-dependent kappa profile.")
    # Interpolation in log wet/dry ratio. Coefficients stored by segment and dry bin.
    eq = np.expm1(h)
    lg = np.log(gg)
    pc = PchipInterpolator(lg, eq, axis=1)
    dx = lg[1] - lg[0]
    slopes = pc.c
    crit = eq.argmax(axis=1)
    imax = float(lg[-1])

    def evaluate(x):
        # x is square wet radius in micrometre^2; a fixed dry radius is the lower bound.
        z = np.clip(
            0.5 * np.log(np.maximum(x, 1e-16) / (dd * 0.0005) ** 2), lg[0], imax - 1e-9
        )
        ix = np.minimum(((z - lg[0]) / dx).astype(int), len(lg) - 2)
        off = z - lg[ix]
        c = slopes[:, ix, np.arange(len(dd))]
        s = ((c[0] * off + c[1]) * off + c[2]) * off + c[3]
        deriv = (3 * c[0] * off**2 + 2 * c[1] * off + c[2]) / (2 * np.maximum(x, 1e-16))
        return s, deriv

    # Largest ascending stable branch under humidification. Record its multiplicity.
    roots = []
    multi = 0
    for i, d in enumerate(dd):
        hits = np.flatnonzero((eq[i, :-1] < S0) & (eq[i, 1:] >= S0))
        if not len(hits):
            raise ValueError(("outside initial haze path", label, chain, host, v, d))
        multi += int(len(hits) > 1)
        j = hits[-1]

        def scalar(pos):
            off = pos - lg[j]
            a, b, c, e = slopes[:, j, i]
            return ((a * off + b) * off + c) * off + e - S0

        lo = brentq(scalar, lg[j], lg[j + 1])
        roots.append((d * 0.0005 * np.exp(lo)) ** 2)
    return (
        edges,
        dd,
        evaluate,
        np.array(roots),
        (dd * 0.0005 * gg[crit]) ** 2,
        eq[np.arange(bins), crit],
        multi,
    )


def continuous_fraction(dd, edges, median, width, dist):
    # Interpolate the signed distance to the barrier between neighboring dry
    # diameters and integrate each active size interval against the same CDF.
    z = np.log(np.r_[edges[0], dd, edges[-1]])
    signs = np.r_[dist[0], dist, dist[-1]]
    trunc = ndtr((z[-1] - np.log(median)) / np.log(width)) - ndtr(
        (z[0] - np.log(median)) / np.log(width)
    )
    area = 0.0
    for lo, hi, vl, vh in zip(z[:-1], z[1:], signs[:-1], signs[1:]):
        if max(vl, vh) <= 0:
            continue
        if min(vl, vh) < 0:
            mid = lo - vl * (hi - lo) / (vh - vl)
            if vl < 0:
                lo = mid
            else:
                hi = mid
        area += ndtr((hi - np.log(median)) / np.log(width)) - ndtr(
            (lo - np.log(median)) / np.log(width)
        )
    return area / trunc


def box(job, history=False, profile_heights=None, step_scale=1.0):
    label, chain, host, v, nconc, median, width, w, height, bins, nodes = job
    edges, dd, eq, x0, xc, sc, multi = material(label, chain, host, v, bins, nodes)
    weights = np.diff(ndtr(np.log(edges / median) / np.log(width)))
    weights /= weights.sum()
    number = nconc * 1e6 * weights
    mass = 4 * np.pi / 3 * R_WATER * number / AIR * 1.0e-18
    source = ALPHA * w
    growth = 2.0e12 * G
    base = np.dot(mass, x0**1.5)
    factor = GAMMA * mass

    def liquid(x):
        return np.dot(mass, np.maximum(x, 0.0) ** 1.5) - base

    def ss(t, x):
        return S0 + source * t - GAMMA * liquid(x)

    def f(t, x):
        return growth * (ss(t, x) - eq(x)[0])

    def jac(t, x):
        del_s = -1.5 * factor * np.sqrt(np.maximum(x, 0.0))
        mat = np.broadcast_to(del_s, (bins, bins)).copy()
        mat.flat[:: bins + 1] -= eq(x)[1]
        return growth * mat

    t_end = height / w
    sol = solve_ivp(
        f,
        (0, t_end),
        x0,
        method="BDF",
        jac=jac,
        dense_output=profile_heights is not None,
        rtol=2.0e-6,
        atol=1.0e-10,
        max_step=step_scale * min(3.0, t_end / 60),
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    s = np.array([ss(t, x) for t, x in zip(sol.t, sol.y.T)])
    apex = s.argmax()
    ever = (sol.y > xc[:, None]).any(axis=1)
    peak_test = sc < s[apex]
    if profile_heights is not None:
        times = np.asarray(profile_heights) / w
        square_radius = sol.sol(times)
        assert square_radius.min() > 0
        return (
            weights,
            np.sqrt(square_radius),
            np.sqrt(xc),
            np.array([ss(t, x) for t, x in zip(times, square_radius.T)]),
        )
    if history:
        return sol.t, s, dd, sol.y.max(axis=1) / xc
    return dict(
        model=label,
        chain=chain,
        host=host,
        organic_fraction=v,
        number_cm3=nconc,
        median_nm=median,
        geometric_sd=width,
        updraft_m_s=w,
        height_m=height,
        bins=bins,
        nodes=nodes,
        peak_ss_pct=100 * s[apex],
        apex_m=w * sol.t[apex],
        activated_fraction=np.dot(weights, ever),
        interpolated_fraction=continuous_fraction(
            dd, edges, median, width, np.log(sol.y.max(axis=1) / xc)
        ),
        interpolated_peak_test=continuous_fraction(
            dd, edges, median, width, s[apex] - sc
        ),
        predicted_from_peak_ss=np.dot(weights, peak_test),
        liquid_g_kg=1000 * liquid(sol.y[:, -1]),
        droplets_over_1um_fraction=np.dot(weights, sol.y[:, -1] > 0.5**2),
        unstable_initial_bins=multi,
        final_ss_pct=s[-1] * 100,
        solver_steps=len(sol.t),
        saved_min_square_radius=np.min(sol.y),
        apex_at_end=apex == len(s) - 1,
    )
