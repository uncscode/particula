"""Test a continuous Frumkin surface equation against dilute and high-coverage records."""

from functools import lru_cache
import numpy as np
from scipy.optimize import least_squares, brentq
from scipy.special import expit
from common import (
    INPUTS,
    buffer_points,
    fitted,
    T,
    AVOGADRO,
    R_WATER,
    A,
    model,
    read,
)
from chemistry import params, speciate
from common import M_WATER
from bulk_association import binary_osmoles

TARGET = {
    int(r["chain"]): (float(r["mean_mN_m"]), float(r["sd_mN_m"]))
    for r in read(INPUTS / "wet-surface.csv")
}
DGRID = np.arange(30.0, 121.0, 10.0)


@lru_cache
def basis(chain, profile, n):
    m = np.geomspace(1e-7, 3000.0, n)
    sp = speciate(m, 0.0, params(chain, profile))
    aw = -M_WATER * binary_osmoles(sp["effective_molality"], chain)
    return m, sp["free_activity"], aw


# Values below the lattice-gas critical value of four give a monotonic isotherm.
BETA = (-12.0, -8.0, -4.0, -2.0, -1.0, -0.5, 0.0, 1.0, 2.0, 3.0, 3.5, 3.9)


@lru_cache
def axis(beta):
    z = np.linspace(-60, 40, 5001)
    theta = expit(z)
    mu = z - beta * theta
    pressure = np.logaddexp(0.0, z) - 0.5 * beta * theta**2
    return mu, theta, pressure


def surface(activity, logk, b, beta):
    mu, t, p = axis(beta)
    x = logk + np.log(np.maximum(activity, 1e-280))
    return np.interp(x, mu, t), 72.8 - b * np.interp(x, mu, p)


@lru_cache
def buffer(chain, profile):
    obs = buffer_points(chain)
    selected = [
        r
        for r in obs
        if r.get("pre_CMC_for_calibration", r.get("below_reported_CMC")) == "True"
    ]
    c = np.array([float(r["c_M"]) for r in selected])
    sig = np.array([float(r["digitized_mN_m"]) for r in selected])
    act = speciate(c / 0.997, 0.075 / 0.997, params(chain, profile))["free_activity"]
    return act, sig


def fit_buffer(chain, profile, beta):
    act, sig = buffer(chain, profile)
    opt = least_squares(
        lambda z: surface(act, z[0], np.exp(z[1]), beta)[1] - sig,
        [4.0, 2.5],
        bounds=([-3, -2], [13, 6]),
        ftol=2e-10,
        xtol=2e-10,
    )
    return opt.x[0], np.exp(opt.x[1]), np.sqrt(np.mean(opt.fun**2))


def gt(m, theta, b, chain, q, d, area):
    # Surface excess (molecules/nm²) follows Gibbs adsorption for a binary
    # 1:1 surfactant using the monomer activity coordinate and n=2.
    sites = b * 0.001 * AVOGADRO / (2.0 * 8.314462618 * T) * 1e-18
    inventory = 1300 * q / model("AS", chain).salt_mw[0]
    d = np.atleast_1d(d)[:, None]
    surf = 6e27 * theta * sites * area / (d * AVOGADRO)
    w = R_WATER * m
    g = np.broadcast_to(np.cbrt(1.0 + inventory / w), surf.shape).copy()
    for _ in range(20):
        delta = (w * (g**3 - 1.0) + surf * g * g - inventory) / (
            3 * w * g * g + 2 * surf * g
        )
        g -= delta
        if np.max(abs(delta)) < 1e-9:
            break
    return g


def pure(chain, profile, logk, b, beta, q, case, n=1401):
    m, act, aw = basis(chain, profile, n)
    theta, sigma = surface(act, logk, b, beta)
    rh, d, curv, area = case
    g = gt(m, theta, b, chain, q, d, area)[0]
    h = aw + curv * A * sigma / (72.0 * d * g) - np.log(rh)
    roots = np.flatnonzero(
        (h[:-1] >= 0) & (h[1:] < 0) & (g[1:] >= 1.0) & (sigma[1:] > 0)
    )
    if not len(roots):
        return np.nan, np.nan
    i = roots[0]
    w = h[i] / (h[i] - h[i + 1])
    return sigma[i] + w * (sigma[i + 1] - sigma[i]), np.exp(
        np.log(m[i]) + w * np.log(m[i + 1] / m[i])
    )


def pure_ccn(chain, profile, logk, b, beta, q, n=1401):
    m, act, aw = basis(chain, profile, n)
    theta, sigma = surface(act, logk, b, beta)
    g = gt(m, theta, b, chain, q, DGRID, 1.0)
    h = aw + A * sigma / (72.0 * DGRID[:, None] * g)
    valid = (g >= 1.0) & (sigma > 0.0)
    j = np.argmax(np.where(valid, h, -np.inf), axis=1)
    peak = np.take_along_axis(h, j[:, None], axis=1)[:, 0]
    return np.mean(4 * (A / DGRID) ** 3 / (27 * peak**2))


def run(task):
    chain, profile, beta, case = task
    logk, b, rms = fit_buffer(chain, profile, beta)
    # Effective C7 inventory from the established C2/C7 fit. Infer the C8
    # inventory from its pure activation mean only, before inspecting mixtures.
    parent = next(
        r
        for r in fitted()
        if r["physics"] == "charge4_Gibbs"
        and r["family"] == "salt"
        and r["fold"] == "all"
        and r["org_fixed"] == "False"
    )
    if chain == 7:
        q = float(parent["q7"])
    else:
        objective = lambda x: pure_ccn(8, profile, logk, b, beta, x) - 0.15
        if objective(0.3) * objective(1.5) > 0:
            return []
        q = brentq(objective, 0.3, 1.5, xtol=1e-6)
    value, molal = pure(chain, profile, logk, b, beta, q, case)
    act, obs = buffer(chain, profile)
    # Fit phosphate curve plus a pure-particle tension anchor using a transparent
    # RMS scale for digitized points and the reported pure-particle spread.
    # Give each observation block equal total weight to avoid pseudo-replication.
    center, spread = TARGET[chain]

    def evaluate(z, details=False):
        lk, bb, qq = z[0], np.exp(z[1]), z[2] if chain == 8 else q
        tens, m = pure(chain, profile, lk, bb, beta, qq, case, 701)
        tension_shape = surface(act, lk, bb, beta)[1] - obs
        out = np.r_[
            tension_shape / (np.sqrt(len(obs)) * 1.5),
            ((tens - center) / spread if np.isfinite(tens) else 30.0),
        ]
        kap = pure_ccn(chain, profile, lk, bb, beta, qq, 701)
        if chain == 8:
            out = np.r_[out, (kap - 0.15) / 0.03]
        if details:
            return tens, m, np.sqrt(np.mean(tension_shape**2)), kap
        return out

    z0 = [logk, np.log(b)] + ([q] if chain == 8 else [])
    lo = [-3.0, -2.0] + ([0.3] if chain == 8 else [])
    hi = [13.0, 6.0] + ([1.5] if chain == 8 else [])
    opt = least_squares(
        evaluate, z0, bounds=(lo, hi), max_nfev=90, xtol=1e-7, ftol=1e-7
    )
    sig, m, shape, kap = evaluate(opt.x, True)
    out = []
    for label, lk, bb, qq, s, mm, rr, kk in [
        (
            "buffer_only",
            logk,
            b,
            q,
            value,
            molal,
            rms,
            pure_ccn(chain, profile, logk, b, beta, q),
        ),
        (
            "buffer_and_pure",
            opt.x[0],
            np.exp(opt.x[1]),
            opt.x[2] if chain == 8 else q,
            sig,
            m,
            shape,
            kap,
        ),
    ]:
        out.append(
            dict(
                calibration=label,
                chain=chain,
                profile=profile,
                beta=beta,
                rh=case[0],
                d=case[1],
                curvature=case[2],
                area=case[3],
                logk=lk,
                b=bb,
                q=qq,
                pure_sigma=s,
                pure_molality=mm,
                phosphate_rms_mN_m=rr,
                pure_kappa=kk,
                target_sigma=center,
                spread=spread,
            )
        )
    return out
