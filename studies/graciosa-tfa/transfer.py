"""Close the Graciosa water and acid budgets in the tank and sampling tube.

Volumes are in mL of original seawater per minute. Acid inventories use
the equivalent volume of source water at C ng/L until conversion to ppt.
"""

import json
from functools import lru_cache
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import particula as pa
import polars as pl
from scipy.integrate import solve_ivp
from scipy.special import ndtr

DATA = (
    Path(__file__).resolve().parents[2]
    / "website/public/study-data/graciosa-tfa"
)
R = 0.082057366
ppt_ng = 114.02 / (R * 298.15)
C = 306.0
S = 888 * 0.006 / 35 * 1e-3
s_sub = 105 / 9.9 * 2.16 * 0.006 / 35 * 1e-3


def table(name, source=False):
    """Read a named member without unpacking the public archives."""
    archive = "source-data.zip" if source else "figure-data.zip"
    with ZipFile(DATA / archive) as z, z.open(name) as f:
        if name.endswith(".json"):
            return json.load(f)
        return pl.read_csv(f, try_parse_dates=name != "ions.csv")


def H(pH, fac=1.0, M=0.6, KH=5800, pKa=0.54, ks=0.14):
    return KH * fac * 10 ** (-ks * M) * (1 + 10 ** (pH - pKa))


def frac(water, pH, fac=1.0, **kw):
    return 1 / (1 + R * 298 * H(pH, fac, **kw) * water * 1e-12)


def constants():
    t = 293.25
    k = pa.gas.get_thermal_conductivity(t)
    ps = pa.gas.get_buck_vapor_pressure(t)
    lv = 2.45e6
    dv = 2.5e-5
    rv = 461.5
    return 1 / (
        1000 * (rv * t / (dv * ps) + lv / (k * t) * (lv / (rv * t) - 1))
    )


def capacity(t, air):
    return (
        pa.gas.get_buck_vapor_pressure(t) * 0.01801528 / (8.314462618 * t) * air
    )  # g/min at saturation


# Salter et al. (2015), Eq. 9 and Table 2, temperature in degrees C.
co = np.array(
    [
        [-5.2168e5, 3.31725e7, -6.95275e8, 1.0684e10],
        [0, 7.374e5, -2.4803e7, 7.7373e8],
        [0, 1.4210e4, 1.4662e7, 1.7075e8],
    ]
)
m = np.array([0.095, 0.6, 1.5])
s = np.log([2.10, 1.72, 1.60])


def moment(t, k, lo, hi):
    n = co @ np.array([t**3, t**2, t, 1])

    def prob(x):
        return ndtr((np.log(x / m) - k * s * s) / s)

    return np.sum(n * m**k * np.exp(0.5 * k**2 * s * s) * (prob(hi) - prob(lo)))


def bins(d, n):
    logs = np.log10(d)
    edges = np.r_[
        1.5 * logs[0] - 0.5 * logs[1],
        (logs[1:] + logs[:-1]) / 2,
        1.5 * logs[-1] - 0.5 * logs[-2],
    ]
    return n * np.diff(edges)


def discretize(count=60, shape="trap", temp=20.0):
    data = table("spectrum.csv", True)
    d, n = data["d_um"].to_numpy(), data["dNdlog10"].to_numpy()
    num = bins(d, n)
    if shape == "trap":
        num[[0, -1]] *= 0.5
    v = num * np.pi * d**3 / 6
    # volume weights, normalizing submicron volume to paper. Coarse range = remainder.
    edges = np.geomspace(0.8, 10, count + 1)
    cv = np.array([moment(temp, 3, lo, hi) for lo, hi in zip(edges, edges[1:])])
    return np.r_[d, np.sqrt(edges[:-1] * edges[1:])], np.r_[
        s_sub * v / v.sum(), (S - s_sub) * cv / cv.sum()
    ]


def relay(
    d,
    q,
    delay,
    ph_r=2.0,
    ph_e=8.1,
    fac=1.0,
    rh=0.9,
    diff=1.0e-5,
    j=1800.0 - S,
    wreturn=1.0,
    wet=False,
):
    # perfect equilibrium in returning drops, finite-rate uptake from fixed G on exiting salt
    beta = R * 298 * H(ph_e, fac)
    br = R * 298 * H(ph_r, fac)
    r0 = d * 5e-7 * (2160 / 35) ** (1 / 3)
    w = 1.0 if wet else 1.1 * 35 / 2160 * rh / (1 - rh)
    lam = 3 * diff * (w + 35 / 2160) ** (1 / 3) / r0**2
    taken = -np.expm1(-lam * delay / (w * beta))
    A = 1 - taken
    B = taken * w * beta
    g = (j + q @ taken) / (3000 + j * br * wreturn + q @ B)
    aq = q * (A + B * g)
    ret = j * br * wreturn * g
    assert np.isclose(3000 * g + sum(aq) + ret, j + q.sum(), atol=1e-13)
    c = C * 1000 / (6000 * ppt_ng)
    return dict(
        gas_ppt=3000 * g * c,
        total_ppt=(3000 * g + aq.sum()) * c,
        small_ppt=aq[:36].sum() * c,
        coarse_ppt=aq[36:].sum() * c,
        absorbed_ppt=g * (q @ B) * c,
        eq_volume=aq.sum(),
        ratio=aq.sum() / S,
        diff_ppt=delay * (q @ lam) * g * c,
    )


def receiver(t):
    """Invert extraction probabilities for launch flow. Reject infeasible cases."""
    d0, q0 = discretize(240)
    ds = t["d"].to_numpy()
    q = np.bincount(
        np.digitize(d0, np.sqrt(ds[:-1] * ds[1:])),
        weights=q0,
        minlength=len(ds),
    )
    e = t["escape"].to_numpy()
    if np.min(e) <= 1e-13:
        return None
    j = q / e
    avail = capacity(293.25, 3.0) * t["rh"][0] - j @ (1 - t["w"].to_numpy())
    if avail < 0 or j.sum() > 1800:
        return None
    return j, avail


def connect(t, fit, donor, flow):
    j, avail = fit
    # Eq. for J_i mL seawater/min, concentration normalized to bulk
    loss = j @ t["loss"].to_numpy()
    sink = j @ t["uptake"].to_numpy()
    g = (loss + flow * donor[0]) / (3000 + sink + flow * donor[1])
    out = j * (t["exit_a"].to_numpy() + g * t["exit_b"].to_numpy())
    gas = 3000 * g
    c = C * 1000 / (6000 * ppt_ng)
    residual = (
        j.sum()
        + flow
        - (j.sum() - loss + sink * g)
        - flow * (1 - donor[0] + donor[1] * g)
        - gas
    )
    assert abs(residual) < 1e-10 * max(j.sum() + flow, 1.0)
    res = dict(
        gas=gas * c,
        aqueous=out.sum() * c,
        total=(gas + out.sum()) * c,
        j_mL_min=j.sum(),
        spare_mL_min=avail,
        donor_mL_min=flow,
        relative_sink=sink / 3000,
        pickup=g * j @ t["exit_b"].to_numpy() * c,
        all_pickup=sink * g * c,
        residual=residual,
    )
    return res, (j, gas, out)


def donor(d, rh, v, ph, fac=1.0, diff=1.0e-5, prec=1.0, alpha=None):
    # d dry um, initial height 1 mm, return or stick to lid, no sampling of donors.
    b = 35 / 2160
    r0 = d * 5e-7 / b ** (1 / 3)
    beta = R * 298 * H(ph, fac)
    k = constants()
    mu = pa.gas.get_dynamic_viscosity(293.25)

    def rhs(time, y):
        z, s, w, a, u = y
        r = r0 * np.cbrt(b + w)
        kn = 6.6e-8 / r
        den = (w * 1000 + b * 2160) / (w + b)
        tau = (
            2
            * den
            * r
            * r
            * (1 + kn * (1.257 + 0.4 * np.exp(-1.1 / kn)))
            / (9 * mu)
        )
        re = 2.4 * r * abs(s) / mu
        drag = 1 + 0.15 * re**0.687 if re >= 0.1 else 1
        kw = 3 * k * r / r0**3
        ka = 3 * diff * r / r0**3
        if alpha is not None:
            speed = np.sqrt(8 * 8.314462618 * 298 / (np.pi * 0.11402))
            ka *= pa.particles.get_vapor_transition_correction(
                3 * diff / (speed * r), float(alpha)
            )
        return [
            s,
            -9.80665 * (1 - 1.2 / den) - s * drag / tau,
            kw * (rh - w / (w + 1.1 * b)),
            ka * (1 - a) / (w * beta),
            ka * (1 - u / (w * beta)),
        ]

    def stop(time, y):
        return min(0.25 - y[0], y[0])

    stop.terminal = True
    sol = solve_ivp(
        rhs,
        (0.0, 30.0),
        [0.001, v, 1.0, 0.0, 0.0],
        method="Radau",
        events=stop,
        rtol=1.0e-6 * prec,
        atol=1.0e-11 * prec,
        max_step=0.02,
    )
    assert sol.success and sol.status == 1
    z, s, w, loss, sink = sol.y[:, -1]
    return dict(
        d=d,
        rh=rh,
        speed=v,
        ph=ph,
        fac=fac,
        diff=diff,
        time=sol.t[-1],
        lid=z > 0.1,
        evap=1 - w,
        loss=loss,
        sink=sink,
        prec=prec,
    )


@lru_cache(maxsize=None)
def library(rh, ph, fac, alpha):
    """Screen returning drops at three launch speeds for each dry diameter."""
    sizes = [10.0, 15.0, 20.0, 30.0, 40.0, 60.0, 80.0, 120.0, 160.0, 240.0]
    return pl.DataFrame(
        [
            donor(d, rh, v, ph, fac, alpha=alpha)
            for d, v in product(sizes, [0.5, 2.0, 5.0])
        ]
    )


def optimize(t, lib, fit, ph=2.0, fac=1.0):
    j, spare = fit
    # single-size donor family and a common alkaline aerosol. Both inventories committed.
    opts = []
    for r in lib.filter(
        (pl.col("rh") == t["rh"][0])
        & (pl.col("ph") == ph)
        & (pl.col("fac") == fac)
        & (~pl.col("lid"))
    ).iter_rows(named=True):
        flow = min(1800 - j.sum(), spare / r["evap"])
        z, st = connect(t, fit, (r["loss"], r["sink"]), flow)
        opts.append(
            (
                dict(
                    **z,
                    d=r["d"],
                    v=r["speed"],
                    ph=ph,
                    fac=fac,
                    evap=flow * r["evap"],
                    life=r["time"],
                ),
                st,
            )
        )
    return max(opts, key=lambda x: x[0]["total"])


tline = 1.5 * np.pi * (0.0111 / 2) ** 2 / 0.0001


def line(
    t,
    fit,
    rh,
    ph=2.0,
    fac=1.0,
    prec=1.0,
    diff=1e-5,
    seconds=tline,
    alpha=None,
    gradual=False,
):
    j, g, liq = fit
    q = j * t["escape"].to_numpy()
    ok = q > 1e-20
    q = q[ok]
    d = t["d"].to_numpy()[ok]
    a = liq[ok]
    w0 = (t["exit_w"].to_numpy() / np.maximum(1e-30, t["escape"].to_numpy()))[
        ok
    ]
    b = 35 / 2160
    r0 = d * 5e-7 / b ** (1 / 3)
    total = g + a.sum()
    beta = R * 298 * H(ph, fac)

    k = constants()
    Q = 6000.0

    def fun(tm, y):
        w, liquid = np.split(y, 2)
        if alpha is not None:
            w = np.exp(w)
        r = r0 * np.cbrt(w + b)
        gas = total - sum(liquid)
        corr = 1.0
        if alpha is not None:
            speed = np.sqrt(8 * 8.314462618 * 298 / (np.pi * 0.11402))
            corr = pa.particles.get_vapor_transition_correction(
                3 * diff / (speed * r), float(alpha)
            )
        capacity_ratio = beta
        if gradual:
            # Log capacity falls with water loss to its value at 90% RH.
            capacity_ratio = beta * np.exp(
                14.012 * (1 - np.minimum(1.0, (1.0 - w) / (1 - 9 * 1.1 * b)))
            )
        return np.r_[
            3
            * r
            * k
            / r0**3
            * (rh - w / (w + 1.1 * b))
            / (w if alpha is not None else 1.0),
            3
            * r
            * diff
            * corr
            / r0**3
            * (q * gas / Q - liquid / (capacity_ratio * w)),
        ]

    sol = solve_ivp(
        fun,
        [0, seconds],
        np.r_[np.log(w0) if alpha is not None else w0, a],
        first_step=1e-11 if alpha is not None else None,
        method="Radau",
        atol=np.r_[np.ones(len(q)) * 1e-10, np.ones(len(q)) * total * 1e-12]
        * prec,
        rtol=1e-7 * prec,
    )
    assert sol.success
    w, liquid = np.split(sol.y[:, -1], 2)
    if alpha is not None:
        w = np.exp(w)
    gas = total - liquid.sum()
    assert (
        np.all(w > 0)
        and np.all(sol.y[len(q) :] >= -1e-10)
        and np.min(total - np.sum(sol.y[len(q) :], axis=0)) >= -1e-12
    )
    ppt_per_flow = C * 1000 / (Q * ppt_ng)
    return dict(
        line_ppt=gas * ppt_per_flow,
        inlet_ppt=g * ppt_per_flow,
        all_ppt=total * ppt_per_flow,
        water_in_mL=w0 @ q,
        water_out_mL=w @ q,
        particle_ppt=liquid.sum() * ppt_per_flow,
        t_s=seconds,
        dmax=d.max(),
        volume_err=(total - liquid.sum() - gas),
    )
