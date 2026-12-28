"""Closed parcels through cloud cycles with nitric acid, ammonia, aqueous sulfate and collisions. See core.h and drive.h."""

import ctypes as C
import os
from time import monotonic
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq

R = 8.31446261815324
MWA = 0.0289644
MWW = 0.01801528
LV = 2.5e6
VS, VN = 74.66e-6, 46.53e-6
KS, KN = 0.61 * VS, 0.67 * VN
D = C.POINTER(C.c_double)
TH = int(os.environ.get("THREADS", "1"))
_L = {}


def lib(k):
    if k not in _L:
        _L[k] = C.CDLL(f"{os.environ['LIBDIR']}/{k}.so")
    return _L[k]


def ptr(a):
    return a.ctypes.data_as(D)


def es(T):
    return 611.2 * np.exp(LV * MWW / R * (1 / 273.15 - 1 / T))


CONT = [(1000, 8, 1.6), (800, 34, 2.16), (0.72, 460, 2.2)]


def bins(modes, core=100, lo=35.0, hi=260.0, wing=14, shift=0.0):
    """dry diameter nm and number/cm3 per class; edges log-spaced between lo and hi, shift in class widths"""
    a = min(2 * r * s**-3.0 for _, r, s in modes)
    b = max(2 * r * s**3.4 for _, r, s in modes)
    u = np.log(hi / lo) / core
    m = np.exp(np.log(lo) + u * (np.arange(core + 1) + shift))
    e = np.r_[
        np.geomspace(min(a, lo / 2), m[0], wing + 1)[:-1],
        m,
        np.geomspace(m[-1], max(b, hi * 2), wing + 1)[1:],
    ]
    n = np.zeros(len(e) - 1)
    v = n * 0
    for N, r, s in modes:
        z = np.log(e / (2 * r)) / np.log(s)
        L = np.log(s)
        n += N * np.diff(ndtr(z))
        v += N * np.diff(ndtr(z - 3 * L)) * (2 * r) ** 3 * np.exp(4.5 * L * L)
    return np.cbrt(v / n), n


def case(
    d,
    n,
    hno3=0.0,
    nh3=0.0,
    so2=0.0,
    h2o2=0.0,
    o3=0.0,
    T=285.0,
    p=9e4,
    rh=0.9,
    aN=0.2,
    aA=0.1,
    aW=0.0,
    rtol=3e-4,
    dtmax=100.0,
    insol=0.5,
    sig=0.072,
    knots=((0, 0.0),),
    coag=0.0,
    eps=1e-3,
    dtc=2.0,
    dtd=20.0,
    every=6.0,
    a2s=2.0,
    state=None,
    ideal=False,
    sn=1.0,
    sa=1.0,
):
    """Initialize gases in ppb of dry air in addition to the particle state."""
    v = np.pi / 6 * (d * 1e-9) ** 3
    x = insol / (1 - insol) * 0.13214 / 2000 if insol else 0.0
    qv = rh * es(T) / (p - rh * es(T))
    rho = (p - rh * es(T)) / (R * T) * MWA
    if state is None:
        S = v / (VS + x)
        V = S * x
        nk = n * 1e6 / rho
        N = S * 0
        A = a2s * S
        s = S * KS
        dry = S * VS + V
        B = 2 * sig * MWW / 1000 / (R * T)
        f = (
            lambda w, i: w
            / (w + s[i])
            * np.exp(B / np.cbrt(0.75 / np.pi * (w + dry[i])))
            - rh
        )
        W = (
            np.array(
                [
                    brentq(
                        f,
                        1e-6 * dry[i],
                        s[i] * rh / (1 - rh),
                        args=(i,),
                        xtol=1e-32,
                    )
                    for i in range(len(S))
                ]
            )
            * 1000
            / MWW
        )
    else:
        nk, S, V, W, N, A = [np.array(z, float) for z in state]
    c = np.zeros(26)
    kg = 1 / MWA
    ql = nk @ W
    c[:] = [
        T,
        p,
        qv * kg + ql,
        hno3 * 1e-9 * kg + nk @ N,
        nh3 * 1e-9 * kg + nk @ A,
        ql,
        aN,
        aA,
        aW,
        sig,
        0.0 if ideal else 1.0,
        KS,
        KN,
        VS,
        VN,
        rtol,
        dtmax,
        R / MWA,
        0.0,
        rh,
        0.0,
        0.0,
        sn,
        sa,
        0.0,
        1.0,
    ]
    q = np.zeros(12)
    q[:10] = [
        so2 * 1e-9 * kg,
        h2o2 * 1e-9 * kg,
        o3 * 1e-9 * kg,
        float(so2 > 0),
        coag,
        eps,
        dtc,
        dtd,
        0,
        every,
    ]
    return dict(
        cfg=c,
        n=nk,
        S=S,
        V=V,
        y=np.column_stack([W, N, A]),
        x=q,
        knots=np.array(knots, float),
        d=np.asarray(d, float),
        ncm=np.asarray(n, float),
        rho0=rho,
    )


def check_inventory(case, r):
    """Check each reservoir per kg of dry air at every recorded time."""

    def total(name):
        return (r["n"] * r[name]).sum(axis=1)

    for species, gas, index in [("N", "gN", 3), ("A", "gA", 4)]:
        np.testing.assert_allclose(
            total(species) + r[gas], case["cfg"][index], rtol=1e-9, atol=1e-20
        )
    np.testing.assert_allclose(
        total("V"), case["n"] @ case["V"], rtol=1e-9, atol=1e-25
    )
    np.testing.assert_allclose(
        total("S"), case["n"] @ case["S"] + r["made"], rtol=1e-9, atol=1e-20
    )
    np.testing.assert_allclose(
        r["so2"] + r["made"], case["x"][0], rtol=1e-9, atol=1e-20
    )


def run(cases, times, threads=TH):
    m = len(cases)
    nk = max(len(c["knots"]) for c in cases)
    for c in cases:  # equal knot counts: repeat the last speed later
        k = c["knots"]
        if len(k) < nk:
            c["knots"] = np.vstack(
                [
                    k,
                    [
                        [k[-1, 0] + 1e7 * (i + 1), k[-1, 1]]
                        for i in range(nk - len(k))
                    ],
                ]
            )
    nb = len(cases[0]["n"])
    a = lambda k: np.array(np.stack([c[k] for c in cases]), float, order="C")
    cfg, kn, n, S, V, y, x = [
        a(k) for k in ("cfg", "knots", "n", "S", "V", "y", "x")
    ]
    t = np.array(
        np.stack([np.asarray(q, float) for q in times])
        if np.ndim(times[0])
        else np.broadcast_to(np.asarray(times, float), (m, len(times))),
        order="C",
    )
    no = t.shape[1]
    st = np.zeros((m, 10))
    st[:, 1] = 1e-4
    st[:, 2] = cfg[:, 1]
    hg = np.full((m, nb), 1e-3)
    g = np.full((m, no, 14), np.nan)
    c = np.full((m, no, nb, 6), np.nan)
    pr = np.zeros((m, 4))
    w0 = monotonic()
    f = lib("cpu")
    f.run_cpu.restype = None
    f.run_cpu(
        m,
        nb,
        nk,
        no,
        ptr(cfg),
        ptr(kn),
        ptr(n),
        ptr(S),
        ptr(V),
        ptr(y),
        ptr(x),
        ptr(st),
        ptr(hg),
        ptr(t),
        ptr(g),
        ptr(c),
        ptr(pr),
        threads,
    )
    wall = monotonic() - w0
    out = []
    for i, q in enumerate(cases):
        if pr[i, 2] != 1:
            raise RuntimeError(f"case {i} status {pr[i]} {st[i]}")
        r = {
            k: g[i, :, j]
            for j, k in enumerate(
                "t z T p rh gN gA liq vol hplus so2 h2o2 made smax".split()
            )
        }
        r["smax"] = (r["smax"] - 1) * 100
        r.update(
            {k: c[i, :, :, j] for j, k in enumerate("W N A S V n".split())}
        )
        r.update(
            cfg=q["cfg"], d=q["d"], rho0=q["rho0"], steps=st[i, 5], wall=wall
        )
        check_inventory(q, r)
        dry = r["S"] * VS + r["V"] + r["N"] * VN
        r["wet"] = np.cbrt(6 / np.pi * (r["W"] * MWW / 1000 + dry)) * 1e6
        r["dry"] = np.cbrt(6 / np.pi * dry) * 1e9
        r["core"] = np.cbrt(6 / np.pi * (r["S"] * VS + r["V"])) * 1e9
        out.append(r)
    return out


def drops(r, j=-1, cut=2.0, whole=False):
    """droplets/cm3 of starting air wider than cut (um); interpolated in the boundary class unless whole=True. Classes ordered by wet size."""
    o = np.argsort(r["wet"][j])
    w = r["wet"][j][o]
    n = r["n"][j][o] * r["rho0"] * 1e-6
    b = w > cut
    if not b.any():
        return 0.0
    i = int(np.argmax(b))
    tot = n[b].sum()
    if i > 0 and not whole:
        x = np.log(cut / w[i - 1]) / np.log(w[i] / w[i - 1])
        tot += (0.5 - x) * (n[i] if x > 0.5 else n[i - 1])
    return tot


def base(rh, T=285.0, p=9e4):
    """height (m) of saturation above a start at rh, dry adiabat"""
    qv = rh * es(T) / (p - rh * es(T))
    f = lambda z: (lambda TT, pp: qv / (1 + qv) * pp / es(TT) - 1)(
        T - 9.80665 * z / 1005,
        p * (1 - 9.80665 * z / 1005 / T) ** (1005 * MWA / R),
    )
    return brentq(f, 0, 4000)


def path(ws, depth, z0, top=0.0, rest=0.0, t0=0.0):
    """triangular cycles: up z0+depth and down again at each speed, 2 s turns. Returns knots, times at each top, times at each bottom."""
    k = [(0, 0.0)]
    t = t0
    tops = []
    bots = []
    if t0 > 0:
        k.append((t0, 0.0))
    for w in ws:
        L = (z0 + depth) / w
        k += [(t + 2, w), (t + L, w)]
        t += L
        tops.append(t + 1.0)
        k += [(t + 2, -top if top else -w)]  # turn over 2 s, symmetric
        k += [(t + 2 + L - 2, -w), (t + L + 2, 0.0)]
        t += L + 2 + rest
        bots.append(t)
        k.append((t, 0.0)) if rest > 0 else None
    kk = [k[0]]
    for a in k[1:]:
        if a and a[0] > kk[-1][0] + 1e-9:
            kk.append(a)
    return tuple(kk), tops, bots
