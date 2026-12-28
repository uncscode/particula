"""Dry diameters in nm, counts in cm^-3 and parcel growth in SI units."""

import csv
import time
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np
import polars as pl
from particula.dynamics import parcel as p
from particula.particles import get_kappa_kohler_critical_dry_diameter as cutoff
from scipy.integrate import solve_ivp
from scipy.special import expit, ndtr

P = Path.cwd()
modes = ["arctic", "marine", "rural", "polluted"]
small = np.array(
    [[80, 17.4, 1.43], [265, 21, 1.45], [1010, 23.7, 1.71], [4900, 33, 1.55]]
)
base = np.array(
    [
        [74.5, 48, 1.68, 0.60],
        [165, 82.5, 1.50, 0.9],
        [451, 89.8, 1.58, 0.7],
        [1200, 93.5, 1.55, 0.6],
    ]
)
lo = np.array(
    [
        [36.5, 35, 1.5, 0.3],
        [60, 70, 1.4, 0.45],
        [215, 75, 1.4, 0.25],
        [730, 75, 1.5, 0.2],
    ]
)
hi = np.array(
    [
        [150, 65, 1.85, 1],
        [250, 100, 1.6, 1],
        [690, 105, 1.75, 1],
        [1600, 105, 1.62, 1],
    ]
)


T = 288.15
pres = 95000.0


def grid(i, x=None, b=96):
    """Integrate two dry lognormal modes from Tables 1–2 of Partridge et al."""
    n, r, s, f = base[i] if x is None else x
    if isinstance(b, tuple):
        size, low, high, outer, shift = b
        mid = np.geomspace(low, high, size + 1) * np.exp(
            shift * np.log(high / low) / size
        )
        edges = np.r_[
            np.geomspace(6, mid[0], outer + 1)[:-1],
            mid,
            np.geomspace(mid[-1], 2200, outer + 1)[1:],
        ]
    else:
        edges = np.geomspace(6, 2200, b + 1)
    d = np.sqrt(edges[:-1] * edges[1:])

    def mass(a, m, w):
        q = np.diff(ndtr(np.log(edges / (2 * m)) / np.log(w)))
        return a * q / q.sum()

    N = mass(n, r, s) + mass(*small[i])
    if isinstance(b, tuple):

        def moment(a, m, w):
            v = np.log(w)
            y = np.log(edges / (2 * m)) / v
            return (
                a
                * (2 * m) ** 3
                * np.exp(4.5 * v * v)
                * np.diff(ndtr(y - 3 * v))
                / (ndtr(y[-1]) - ndtr(y[0]))
            )

        V = moment(n, r, s) + moment(*small[i])
        good = N > 1e-9
        d[good] = np.cbrt(V[good] / N[good])
    assert abs(N.sum() - n - small[i, 0]) < 1e-8 and N.min() >= 0
    return d, N, 0.6 * f


def state(d, N, k, rh=0.9999):
    """Convert nm and cm⁻³ to radii in metres and counts per cubic metre."""
    e = rh * p._saturation_pressure(T)
    q = e * p.RD / p.RV / (pres - e)
    return p.ParcelInitialState(
        d * 0.5e-9,
        N * 1e6,
        float(np.mean(k)),
        pres,
        T,
        q,
        pres / ((p.RD + p.RV * q) * T),
    )


def parcel(d, N, k, w=0.3, device="cpu", dz=0.5, z=100, rh=0.9999, tol=1e-5):
    """Integrate water growth and check water conservation through expansion."""
    start = time.monotonic()
    a = state(d, N, k, rh)
    if np.ndim(k):
        assert device == "cpu"
        a = replace(a, kappa=k)
        u = a.dry_radius
        l = u.copy()
        h = np.cbrt(1 + k * rh / (1 - rh)) * u
        for _ in range(56):
            r = (l + h) / 2
            low = p._equilibrium(r, u, T, k) < rh
            l, h = np.where(low, r, l), np.where(low, h, r)
        assert abs(p._equilibrium(r, u, T, k) - rh).max() < 1e-10
        path = p._cpu_reference(
            a, r, np.linspace(0, z / w, round(z / dz) + 1), w, True
        )
    else:
        path = p.run_parcel(
            a,
            updraft=w,
            timestep=dz / w,
            steps=round(z / dz),
            device=device,
            adaptive=None if device == "cpu" else p.ParcelROS3(rtol=tol),
        )
    liq = (path.wet_radius**3 - a.dry_radius**3) @ (
        p.WATER_FACTOR * a.number / a.dry_air_mass
    )
    err = abs(liq + path.vapor - (liq[0] + path.vapor[0])).max()
    wet = path.wet_radius * 2e6
    assert (
        np.isfinite(wet).all()
        and (wet >= d * 1e-3).all()
        and err < 1e-7
        and path.vapor.min() > 0
    )
    D = wet[-1]
    v = path.volume[-1]
    assert abs(path.volume[0] - 1) < 1e-9
    n = N / v
    y = (D * 1e3 / d) ** 3 - 1
    crit = 3 * k * (y + 1) / (y * (y + k)) < 4 * p.SIGMA / (
        p.RV * p.RHO_W * path.temperature[-1] * D * 1e-6
    )
    keep = D > 2
    lg = np.log(np.linspace(2, 40, 381))
    pdf = np.exp(-0.5 * ((lg[:, None] - np.log(D[keep])) / 0.04) ** 2) @ n[keep]
    row = dict(
        nd=n[keep].sum(),
        crit=n[crit].sum(),
        mode_um=np.exp(lg[pdf.argmax()]),
        peak_pct=path.supersaturation.max() * 100,
        volume=v,
        water_err=err,
        seconds=time.monotonic() - start,
    )
    return row, path


def history(
    i,
    u,
    f,
    b=128,
    bias=0.0,
    scale=1.0,
    kbg=0.18,
    kn=0.67,
    centre=145.0,
    mix=0.0,
):
    d, n, _ = grid(i, b=b)
    vol = np.pi / 6 * (d * 1e-9) ** 3 * n * 1e6
    pool = 0.32 * vol.sum() * scale
    cloud = 0.40 * (1 - u)
    captured = u + cloud
    retained = f * captured
    s = (u - cloud) / captured
    # balance size gradient around matched dry spectrum's volume mean
    h = 1 / (1 + (d / centre) ** 6)
    h = h - h @ vol / vol.sum()
    h = h / max(abs(h))
    # preferential allocation, fractional weighting chosen to ensure nonnegative stocks
    gradient = np.clip(0.90 * s + bias, -0.96, 0.96)
    frac = pool * retained / vol.sum() * (1 + gradient * h)
    if mix > 0:
        d = np.repeat(d, 2)
        n = np.repeat(n / 2, 2)
        vol = np.repeat(vol / 2, 2)
        frac = np.repeat(frac, 2) * np.tile([1 - mix, 1 + mix], len(frac))
    assert frac.min() >= 0 and frac.max() < 1
    mass = vol * frac * 1720 * 1e9  # ug NH4NO3 per m3
    salt = pool * 1720 * 1e9
    gas = salt * (1 - captured) + salt * captured * (1 - f)
    assert abs(mass.sum() + gas - salt) < 1.0e-10 and gas >= -1e-12
    k = kbg + (kn - kbg) * frac
    bulk = kbg + (kn - kbg) * retained * pool / vol.sum()
    assert abs(k @ vol / vol.sum() - bulk) < 1e-12
    return d, n, k, bulk, mass, gas, gradient


def equilibrium(d, n, k, ss):
    # native full kappa-Kohler dry diameter inversion at imposed percent s
    A = 4 * p.SIGMA / (p.RV * p.RHO_W * T)
    return [n[d >= cutoff(k, 1 + s / 100, A) * 1e9].sum() for s in ss]


U = np.linspace(0, 1, 13)
R = np.linspace(0.08, 0.4, 9)
G = [-0.36, 0, 0.36]


def design():
    return [(u, r, g) for u in U for r in R for g in G]


def focus(b=160, w=1.0, shift=0.0):
    lo, hi = (80, 150) if w >= 0.7 else (130, 230)
    return (b, lo, hi, round(0.25 * b), shift)


def diagnostics(d, n, k, path):
    wet = path.wet_radius * 2e6
    return dict(
        n3=n[wet[-1] > 3].sum() / path.volume[-1],
        n5=n[wet[-1] > 5].sum() / path.volume[-1],
        n50=n[wet[len(wet) // 2] > 2].sum() / path.volume[len(wet) // 2],
        liquid_gkg=path.liquid[-1] * 1000,
    )


def save(file, row):
    exists = file.exists()
    with file.open("a") as out:
        wr = csv.DictWriter(out, fieldnames=list(row))
        if not exists:
            wr.writeheader()
        wr.writerow(row)


def case(u, r, g, b, w, shift=0, solver="native", mix=0.0, kbg=0.18):
    f = r / (0.4 + 0.6 * max(0, u))
    d, n, k, bulk, mass, gas, a = history(
        3, max(0, u), f, focus(b, w, shift), bias=g, mix=mix, kbg=kbg
    )
    if u < 0:
        k = bulk
    # counter quadrature only, on a fixed fine grid
    dd, nn, kk, bb, mm, gg, aa = history(
        3, max(0, u), f, 8192, bias=g, mix=mix, kbg=kbg
    )
    if u < 0:
        kk = bb
    low, extra, high = equilibrium(dd, nn, kk, [0.1, 0.16, 0.2])
    share = (
        np.sum(mm[dd < 145]) / mm.sum()
        if u >= 0
        else np.sum((nn * dd**3)[dd < 145]) / np.sum(nn * dd**3)
    )
    if solver == "native":
        t, path = parcel(d, n, k, w=w, dz=0.25 if shift else 0.5)
        diag = diagnostics(d, n, k, path)
    else:
        t, diag = independent(d, n, k, w, solver)
    return dict(
        u=u,
        r=r,
        bias=g,
        b=b,
        w=w,
        shift=shift,
        solver=solver,
        mix=mix,
        kbg=kbg,
        f=f if u >= 0 else -1,
        gradient=a if u >= 0 else 0,
        nitrate=mass.sum() * 62 / 80,
        residual=gas * 62 / 80,
        share=share,
        ccn10=low,
        ccn16=extra,
        ccn20=high,
        **t,
        **diag,
    )


def independent(d, n, k, w, solver="bdf"):
    """Integrate log wet-to-dry radius ratios against height using BDF."""
    start = monotonic()
    R = 287.05799595894405
    rv = 461.52280831345604
    g = 9.80665
    cp = 1005.0
    heat = 2.5e6
    tension = 0.072
    T0 = 288.15
    p0 = 95000.0
    rh0 = 0.9999

    def es(T):
        return 611.2 * np.exp(heat / rv * (1 / 273.15 - 1 / T))

    vapor0 = R / rv * rh0 * es(T0) / (p0 - rh0 * es(T0))
    airmass = p0 / (R + rv * vapor0) / T0
    dry = d * 0.5e-9
    weight = 4 * np.pi / 3 * 1000 * n * 1e6 * dry**3 / airmass

    def eq(x, T):
        v = np.expm1(3 * x)
        return (
            v
            / (v + k)
            * np.exp(2 * tension / (rv * T * 1000 * dry * np.exp(x)))
        )

    low = np.zeros_like(dry)
    high = np.full_like(dry, 5.0)
    for _ in range(60):
        mid = (low + high) / 2
        ok = eq(mid, T0) < rh0
        low, high = np.where(ok, mid, low), np.where(ok, high, mid)
    x0 = mid
    assert max(abs(eq(x0, T0) - rh0)) < 1e-10
    l0 = weight @ np.expm1(3 * x0)
    qtot = l0 + vapor0

    def air(z, x):
        l = weight @ np.expm1(3 * x)
        T = T0 + (heat * (l - l0) - (1 + qtot) * g * z) / cp
        return T, qtot - l, l

    def rhs(z, y):
        press = y[0]
        x = y[1:]
        T, q, l = air(z, x)
        sat = es(T)
        S = press * q / (q + R / rv) / sat
        radius = dry * np.exp(x)
        kd = 2.11e-5 * (T / 273.15) ** 1.94 * 101325 / press
        cond = (4.39 + 0.071 * T) / 1000
        resistance = 1000 * (
            rv * T / (kd * sat) + heat * (heat / (rv * T) - 1) / (cond * T)
        )
        if solver == "film":
            # imposed finite transfer length only in vapor diffusion
            resistance += 1000 * rv * T / (kd * sat) * (0.08e-6 / radius)
        dx = (S - eq(x, T)) / (resistance * w * radius**2)
        return np.r_[-g * (1 + qtot) * press / ((R + rv * q) * T), dx]

    def jac(z, y):
        press = y[0]
        x = y[1:]
        T, q, l = air(z, x)
        sat = es(T)
        S = press * q / (q + R / rv) / sat
        radius = dry * np.exp(x)
        kd = 2.11e-5 * (T / 273.15) ** 1.94 * 101325 / press
        cond = (4.39 + 0.071 * T) / 1000
        film = 0.08e-6 / radius if solver == "film" else np.zeros_like(radius)
        gas = 1000 * rv * T / (kd * sat)
        thermal = 1000 * heat * (heat / (rv * T) - 1) / (cond * T)
        res = gas * (1 + film) + thermal
        a = 2 * tension / (rv * T * 1000 * radius)
        E = eq(x, T)
        pref = 1 / (res * w * radius**2)
        rate = (S - E) * pref
        L = 3 * weight * np.exp(3 * x)
        b = heat / cp
        dlnsat = heat / (rv * T**2)
        dres = gas * (1 + film) * (-0.94 / T - dlnsat) + thermal * (
            -0.000071 / cond
            - 1 / T
            - heat / (rv * T**2) / (heat / (rv * T) - 1)
        )
        dS = S * (1 / (q + R / rv) - 1 / q - b * dlnsat)
        j = np.empty((len(y), len(y)))
        j[0, 0] = -g * (1 + qtot) / ((R + rv * q) * T)
        j[0, 1:] = j[0, 0] * press * (rv / (R + rv * q) - b / T) * L
        j[1:, 0] = (pref * S - rate * gas * (1 + film) / res) / press
        v = np.expm1(3 * x)
        dl = pref * (dS + E * a * b / T) - rate * b * dres / res
        j[1:, 1:] = dl[:, None] * L
        ix = np.arange(1, len(y))
        j[ix, ix] += -pref * E * (
            3 * k * (v + 1) / (v * (v + k)) - a
        ) + rate * (gas * film / res - 2)
        return j

    z = np.linspace(0, 100, 401)
    sol = solve_ivp(
        rhs,
        [0, 100],
        np.r_[p0, x0],
        t_eval=z,
        method="BDF",
        jac=jac,
        atol=2e-10,
        rtol=2e-8,
        max_step=1.0,
    )
    assert sol.success, sol.message
    x = sol.y[1:]
    T, q, l = air(z, x)
    pressure = sol.y[0]
    V = airmass * (R + rv * q) * T / pressure
    S = pressure * q / (q + R / rv) / es(T)
    D = d[:, None] * np.exp(x) / 1000
    crit = 3 * k * np.exp(3 * x[:, -1]) / (
        np.expm1(3 * x[:, -1]) * (np.expm1(3 * x[:, -1]) + k)
    ) < 4 * tension / (rv * T[-1] * 1000 * D[:, -1] * 1e-6)
    err = abs(q + l - qtot).max()
    assert np.isfinite(D).all() and x.min() > 0 and err < 1e-10 and q.min() > 0
    nv = n / V[-1]
    keep = D[:, -1] > 2
    mesh = np.linspace(2, 40, 381)
    pdf = (
        np.exp(-0.5 * (np.log(mesh[:, None] / D[keep, -1]) / 0.04) ** 2)
        @ nv[keep]
    )
    result = dict(
        nd=nv[keep].sum(),
        crit=nv[crit].sum(),
        mode_um=mesh[pdf.argmax()],
        peak_pct=(S.max() - 1) * 100,
        volume=V[-1],
        water_err=err,
        seconds=monotonic() - start,
    )
    diag = dict(
        n3=nv[D[:, -1] > 3].sum(),
        n5=nv[D[:, -1] > 5].sum(),
        n50=n[D[:, 200] > 2].sum() / V[200],
        liquid_gkg=l[-1] * 1000,
    )
    return result, diag


def pair(r, g, a, shape, b, w=1.0, shift=0.0, cut=145.0, kbg=0.18):
    """Redistribute nitrate while conserving the volume below the cut."""
    # split exactly at measured edge
    bb = focus(b, w, shift)
    m, l, h, o, sh = bb
    edges = np.geomspace(l, h, m + 1) * np.exp(sh * np.log(h / l) / m)
    e = np.r_[
        np.geomspace(6, edges[0], o + 1)[:-1],
        edges,
        np.geomspace(edges[-1], 2200, o + 1)[1:],
    ]
    e = np.unique(np.r_[e, cut])

    def part(num, rad, sd):
        s = np.log(sd)
        z = np.log(e / (2 * rad)) / s
        n = num * np.diff(ndtr(z)) / (ndtr(z[-1]) - ndtr(z[0]))
        v = (
            num
            * (rad * 2) ** 3
            * np.exp(4.5 * s * s)
            * np.diff(ndtr(z - 3 * s))
            / (ndtr(z[-1]) - ndtr(z[0]))
        )
        return n, v

    ns, vs = part(*small[3])
    nl, vl = part(*base[3, :3])
    n = ns + nl
    vol = vs + vl
    ok = n > 1e-9
    d = np.cbrt(vol[ok] / n[ok])
    n = n[ok]
    V = vol[ok] * np.pi / 6 * 1e-21
    h = 1 / (1 + (d / 145) ** 6)
    h = h - h @ V / V.sum()
    h /= np.max(abs(h))
    capture = 0.32 * (1 + g * h)
    low = d < cut
    # continuous within band bump with nearly-zero value at either end
    if shape == 0:
        q = expit((d - 109) / 5) * expit((141 - d) / 2)
    elif shape == 1:
        q = np.exp(-0.5 * ((d - 124) / 8) ** 2)
    elif shape == 2:
        q = np.exp(-0.5 * ((d - 113) / 5) ** 2)
    elif shape == 3:
        q = np.exp(-0.5 * ((d - 127) / 4) ** 2)
    else:
        raise ValueError(shape)
    taper = expit((cut - 6 - d) / 1.5) * low
    q = taper * (
        q - np.sum(q * taper * V * capture) / np.sum(taper * V * capture)
    )
    q /= max(abs(q))
    local = capture * (1 + a * q)
    v = local * r
    # condition on u=2/7 for g zero (captured fraction 4/7), or highest
    # possible total fraction captured 1 for other g
    assert (v >= 0).all() and np.max(local * (4 / 7 if g == 0 else 1)) < 1
    assert abs((v @ V) / V.sum() - 0.32 * r) < 1e-12
    assert (
        abs(
            (v[low] @ V[low]) / (v @ V)
            - (capture[low] @ V[low]) / (capture @ V)
        )
        < 1e-12
    )
    return d, n, kbg + (0.67 - kbg) * v, v * V * 1720e9 * 62 / 80


def calc(args):
    r, g, a, shape, b, w, shift, solver = args
    d, n, k, mass = pair(r, g, a, shape, b, w, shift)
    if solver == "particula":
        t, path = parcel(d, n, k, w=w, dz=0.25)
        diag = diagnostics(d, n, k, path)
    else:
        t, diag = independent(d, n, k, w, solver)
    dd, nn, kk, mm = pair(r, g, a, shape, 4096, w=1.0)
    cc = equilibrium(
        dd, nn, kk, [0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.22, 0.25, 0.3]
    )
    share = mm[dd < 145].sum() / mm.sum()
    return dict(
        r=r,
        g=g,
        a=a,
        shape=shape,
        b=b,
        w=w,
        shift=shift,
        solver=solver,
        share=share,
        nitrate=mass.sum(),
        sub110=mm[dd < 110].sum() / mm.sum(),
        **{
            k: v
            for k, v in zip(
                "cc10 cc12 cc14 cc16 cc18 cc20 cc22 cc25 cc30".split(), cc
            )
        },
        **t,
        **diag,
    )


def params(train):
    if train:
        return list(
            product(
                np.linspace(0, 1, 7),
                np.linspace(0.08, 0.40, 7),
                G,
                range(4),
                [-0.8, 0.0, 0.8],
            )
        )
    rng = np.random.default_rng(357106)
    return list(
        zip(
            rng.uniform(0, 1, 192),
            rng.uniform(0.08, 0.4, 192),
            rng.choice(G, 192),
            rng.integers(4, size=192),
            rng.uniform(-0.8, 0.8, 192),
        )
    )


def config(x):
    """Convert uptake timing and size bias to a bounded gradient."""
    u, r, g, k, a = x
    return (
        r,
        np.clip(0.9 * (u - 0.4 * (1 - u)) / (0.4 + 0.6 * u) + g, -0.7, 0.7),
        a,
        k if a != 0 else 0,
    )


def tasks(train):
    xs = params(train)
    base = [(r, 0.0, 0.0, 0) for r in sorted(set(t[1] for t in xs))]
    return list(dict.fromkeys((*base, *[config(x) for x in xs])))


def table(name):
    """Restore prior multiplicities and match each case to its own control."""
    train = name == "train"
    rows = pl.read_csv(P / (name + ".csv")).sort("id")
    keys = tasks(train)
    assert len(rows) == len(keys)
    look = {k: j for j, k in enumerate(keys)}
    out = []
    for j, x in enumerate(params(train)):
        u, r, g, k, a = x
        row = rows.row(look[config(x)], named=True)
        assert np.allclose(
            [row[y] for y in ["r", "g", "a", "shape"]], config(x)
        )
        c = rows.row(look[(r, 0.0, 0.0, 0)], named=True)
        out.append(
            dict(
                **row,
                u=u,
                bias=g,
                f=r / (0.4 + 0.6 * u),
                delta=row["nd"] - c["nd"],
                control=c["nd"],
                ccn20=row["cc20"],
                ccn10=row["cc10"],
                ccn16=row["cc16"],
                ccn18=row["cc18"],
                draw=j,
            )
        )
    return pl.DataFrame(out)


def draws(name):
    # label: seed, cases, solver, updraft range
    seed, n, solver, wlo, whi = {
        "cont": (90125, 4096, "bdf", 1.0, 1.0),
        "more": (77201, 256, "particula", 1.0, 1.0),
        "wind": (5150, 2048, "bdf", 0.7, 1.3),
        "windtest": (6021, 192, "particula", 0.7, 1.3),
    }[name]
    rng = np.random.default_rng(seed)
    return solver, list(
        zip(
            rng.uniform(0, 1, n),
            rng.uniform(0.08, 0.4, n),
            rng.choice(G, n),
            rng.integers(4, size=n),
            rng.uniform(-0.8, 0.8, n),
            rng.uniform(wlo, whi, n),
        )
    )


def one(job):
    j, x, solver = job
    u, r, g, k, a, w = x
    res = (
        (208, w, 0.3, "bdf") if solver == "bdf" else (160, w, 0.0, "particula")
    )
    row = calc((*config((u, r, g, k, a)), *res))
    ref = calc((r, 0.0, 0.0, 0, *res))
    return dict(
        id=j,
        u=u,
        bias=g,
        contrast=a,
        profile=k,
        f=r / (0.4 + 0.6 * u),
        control=ref["nd"],
        delta=row["nd"] - ref["nd"],
        dcrit=row["crit"] - ref["crit"],
        dn3=row["n3"] - ref["n3"],
        control_peak=ref["peak_pct"],
        **row,
    )


def generate(name):
    """Return one deterministic sequence of parcel results per experiment."""
    if name == "bank":
        for j, (u, r, g) in enumerate([*((-1, r, 0.0) for r in R), *design()]):
            yield dict(id=j, **case(u, r, g, 160, 1.0))
    elif name in ("train", "test"):
        train = name == "train"
        for j, x in enumerate(tasks(train)):
            yield dict(
                id=j,
                **calc(
                    (
                        *x,
                        208 if train else 160,
                        1.0,
                        0.3 if train else 0.0,
                        "bdf" if train else "particula",
                    )
                ),
            )
    elif name == "pair":
        for b, sh in [(160, 0.0), (320, 0.5)]:
            for a in (-0.9, 0.0, 0.9):
                yield calc((0.38, 0.0, a, 0, b, 1.0, sh, "particula"))
    else:
        solver, xs = draws(name)
        for j, x in enumerate(xs):
            yield one((j, x, solver))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sets",
        nargs="+",
        choices=[
            "pair",
            "bank",
            "train",
            "test",
            "cont",
            "more",
            "wind",
            "windtest",
        ],
    )
    for name in parser.parse_args().sets:
        dest = P / (name + ".csv")
        if dest.exists():
            raise FileExistsError(dest)
        for row in generate(name):
            save(dest, row)
