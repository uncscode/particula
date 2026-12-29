"""Air and drop properties for the Créteil R3 reference column, in SI."""

from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
from particula.dynamics.coagulation.sedimentation_kernel import (
    get_sedimentation_kernel_sp2016 as kernel,
)
from particula.gas import (
    get_buck_vapor_pressure as es,
)
from particula.gas import (
    get_thermal_conductivity as ka,
)
from particula.gas.properties.dynamic_viscosity import (
    get_dynamic_viscosity as mu,
)
from particula.particles.properties.settling_velocity import (
    get_particle_settling_velocity_with_drag as drag,
)
from scipy.interpolate import RectBivariateSpline

DATA = (
    Path(__file__).resolve().parents[2]
    / "website/public/study-data/creteil-rain"
)


def table(name, archive="source"):
    """Read a public table, preserving full precision and source ordering."""
    with (
        ZipFile(DATA / f"{archive}-data.zip") as data,
        data.open(name + ".csv") as stream,
    ):
        return pl.read_csv(stream, infer_schema_length=None)


prof = table("profile").to_numpy()
cells = table("cells")
D = cells["D"].unique().sort().to_numpy()
coords = (
    table("r3").sort("element").filter(pl.col("element").is_in(["Cl", "Na"]))
)
assert coords["element"].to_list() == ["Cl", "Na"] and len(D) == 16
# Rain per kg, then inferred air per m³, in micrograms.
C, N = 10.0 ** (4 * (321 - coords["y"].to_numpy()) / 292)
WC, WN = coords["W"].to_numpy()
A, B = C * 1.2 / WC, N * 1.2 / WN


def weather(z, wet=1.0):
    p, t, wind, speed, rh = [
        np.interp(z, prof[:, 1], prof[:, j]) for j in [0, 2, 4, 5, 6]
    ]
    t = t + 273.15
    return p, t, np.clip(1 - wet * (1 - rh), 0.25, 1), wind, speed


def props(z, wet):
    p, t, rh, wd, ws = weather(z, wet)
    rho = p / 287.05 / t
    visc = mu(t)
    dv = 2.11e-5 * (t / 273.15) ** 1.94 * 101325 / p
    Lv = 2.50e6 - 2350 * (t - 273.15)
    G = 1 / (
        1000
        * (461.5 * t / (es(t) * dv) + Lv / (ka(t) * t) * (Lv / (461.5 * t) - 1))
    )
    return rho, visc, dv, G, rh, wd, ws


@lru_cache
def velocity():
    zs = np.linspace(0.0, 2700.0, 28)
    ds = np.geomspace(0.08, 5.0, 221)
    rho, visc, *_ = props(zs, 1.0)
    v = np.stack(
        [
            drag(ds * 0.0005, 1000.0, r, m, 1.0, tol=1e-9)
            for r, m in zip(rho, visc)
        ]
    )
    return RectBivariateSpline(zs, ds, v)


def run(
    D, wet=1.0, h=2000.0, nz=200, wind=0.0, vent=True, reverse=False, vs=1.0
):
    # Wet = multiplier on measured humidity deficit. Positive wind = updraft.
    dz = h / nz * (-1 if reverse else 1)
    z = np.linspace(h if reverse else 0, 0 if reverse else h, nz + 1)
    zc = (z[:-1] + z[1:]) / 2
    rho, visc, dv, G, rh, wd, ws = props(zc, wet)
    u = velocity()
    d2 = np.empty((nz + 1, len(D)))
    d2[0] = (D * 0.001) ** 2
    dmid = np.empty((nz, len(D)))
    vel = np.empty_like(dmid)
    for i, zz in enumerate(zc):

        def deriv(s):
            d = np.sqrt(s)
            v = u.ev(zz, d * 1e3) * vs
            assert np.all(v > wind) and np.all((d >= 0.08e-3) & (d <= 0.005))
            X = (visc[i] / (rho[i] * dv[i])) ** (1 / 3) * np.sqrt(
                v * d * rho[i] / visc[i]
            )
            f = (
                np.where(X < 1.4, 1 + 0.108 * X**2, 0.78 + 0.308 * X)
                if vent
                else 1.0
            )
            return (8 * G[i] * (1 - rh[i]) * f / (v - wind), v)

        half = d2[i] + 0.5 * dz * deriv(d2[i])[0]
        slope, vel[i] = deriv(half)
        dmid[i] = np.sqrt(half)
        d2[i + 1] = d2[i] + dz * slope
    dt = abs(dz) / (vel - wind)
    area = np.pi / 4 * dmid**2
    # Check exact Particula pair formula at sampled levels before using vectorization.
    for i in [0, nz // 2, nz - 1]:
        k = kernel(np.r_[0, dmid[i] / 2], np.r_[0, vel[i]], False)[0, 1:]
        np.testing.assert_allclose(k, area[i] * vel[i], rtol=1e-12)
    vol = np.pi / 6 * (D * 0.001) ** 3
    path = (area * vel * dt).sum(0) * 0.001 / vol
    dx = dt * (-ws * np.sin(np.deg2rad(wd)))[:, None]
    dy = dt * (-ws * np.cos(np.deg2rad(wd)))[:, None]
    return dict(
        diameter=D,
        end_mm=np.sqrt(d2[-1]) * 1000,
        swept_m_mm=path,
        t_s=dt.sum(0),
        east_m=dx.sum(0),
        north_m=dy.sum(0),
        water_factor=(np.sqrt(d2[-1] / d2[0])) ** 3,
    ), (zc, dmid, vel, dt, rh)


def nodes(q):
    x, w = np.polynomial.legendre.leggauss(q)
    widths = np.select([D < 1.25, D < 2.5], [0.125, 0.25], 0.5)
    return (D[:, None] + widths[:, None] * x / 2).ravel(), np.tile(
        w / 2, len(D)
    )


def allocate(s, lo, hi, total):
    ix = np.argsort(-s)
    cap = (hi - lo)[ix]
    left = total - lo.sum()
    assert left >= 0 and sum(cap) >= left
    w = lo.copy()
    w[ix] += np.minimum(
        cap, np.maximum(0, left - np.r_[0, np.cumsum(cap)[:-1]])
    )
    return w
