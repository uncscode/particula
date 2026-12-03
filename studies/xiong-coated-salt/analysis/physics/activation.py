"""Finite-droplet activation curves with alternative bulk, interface and core models."""

from dataclasses import dataclass
import numpy as np
from common import (
    A,
    AVOGADRO,
    K_ORGANIC,
    K_SALT,
    M_WATER,
    RHO,
    R_WATER,
    log_aw,
    masses_from_molality,
    model,
)
from chemistry import partition
from bulk_association import binary_osmoles
from lookup import mixed, binary


@dataclass(frozen=True)
class Physics:
    bulk: str = "native"  # native, stable background, association, kappa
    law: str = "none"
    profile: str = "central"
    transfer: float = 1.0
    sodium_buffer: float = 0.075
    host_common_ion: float = 1.0
    footprint: float = 1.0
    resolution: int = 193
    high_background: str = "stable"
    cap_on: bool = True

    def name(self):
        return f"{self.bulk}_{self.law}"


def geometry(row, q, p, family, exposure):
    q, p = np.broadcast_arrays(np.atleast_1d(q), np.atleast_1d(p))
    d = np.array(row["sizes"])[None, :, None]
    q = q[:, None, None]
    p = p[:, None, None]
    v = row["v"]
    scale = p if family == "diameter" else np.ones_like(p)
    if family == "salt":
        active = p
    elif family == "time":
        # Slab diffusion timescale scales as physical shell thickness squared.
        # p is log10 of sqrt(D_eff * reference exposure), in nm.
        thickness = 0.5 * d * (1 - (1 - v) ** (1 / 3))
        active = -np.expm1(-exposure * 10 ** (2 * p) / thickness**2)
    else:
        active = np.ones_like(p)
    return d, q, scale, active


def state(g, row, q, p, family, phy, exposure=1.0, direct=False):
    d, q, scale, active = geometry(row, q, p, family, exposure)
    chain, host, v = row["chain"], row["host"], row["v"]
    mod = model(host, chain)
    w = R_WATER * (g**3 - 1)
    total = q * v * 1300.0 / (mod.salt_mw[0] * w)
    salt = active * (1 - v) * RHO[host] / (mod.salt_mw[1] * w)
    cap = 6 * g**2 * 1e27 / (d * scale * AVOGADRO * w)
    common = salt * phy.host_common_ion if host == "NaCl" else 0.0
    on = phy.bulk == "association" and chain != 2
    liquid, f, eff, sigma, ads, error = partition(
        total,
        common,
        cap,
        chain,
        on,
        phy.law,
        profile=phy.profile,
        sodium_buffer=phy.sodium_buffer,
        transfer=phy.transfer,
        footprint=phy.footprint,
        resolution=phy.resolution,
        direct=direct,
        host=host,
        host_m=salt,
        cap_on=phy.cap_on,
    )

    def base(t, s):
        return (
            log_aw(mod, masses_from_molality(host, chain, t, s))
            if direct
            else mixed(host, chain, t, s)
        )

    if phy.bulk == "kappa":
        aw = -np.log1p(
            (K_SALT[host] * (1 - v) * active + K_ORGANIC[chain] * v * q) / (g**3 - 1)
        )
    else:
        aw = base(liquid, salt)
        if chain != 2 and phy.bulk in ["background", "association"]:
            # This residual is a binary free-energy replacement at fixed aqueous
            # analytical inventory. It vanishes in the dry host salt reference.
            if phy.high_background == "native":
                aw = aw + M_WATER * (
                    binary_osmoles(liquid, chain) - binary_osmoles(eff, chain)
                )
            else:
                pure = base(liquid, 0.0) if direct else binary(chain, liquid)
                aw = aw - pure - M_WATER * binary_osmoles(eff, chain)
    h = aw + A * sigma / (72 * d * scale * g)
    return dict(
        h=h,
        law=aw,
        sigma=sigma,
        m=liquid,
        host_m=salt,
        free=liquid * (1 - f),
        aggregate_frac=f * liquid / total,
        surface_frac=ads / total,
        balance=error / total,
        wet_nm=d * scale * g,
    )


def peaks(row, q, p, family, phy, n=97, exposure=1.0, direct=False, gmin=1.055):
    d = np.asarray(row["sizes"])
    q, p = np.broadcast_arrays(np.atleast_1d(q), np.atleast_1d(p))
    lower, upper = np.log(gmin), np.log(70.0)
    grid = np.broadcast_to(np.linspace(lower, upper, n), (len(q), len(d), n))
    nodes = state(np.exp(grid), row, q, p, family, phy, exposure, direct)
    hs = nodes["h"]
    ix = hs.argmax(axis=-1)
    center = np.take_along_axis(grid, ix[..., None], axis=2)
    step = (upper - lower) / (n - 1)
    boundary = (ix == 0) | (ix == n - 1)
    for _ in range(3):
        trial = np.clip(center + step * np.array([-1.0, 0.0, 1.0]), lower, upper)
        l, mid, r = np.moveaxis(
            state(np.exp(trial), row, q, p, family, phy, exposure, direct)["h"], 2, 0
        )
        shift = np.where(
            abs(l + r - 2 * mid) > 1e-14,
            (l - r)
            / np.where(abs(l + r - 2 * mid) > 1e-14, 2 * (l + r - 2 * mid), 1.0),
            0.0,
        )
        center = np.clip(
            center + np.where(boundary, 0, np.clip(shift, -1, 1))[..., None] * step,
            lower,
            upper,
        )
        step /= 4
    st = state(np.exp(center), row, q, p, family, phy, exposure, direct)
    h = st["h"]
    if np.any(h <= 0):
        raise ValueError("No positive sampled activation maximum")
    result = {k: np.broadcast_to(a, h.shape)[..., 0] for k, a in st.items()}
    result.update(
        k=4 * (A / d[None, :]) ** 3 / (27 * h[..., 0] ** 2),
        ss_pct=100 * np.expm1(h[..., 0]),
        growth=np.exp(center[..., 0]),
        boundary=boundary,
        max_log_aw=nodes["law"].max(axis=-1),
        max_closure=np.abs(nodes["balance"]).max(axis=-1),
    )
    return result
