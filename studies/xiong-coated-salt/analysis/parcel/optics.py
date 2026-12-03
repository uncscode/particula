"""Cloud-number and optical consequences of sulfate activation measurements."""

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from particula.optics import get_mie_efficiencies

from common import HERE
from growth import AIR, ALPHA, GAMMA, S0, box, R_WATER
from cutoff import locate

NUMBER = 600.0
HEIGHT = 100.0


@lru_cache(maxsize=2)
def mie_table(refined):
    radii = np.arange(0.0, 25.01, 0.005 if refined else 0.01)
    q = get_mie_efficiencies(radii[1:] * 1e-6, 550e-9, 1.333 + 0j)
    np.testing.assert_allclose(q.extinction, q.scattering, atol=1e-10)
    return radii, np.r_[0.0, q.extinction]


def calculate(case):
    chain, fraction, source, kappa, updraft, bins = case
    refined = bins >= 144
    nodes = 3201 if refined else 1601
    label = f"fixed_kappa={kappa:.12g}"
    if source.startswith("size_"):
        trends = pd.read_csv(HERE / "size_identifiability.csv")
        scenario = source.removeprefix("size_")
        profile = trends.query(
            "chain==@chain and host=='AS' and v==@fraction and scenario==@scenario"
        ).sort_values("d")
        assert len(profile) == 4
        label = (
            "size_kappa="
            + ",".join(map(str, profile.d))
            + "|"
            + ",".join(map(str, profile.k))
        )
    job = (
        label,
        chain,
        "AS",
        fraction,
        NUMBER,
        75.0,
        1.5,
        updraft,
        HEIGHT,
        bins,
        nodes,
    )
    tracer = locate(job)
    heights = np.linspace(0.0, HEIGHT, 401 if refined else 201)
    weights, radii, _, ss = box(
        job, profile_heights=heights, step_scale=0.5 if bins >= 288 else 1.0
    )
    nr = (NUMBER * 1e6 * weights)[:, None]
    assert np.isclose(weights.sum(), 1.0) and tracer["thresholds"] == 1
    x, q = mie_table(refined)
    assert radii.max() < x[-1]
    inert_area = nr * np.pi * (radii * 1e-6) ** 2
    mask = radii >= 1.0  # Isolate optically large wet drops from unactivated haze.
    extinction = (inert_area * mask * np.interp(radii, x, q)).sum(axis=0)
    tau = cumulative_trapezoid(extinction, heights, initial=0)
    tau_geo = np.trapezoid((2 * inert_area * mask).sum(axis=0), heights)
    r2 = np.sum(nr * mask * radii**2, axis=0)
    r3 = np.sum(nr * mask * radii**3, axis=0)
    reff = np.divide(r3, r2, out=np.zeros_like(r3), where=r2 > 0)
    wet_mass = (nr * (4 * np.pi / 3) * (radii * 1e-6) ** 3 * R_WATER).sum(axis=0)
    liquid = wet_mass - wet_mass[0]
    balance = np.max(abs(S0 + ALPHA * heights - GAMMA * liquid / AIR - ss))
    assert balance < 1e-10 and np.isfinite(tau).all() and np.all(np.diff(tau) >= 0)
    key = dict(
        chain=chain,
        organic_fraction=fraction,
        source=source,
        kappa=kappa,
        updraft_m_s=updraft,
        bins=bins,
    )
    row = dict(
        **key,
        activated_cm3=NUMBER * tracer["activated_fraction"],
        cutoff_nm=tracer["first_cutoff_nm"],
        peak_ss_pct=tracer["peak_ss_pct"],
        reff_um=reff[-1],
        tau_550=tau[-1],
        tau_geometric=tau_geo,
        liquid_top_g_m3=1000 * liquid[-1],
        lwp_g_m2=1000 * np.trapezoid(liquid, heights),
        water_budget_residual=balance,
        tracer_runs=tracer["tracer_runs"],
    )
    profile = [
        dict(
            **key,
            height_m=z,
            effective_radius_um=r,
            extinction_m_inv=e,
            optical_depth=t,
            condensed_water_g_m3=1000 * m,
        )
        for z, r, e, t, m in zip(heights, reff, extinction, tau, liquid)
        if z % 2 == 0
    ]
    return row, profile
