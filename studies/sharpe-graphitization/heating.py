"""Airborne perfect-sink thought experiment, independent of TEM kinetics.

Mass fractions are relative to inlet mass in each size bin. Particula supplies
the transport and Kelvin parameters. This study supplies competing fates, a
time integrator, and prescribed temperature histories. No calibration to a
flow instrument or assignment of graphitic carbon is implied.
"""

from dataclasses import dataclass

import numpy as np
import particula as par
import polars as pl
from scipy.constants import R

T_REF = 573.15
T_ROOM = 298.15
MOLAR = 0.200  # kg / mol
RHO = 1200.0  # kg / m3


@dataclass(frozen=True)
class Pathway:
    """Fractions of the reference evaporation frequency and bulk rate in 1/s."""

    name: str
    inert: float
    evaporation: float
    coupled: float = 0.0
    bulk: float = 0.0


INERT = Pathway("initial", 0.46, 1.0)
BRANCH = Pathway("branch", 0.10, 0.60, 0.40)
OFF = Pathway("off", 0.10, 0.60)


def frequency(temp, radius, mass, *, alpha, saturation, enthalpy, tension):
    """First-order frequency for unit mass-proportional activity in a sink."""
    speed = np.sqrt(8 * R * temp / (np.pi * MOLAR))
    diffusivity = 3e-6 * (temp / T_ROOM) ** 1.75
    knudsen = par.particles.get_knudsen_number(3 * diffusivity / speed, radius)
    correction = par.particles.get_vapor_transition_correction(knudsen, alpha)
    transport = par.dynamics.get_first_order_mass_transport_k(
        radius, correction, diffusivity
    )
    length = par.particles.get_kelvin_radius(tension, RHO, MOLAR, temp)
    # Corresponding array entries are independent cases, not species pairs.
    pressure_factor = np.exp(
        enthalpy / R * (1 / T_REF - 1 / temp) + length / radius
    )
    concentration = saturation * (T_REF / temp) * pressure_factor
    rate = transport * concentration / mass
    assert rate.shape == radius.shape
    return rate


def flow(peak_c, hold_s, ramp_s=1.0):
    """Symmetric ramps and a hot plateau. Durations are actual seconds."""
    return [
        (T_ROOM, peak_c + 273.15, ramp_s),
        (peak_c + 273.15, peak_c + 273.15, hold_s),
        (peak_c + 273.15, T_ROOM, ramp_s),
    ]


def advance(
    path,
    d_nm,
    profile,
    *,
    steps=96,
    alpha=0.1,
    saturation=1e-6,
    enthalpy=100000.0,
    tension=0.03,
    activation=120000.0,
    product_density=RHO,
    retained_yield=1.0,
):
    """Integrate each segment by an exponential midpoint update."""
    r0 = np.atleast_1d(d_nm) * 0.5e-9
    m0 = RHO * (4 * np.pi / 3) * r0**3
    parent = np.ones_like(r0) * (1 - path.inert)
    product = np.zeros_like(parent)
    exported = np.zeros_like(parent)

    def rates(temp, p, c):
        radius = r0 * np.cbrt(path.inert + p + c * RHO / product_density)
        mass = m0 * (path.inert + p + c)
        h = frequency(
            temp,
            radius,
            mass,
            alpha=alpha,
            saturation=saturation,
            enthalpy=enthalpy,
            tension=tension,
        )
        return path.evaporation * h, path.coupled * h + path.bulk * np.exp(
            activation / R * (1 / T_REF - 1 / temp)
        )

    def increments(temp, p, c, duration):
        ke, kc = rates(temp, p, c)
        total = ke + kc
        used = parent * (-np.expm1(-total * duration))
        product_mass = used * (kc / total) * retained_yield
        vapor = used * ((ke + (1 - retained_yield) * kc) / total)
        return used, product_mass, vapor

    for start, end, seconds in profile:
        # Resolve the rising hot end and the fast initial plateau transient.
        # The *temperature history* remains linear within each segment.
        x = np.linspace(0.0, 1.0, steps + 1)
        mesh = 1 - (1 - x) ** 2 if np.all(np.asarray(end) > start) else x**2
        for u0, u1 in zip(mesh[:-1], mesh[1:], strict=True):
            dt = np.asarray(seconds) * (u1 - u0)
            temp = start + (end - start) * ((u0 + u1) / 2)
            u, new, _ = increments(temp, parent, product, dt / 2)
            u, new, lost = increments(temp, parent - u, product + new, dt)
            parent = parent - u
            product = product + new
            exported = exported + lost
    residual = path.inert + parent + product
    error = np.max(np.abs(residual + exported - 1))
    if not error < 2e-12 or any(
        np.min(k) < 0 for k in [parent, product, exported]
    ):
        raise ValueError("Invalid open-system mass balance")
    volume = path.inert + parent + product * RHO / product_density
    return dict(
        mass=residual,
        parent=parent,
        product=product,
        exported=exported,
        volume=volume,
        diameter_nm=np.cbrt(volume) * d_nm,
    )


def histories(archive, bulk, steps=384):
    """Time and size scan, plus mass weighting on populated mobility bins."""
    from tables import read

    d = np.array([50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0, 800.0])
    sizes, peaks, times = np.meshgrid(
        d,
        [200.0, 250.0, 275.0, 300.0, 325.0, 350.0, 389.0],
        [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 12.0, 15.0, 20.0, 30.0, 60.0],
        indexing="ij",
    )
    x, t, h = [q.ravel() for q in (sizes, peaks, times)]
    checks = []
    # The common-hazard identity is exact at every diameter and exposure.
    for p in (INERT, BRANCH):
        state = advance(p, x, flow(t, h), steps=steps)
        coarse = advance(p, x, flow(t, h), steps=steps // 2)
        if p == INERT:
            target = state["mass"]
        discrepancy = np.max(abs(state["mass"] - target))
        assert discrepancy < 2e-12
        checks.append(
            dict(
                path=p.name,
                cases=len(x),
                steps=steps,
                identity_error=discrepancy,
                inventory_error=np.max(
                    abs(state["mass"] + state["exported"] - 1)
                ),
                difference_mass=np.max(abs(state["mass"] - coarse["mass"])),
                difference_d_nm=np.max(
                    abs(state["diameter_nm"] - coarse["diameter_nm"])
                ),
            )
        )
    psd = read(archive, "smps").filter(pl.col("sample") == "X2").sort("d_nm")
    dn = psd["d_nm"].to_numpy()
    assert len(dn) == 100 and (np.diff(dn) > 0).all()
    num = psd["dn_dlog10_per_l"].to_numpy() / 64
    mass = psd["dm_dlog10_mg_l"].to_numpy() / 64
    assert (mass > 0).all() and (num > 0).all()
    derived = num * 1050 * np.pi / 6 * (dn * 1e-9) ** 3 * 1e6
    weights = {
        "reported": mass,
        "from_number": derived,
        "without_last": mass * (dn < dn[-1]),
    }
    weighted = []
    for pathway in [INERT, BRANCH, OFF, bulk]:
        state = advance(
            pathway,
            dn,
            [(T_ROOM, T_REF, 0.62), (T_REF, T_REF, 2.48)],
            steps=steps,
            saturation=100e-6,
            activation=1e5,
        )
        for method, w in weights.items():
            weighted.append(
                dict(
                    path=pathway.name,
                    weight=method,
                    mass_in_mg_per_l=sum(w),
                    last_fraction=w[-1] / w.sum(),
                    mass_out_mg_per_l=state["mass"] @ w,
                    product_mg_per_l=state["product"] @ w,
                    remaining=state["mass"] @ w / w.sum(),
                )
            )
    return {
        "refinement": pl.DataFrame(checks),
        "weighted": pl.DataFrame(weighted),
    }
