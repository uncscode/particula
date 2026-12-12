# %% Conservative moving spherical shells at measured macroscopic viscosity
"""Seven equal-molar-volume organics evaporate into a perfect gas sink."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from particula.dynamics import get_first_order_mass_transport_k
from particula.particles import (
    get_kelvin_radius,
    get_kelvin_term,
    get_vapor_transition_correction,
)
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.sparse import lil_matrix
from scipy.special import expit

HERE = Path(__file__).resolve().parent
T = 297.15
KB = 1.380649e-23
R0 = 70.0e-9
RHO = 1200.0
CSTAR = 10.0 ** np.arange(-4, 3)
ALPHA = 1.0
DG = 6.0e-6
MW = 0.20
SIGMA = 0.03
MFP = 3 * DG / np.sqrt(8 * 8.314462618 * T / (np.pi * MW))
KR = float(get_kelvin_radius(SIGMA, RHO, MW, T))


def gas_speeds(radius, density=RHO, kelvin_radius=KR):
    """Pure-bin evaporation recession speeds, m/s, for a unit surface fraction."""
    kn = MFP / radius
    transition = (
        0.75
        * ALPHA
        * (1 + kn)
        / (kn**2 + kn + 0.283 * ALPHA * kn + 0.75 * ALPHA)
    )
    return (
        DG
        * transition
        / radius
        * np.exp(kelvin_radius / radius)
        * CSTAR
        * 1.0e-9
        / density
    )


def check_gas():
    radii = np.geomspace(0.4 * R0, R0, 47)
    beta = get_vapor_transition_correction(MFP / radii, ALPHA)
    coeff = get_first_order_mass_transport_k(radii, beta, DG) * get_kelvin_term(
        radii, KR
    )
    model = np.array([gas_speeds(r) for r in radii])
    oracle = (
        coeff[:, None]
        * CSTAR[None, :]
        * 1.0e-9
        / (4 * np.pi * radii[:, None] ** 2 * RHO)
    )
    np.testing.assert_allclose(model, oracle, rtol=3.0e-15, atol=0)
    return float(np.max(abs(model / oracle - 1)))


def inputs(packet):
    rows = list(csv.DictReader((packet / "model/results/fits.csv").open()))
    f = np.array(
        [
            float(r["fitted_fraction"])
            for r in rows
            if (r["model"], r["precursor"], r["rh"])
            == ("primary", "caryophyllene", "dry")
        ]
    )
    obs = [
        r
        for r in csv.DictReader((packet / "sources/observations.csv").open())
        if (r["precursor"], r["rh"]) == ("farnesene", "dry")
    ]
    t = np.array([float(r["time_min"]) for r in obs])
    y = np.array([float(r["vfr"]) for r in obs])
    assert len(f) == 7 and np.all(f > 0) and abs(f.sum() - 1) < 1.0e-8
    return f / f.sum(), t, y


def distribution(edges, f, thickness_nm, sign, initial_radius=R0):
    """Reallocate initial inventory between a fixed-thickness shell and its core."""
    V = np.diff(edges**3)
    if thickness_nm == 0:
        return V[:, None] * f
    interface = 1 - thickness_nm * 1.0e-9 / initial_radius
    outer = 1 - interface**3
    rank = sign * np.log10(CSTAR)

    def partition(mid):
        return 0.001 + 0.998 * expit(3.0 * (rank - mid))

    mid = brentq(lambda m: f @ partition(m) - outer, -15, 15)
    p = partition(mid)
    outer_v = np.maximum(
        0.0, edges[1:] ** 3 - np.maximum(edges[:-1] ** 3, interface**3)
    )
    inner_v = V - outer_v
    mass = outer_v[:, None] * f * p / outer + inner_v[:, None] * f * (1 - p) / (
        1 - outer
    )
    np.testing.assert_allclose(mass.sum(0), f, atol=3.0e-14)
    return mass


def surface(w, b, k, incoming=0.0):
    """Match diffusive supply to signed gas exchange at a moving surface.

    For outer-shell mass fractions w, b is liquid diffusivity divided by
    the center-to-face distance (m/s). k and incoming are pure-component
    outward and ambient inward speeds (m/s), respectively. Return the net
    outward speed of each species and their sum, the recession speed.
    """
    # Net outward flux is k_i s_i - incoming_i. Continuity with the
    # diffusive interior gives s_i = (b w_i + incoming_i)/(b+k_i-u).
    # Let z=b+k_min-u instead of subtracting nearly equal speeds.
    supplied = b * w + incoming
    shifted = k - k[0]

    def residual(z):
        return np.sum(supplied / (shifted + z)) - 1.0

    lo = supplied[0] * 0.9999
    hi = np.sum(supplied) * 1.0001
    if lo <= 0 or residual(lo) < 0 or residual(hi) > 0:
        raise ArithmeticError(f"Invalid surface bracket {w=}, {b=}")
    z = brentq(residual, lo, hi, xtol=1e-32, rtol=1e-13)
    ws = supplied / (shifted + z)
    speed = k * ws - incoming
    return speed, speed.sum()


def _jacobian_pattern(n, species, finite_gas=False):
    # State blocks: extensive species masses per initial particle mass, radius
    # relative to initial radius, escaped inventory per initial particle mass.
    # The sparse pattern includes the shared recession speed driven by the
    # surface composition, and the current radius, in every interior equation.
    nr = species * n
    jac = lil_matrix((nr + species + 1, nr + species + 1), dtype=bool)
    jac[:, nr - species : nr + 1] = True
    if finite_gas:
        jac[:, nr + 1 :] = True
    for j in range(n):
        for v in range(species):
            for h in (j - 1, j, j + 1):
                if 0 <= h < n:
                    jac[species * j + v, species * h + v] = True
    return jac.tocsr()


def solve_evaporation(
    f,
    t,
    diffusivity,
    n,
    thick=0.0,
    sign=0,
    rtol=2.0e-7,
    first_step=None,
    *,
    initial_radius=R0,
    gas_rates=None,
    grid_power=1.0,
    incoming_rates=None,
    max_step=np.inf,
):
    """Return sample times, retained volume, species exhaust and checks.

    Times are minutes. Retained and escaped amounts are fractions of initial
    particle mass at constant common density. For a custom mixture, supply
    a normalized composition and gas_rates(radius_m) giving recession speeds
    in m/s ordered by increasing volatility. Homogeneous initial particles
    support arbitrary species counts. The layered initializer uses the seven
    calibrated volatility bins of the original study. Values of grid_power
    above one place more shell boundaries near the surface.

    For a finite reservoir, incoming_rates(radius_m, net_escaped) returns
    each ambient vapor influx in m/s at particle density. Net escaped mass
    is signed, relative to initial particle mass, and increases on evaporation.
    The default boundary is a perfect sink. max_step caps BDF steps in seconds.
    For finite gas, checks["particle_species"] holds shell-summed masses
    (species by sample time) in units of initial total particle mass.
    """
    f = np.asarray(f, dtype=float)
    if thick and len(f) != len(CSTAR):
        raise ValueError("Layering requires the original seven-bin recipe")
    if len(f) != len(CSTAR) and gas_rates is None:
        raise ValueError("A custom mixture needs matching gas_rates")
    species = len(f)
    gas_rates = gas_speeds if gas_rates is None else gas_rates
    edges = np.linspace(0, 1, n + 1)
    if grid_power != 1.0:
        if grid_power <= 0 or not np.isfinite(grid_power):
            raise ValueError("grid_power must be positive and finite")
        edges = 1 - (1 - edges) ** grid_power
    shell_volume = np.diff(edges**3)
    centers = 0.75 * np.diff(edges**4) / shell_volume
    initial = distribution(edges, f, thick, sign, initial_radius)
    nr = species * n

    def rhs(t0, state):
        x = state[nr]
        rad = x * initial_radius
        w = state[:nr].reshape(n, species) / (x**3 * shell_volume[:, None])
        # The dominant least-volatile component stays strictly positive.
        # Insignificant signed Newton perturbations in trace fractions do not
        # introduce artificial mass; no particle inventories are clipped.
        incoming = (
            0.0
            if incoming_rates is None
            else incoming_rates(rad, state[nr + 1 :])
        )
        surf, u = surface(
            w[-1],
            diffusivity / (rad * (1 - centers[-1])),
            gas_rates(rad),
            incoming,
        )
        area = 3 * x * x / initial_radius
        flux = np.zeros((n + 1, species))
        # A growing grid sweeps material inward relative to its faces.
        upwind = w[:-1] if u >= 0 else w[1:]
        flux[1:-1] = (
            area
            * edges[1:-1, None] ** 2
            * (
                diffusivity
                / (rad * np.diff(centers)[:, None])
                * (w[:-1] - w[1:])
                + u * edges[1:-1, None] * upwind
            )
        )
        flux[-1] = area * surf
        return np.r_[
            -np.diff(flux, axis=0).ravel(), -u / initial_radius, flux[-1]
        ]

    tout = np.unique(np.r_[0.0, t])
    ic = np.r_[initial.ravel(), 1.0, np.zeros(species)]
    sol = solve_ivp(
        rhs,
        (0, tout[-1] * 60.0),
        ic,
        method="BDF",
        t_eval=tout * 60.0,
        rtol=rtol,
        atol=np.r_[
            np.repeat(shell_volume * 2.0e-11, species),
            1.0e-11,
            np.full(species, 1.0e-11),
        ],
        jac_sparsity=_jacobian_pattern(n, species, incoming_rates is not None),
        max_step=max_step,
        first_step=first_step,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    masses = sol.y[:nr].reshape(n, species, -1)
    escaped = sol.y[nr + 1 :]
    retained = masses.sum(axis=(0, 1))
    budget = np.max(abs(masses.sum(0) + escaped - f[:, None]))
    closure = np.max(
        abs(masses.sum(1) / (shell_volume[:, None] * sol.y[nr] ** 3) - 1.0)
    )
    if budget > 2.0e-6 or closure > 4.0e-5 or masses.min() < -1.0e-9:
        raise ArithmeticError((budget, closure, masses.min()))
    checks = dict(
        nfev=sol.nfev,
        calls_lu=sol.nlu,
        component_mass_budget=budget,
        local_density_error_fraction=closure,
        min_mass_fraction=float(masses.min()),
    )
    if incoming_rates is not None:
        checks["particle_species"] = masses.sum(axis=0)
    return tout, retained, escaped, checks


def run(
    f,
    t,
    D,
    n,
    thick=0.0,
    sign=0,
    rtol=2.0e-7,
    first_step=None,
    *,
    initial_radius=R0,
    gas_rates=None,
):
    """Return the historical seven-bin study's time, volume and checks."""
    time_grid, retained, _, checks = solve_evaporation(
        f,
        np.r_[t, 15.0, 200.0, 1200.0],
        D,
        n,
        thick,
        sign,
        rtol,
        first_step,
        initial_radius=initial_radius,
        gas_rates=gas_rates,
    )
    return time_grid, retained, checks


def write(path, rows):
    with path.open("w") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def campaign(packet, out, stage):
    from itertools import product

    f, t, y = inputs(packet)
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"{stage}.csv").exists():
        raise FileExistsError("Use a new output directory")
    tests = []
    if stage == "pilot":
        tests = [
            ("homogeneous", 1.4e8, 0.3, 32, 0.0, 0),
            ("homogeneous", 2.8e8, 0.6, 32, 0.0, 0),
        ]
    elif stage == "matrix":
        tests = [
            ("homogeneous", eta, a, 64, 0.0, 0)
            for eta, a in product((1.4e8, 2.8e8), (0.3, 0.6))
        ]
        for eta, a in ((1.4e8, 0.3), (2.8e8, 0.6)):
            for h, sign in product((2.0, 5.0, 10.0), (-1, 1)):
                tests.append(
                    (
                        "outer enriched" if sign == 1 else "outer depleted",
                        eta,
                        a,
                        64,
                        h,
                        sign,
                    )
                )
        tests.append(("rapid mix", 1.0e3, 0.45, 32, 0.0, 0))
    else:
        tests = [
            ("homogeneous", eta, a, n, 0.0, 0)
            for eta, a in ((1.4e8, 0.3), (2.8e8, 0.6))
            for n in (32, 96, 160)
        ]
        for eta, a in ((1.4e8, 0.3), (2.8e8, 0.6)):
            for h, sign in ((5.0, 1), (5.0, -1), (10.0, 1)):
                tests.append(
                    (
                        "outer enriched" if sign == 1 else "outer depleted",
                        eta,
                        a,
                        128,
                        h,
                        sign,
                    )
                )
    time0 = time.monotonic()
    raw = []
    metrics = []
    for case, eta, a, n, h, sgn in tests:
        T0 = time.monotonic()
        D = KB * T / (6 * np.pi * eta * a * 1.0e-9)
        tt, V, check = run(f, t, D, n, h, sgn)
        yhat = np.interp(t, tt, V)
        labels = dict(
            case=case,
            viscosity_Pas=eta,
            solute_radius_nm=a,
            D_m2_s=D,
            radii=n,
            shell_nm=h,
        )
        for ti, obs, calc in zip(t, y, yhat):
            raw.append(
                dict(
                    **labels,
                    t_min=ti,
                    observed=obs,
                    computed=calc,
                    signed_error=calc - obs,
                )
            )
        metrics.append(
            dict(
                **labels,
                vfr_15=np.interp(15.0, tt, V),
                vfr_200=np.interp(200.0, tt, V),
                vfr_1200=np.interp(1200.0, tt, V),
                day_rmse=float(
                    np.mean((yhat[t < 300] - y[t < 300]) ** 2) ** 0.5
                ),
                night_error=yhat[-1] - y[-1],
                **check,
                wall_s=time.monotonic() - T0,
            )
        )
        print(
            case,
            n,
            h,
            eta,
            a,
            "first/last",
            yhat[[0, -1]],
            "s",
            round(time.monotonic() - T0, 2),
            flush=True,
        )
        write(out / f"{stage}.csv", raw)
        write(out / f"{stage}-metrics.csv", metrics)
    (out / f"{stage}-runtime.json").write_text(
        json.dumps(
            dict(
                runs=len(tests),
                total_s=time.monotonic() - time0,
                gas_speed_error=check_gas(),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("pilot", "matrix", "refine"))
    p.add_argument("packet", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    campaign(a.packet, a.out, a.stage)
