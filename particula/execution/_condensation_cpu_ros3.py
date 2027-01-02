"""Exact analytic block-arrowhead Jacobian and Schur solver for CPU ROS2/ROS3.

Exploits the condensation coupling structure: particles in each box couple only
through their box's mapped gas species, so ``(1/(gamma*h))*I - J`` is a block
arrowhead matrix per box with ``N_active`` independent ``V x V`` particle
blocks and one ``V x V`` gas Schur complement. Reusing the batched particle
block inverses across stages avoids finite-difference RHS evaluations and
general sparse LU fill-in while preserving iterative residual refinement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from sys import float_info
from typing import Any, Callable

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import lu_solve
from scipy.linalg.lapack import dgetrf

from particula._citation_guard import unqualified
from particula.dynamics.condensation._optimized_cpu import (
    _INV_SPHERE,
    _MAX_KELVIN,
    FastCPUPlan,
    _mapped_partial_pressure,
)
from particula.dynamics.condensation.condensation_strategies import (
    MIN_PARTICLE_RADIUS_M,
    _native_pure_pressures,
    _vapor_path,
)
from particula.execution.ode import TrialDomainError
from particula.util.constants import GAS_CONSTANT

_FOUR_PI = 4.0 * math.pi
# Three rounded mantissa products per term and one subtraction can move
# the result several ulps in either direction at the float64 limit.
_RECHECK_LIMIT = float_info.max - 16 * math.ulp(float_info.max)


@dataclass(frozen=True)
class _BoxArrowheadLayout:
    """Index slice of one box's active particles and mapped gas lanes."""

    box: int
    n_active: int
    n_vol: int
    active_slots: NDArray[np.intp]
    mass_start: int
    mass_end: int
    gas_start: int
    gas_end: int
    has_gas: bool


def supports_cpu_analytic_arrowhead(plan: FastCPUPlan | None) -> bool:
    """Return True when the plan supports analytic block-arrowhead solves."""
    if plan is None:
        return False
    if plan.activity_kind not in ("ideal", "kappa"):
        return False
    if plan.is_latent_strategy:
        return False
    return True


def build_arrowhead_layouts(owner: Any) -> tuple[_BoxArrowheadLayout, ...]:
    """Map packed ODE coordinates to contiguous per-box (N_active, V) slices."""
    layouts: list[_BoxArrowheadLayout] = []
    m_cursor = 0
    g_cursor = owner._mass_count
    update_gases = bool(owner._strategy.update_gases)
    for box, pairs in enumerate(owner._maps):
        active_slots = np.flatnonzero(
            owner._base.particles.population[box] > 0.0
        )
        n_active = int(active_slots.size)
        n_vol = len(pairs)
        m_end = m_cursor + n_active * n_vol
        g_end = g_cursor + (n_vol if update_gases else 0)
        layouts.append(
            _BoxArrowheadLayout(
                box=box,
                n_active=n_active,
                n_vol=n_vol,
                active_slots=active_slots,
                mass_start=m_cursor,
                mass_end=m_end,
                gas_start=g_cursor,
                gas_end=g_end,
                has_gas=update_gases and n_vol > 0,
            )
        )
        m_cursor = m_end
        g_cursor = g_end
    return tuple(layouts)


def _scaled_derivative_term(transport, pressure, gradient, conversion):
    """Estimate a converted Jacobian term before checking its range."""
    k, ek = np.frexp(transport)
    p, ep = np.frexp(pressure)
    g, eg = np.frexp(gradient)
    m, em = np.frexp(conversion)
    return np.ldexp(k * p * g * m, ek + ep + eg + em)


def _recover_mass_derivative(transport, equilibrium):
    """Subtract two converted products on the selected Jacobian entries."""
    with np.errstate(over="ignore", invalid="ignore"):
        first = _scaled_derivative_term(*transport)
        second = _scaled_derivative_term(*equilibrium)
        result = first - second

    # Finite rounded terms can hide overflow or overflow on subtraction.
    # At the boundary check both exact products, then round only their
    # difference. Cancellation cannot rescue an out-of-range term.
    near_limit = (
        (np.abs(first) >= _RECHECK_LIMIT)
        | (np.abs(second) >= _RECHECK_LIMIT)
        | (np.abs(result) >= _RECHECK_LIMIT)
    )
    for i in np.flatnonzero(near_limit):
        try:
            a = math.prod(Fraction(float(x[i])) for x in transport)
            b = math.prod(Fraction(float(x[i])) for x in equilibrium)
        except (OverflowError, ValueError) as error:
            raise TrialDomainError(
                "nonfinite analytic condensation Jacobian"
            ) from error
        difference = a - b
        if max(abs(a), abs(b), abs(difference)) > float_info.max:
            raise TrialDomainError("nonfinite analytic condensation Jacobian")
        result[i] = float(difference)
    return result


@unqualified
def _analytic_box_blocks(  # noqa: C901
    plan: FastCPUPlan,
    box: int,
    masses_active: NDArray[np.float64],
    gas_conc: NDArray[np.float64],
    weights_active: NDArray[np.float64],
    mass_scale: NDArray[np.float64],
    gas_scale: NDArray[np.float64] | None,
    *,
    temperature: float | None = None,
    pressure: float | None = None,
    dynamic_viscosity: float | None = None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Compute scaled J_pp (N, V, V), J_pg_diag (N, V), and J_gg_diag (V,)."""
    bp = plan.boxes[box]
    n_active = masses_active.shape[0]
    n_vol = bp.targets.size
    if n_active == 0 or n_vol == 0:
        return (
            np.zeros((n_active, n_vol, n_vol), dtype=np.float64),
            np.zeros((n_active, n_vol), dtype=np.float64),
            np.zeros((n_vol,), dtype=np.float64),
        )

    temp = bp.temperature if temperature is None else float(temperature)
    pres = bp.pressure if pressure is None else float(pressure)
    if temperature is None and pressure is None and dynamic_viscosity is None:
        vapor_paths = bp.vapor_paths
        pure_vp = bp.pure_vp
    else:
        vapor_paths = _vapor_path(
            bp.vol_molar, bp.vol_diff, temp, pres, dynamic_viscosity
        )
        if temperature is not None:
            pure_vp = _native_pure_pressures(
                plan.strategy.vapor_pressure_strategy, plan.n_gas, temp
            )[bp.sources]
        else:
            pure_vp = bp.pure_vp

    rt = GAS_CONSTANT * temp
    inv_rt = 1.0 / rt
    targets = bp.targets
    mm = bp.vol_molar  # (V,)
    mm_inv_rt = mm * inv_rt  # (V,)
    vol_diff = bp.vol_diff  # (V,)

    # Geometry & d(r)/d(m_c)
    total_vol = masses_active @ plan.inv_density  # (N,)
    raw_radius = np.cbrt(total_vol * _INV_SPHERE)
    r_unclamped = raw_radius > MIN_PARTICLE_RADIUS_M
    radius = np.maximum(raw_radius, MIN_PARTICLE_RADIUS_M)
    inv_r = 1.0 / radius  # (N,)
    r_over_3vol = np.zeros_like(radius)
    np.divide(radius, 3.0 * total_vol, out=r_over_3vol, where=r_unclamped)
    # dr_dm[n, c] = (r / (3 * V)) * inv_density[targets[c]]
    dr_dm = r_over_3vol[:, None] * plan.inv_density[targets][None, :]  # (N, V)

    # Knudsen, Fuchs-Sutugin transition, K_tr and d(K_tr)/d(r)
    kn = inv_r[:, None] * vapor_paths[None, :]  # (N, V)
    a_fs = bp.a_num[None, :]  # (1, V)
    b_fs = bp.a_lin[None, :]  # (1, V)
    d_fs = kn * (kn + b_fs) + a_fs
    tr = (a_fs * (1.0 + kn)) / d_fs
    k_tr = radius[:, None] * tr * (_FOUR_PI * vol_diff)[None, :]  # (N, V)
    dt_dkn = (a_fs * (a_fs - b_fs - kn * (2.0 + kn))) / (d_fs * d_fs)
    dktr_dr = (_FOUR_PI * vol_diff)[None, :] * (tr - kn * dt_dkn)  # (N, V)

    # Surface tension sigma (N, V) and d(sigma_r)/d(m_c) (N, V, V)
    surf_rho = plan.surface_density[targets]  # (V,)
    if plan.surface_phase_index is None or plan.surface_weight_inv_ref is None:
        sigma = np.broadcast_to(
            plan.surface_tension[targets][None, :], (n_active, n_vol)
        )
        dsigma_dm = None
    else:
        phases = plan.surface_phase_index
        w_inv_ref = plan.surface_weight_inv_ref
        w_all = masses_active * w_inv_ref[None, :]  # (N, S)
        sigma = np.empty((n_active, n_vol), dtype=np.float64)
        dsigma_dm = np.zeros((n_active, n_vol, n_vol), dtype=np.float64)
        phase_cache: dict[
            int, tuple[NDArray[np.float64], NDArray[np.float64]]
        ] = {}
        for r_lane, t_r in enumerate(targets):
            pid = int(phases[t_r])
            if pid not in phase_cache:
                members = np.flatnonzero(phases == pid)
                pw = w_all[:, members]
                w_sum = np.add.reduce(pw, axis=1)
                weighted = pw @ plan.surface_tension[members]
                fallback = float(np.mean(plan.surface_tension[members]))
                sig_p = np.full(n_active, fallback, dtype=np.float64)
                np.divide(weighted, w_sum, out=sig_p, where=w_sum > 0.0)
                phase_cache[pid] = (sig_p, w_sum)
            sig_p, w_sum = phase_cache[pid]
            sigma[:, r_lane] = sig_p
            pos_w = w_sum > 0.0
            for c_lane, t_c in enumerate(targets):
                if int(phases[t_c]) == pid:
                    ds = np.zeros(n_active, dtype=np.float64)
                    np.divide(
                        (plan.surface_tension[t_c] - sig_p) * w_inv_ref[t_c],
                        w_sum,
                        out=ds,
                        where=pos_w,
                    )
                    dsigma_dm[:, r_lane, c_lane] = ds

    # Kelvin term & d(kel_r)/d(m_c)
    kel_sigma_coeff = (2.0 * mm_inv_rt / surf_rho)[None, :] * inv_r[
        :, None
    ]  # (N, V)
    kel_ratio = sigma * kel_sigma_coeff  # (N, V)
    kel_unclamped = kel_ratio < _MAX_KELVIN
    kel = np.exp(np.minimum(kel_ratio, _MAX_KELVIN))  # (N, V)
    kel_r_coeff = kel_ratio * inv_r[:, None]  # (N, V)

    # Activity & d(a_r)/d(m_c)
    inv_ref = plan.activity_inv_ref
    if inv_ref is None:
        raise ValueError("analytic arrowhead solver requires activity_inv_ref")
    total_amt = masses_active @ inv_ref  # (N,)
    inv_amt = np.zeros_like(total_amt)
    np.divide(1.0, total_amt, out=inv_amt, where=total_amt > 0.0)
    acts = (masses_active[:, targets] * inv_ref[targets][None, :]) * inv_amt[
        :, None
    ]  # (N, V)

    # Ideal derivative: da[n, r, c] = (delta_rc - a[n, r]) * inv_amt * inv_ref
    eye_v = np.eye(n_vol, dtype=np.float64)[None, :, :]
    da_dm = (eye_v - acts[:, :, None]) * (
        inv_amt[:, None] * inv_ref[targets][None, :]
    )[:, None, :]  # (N, V, V)

    if (
        plan.activity_kind == "kappa"
        and plan.kappa_inv_density is not None
        and plan.kappa_values is not None
    ):
        wi = plan.kappa_water_index
        water_lanes = np.flatnonzero(targets == wi)
        if water_lanes.size > 0:
            vols = masses_active * plan.kappa_inv_density[None, :]
            water_v = vols[:, wi]
            total_v = np.add.reduce(vols, axis=1)
            solute_v = total_v - water_v
            kappa_v = vols @ plan.kappa_values - plan.kappa_values[wi] * water_v
            water_act = np.zeros(n_active, dtype=np.float64)
            has_water = water_v > 0.0
            pure_water = has_water & (solute_v <= 0.0)
            mixed = has_water & (solute_v > 0.0)
            water_act[pure_water] = 1.0
            if np.any(mixed):
                water_act[mixed] = 1.0 / (1.0 + kappa_v[mixed] / water_v[mixed])
            denom_k = water_v + kappa_v
            # Include one-sided derivatives for dry seeds and pure water.
            valid_k = denom_k > 0.0
            inv_dk2_base = np.zeros(n_active, dtype=np.float64)
            np.divide(
                1.0,
                denom_k * denom_k,
                out=inv_dk2_base,
                where=valid_k,
            )
            for wl in water_lanes:
                acts[:, wl] = water_act
                da_dm[:, wl, :] = 0.0
                for c_lane, t_c in enumerate(targets):
                    inv_dk2 = inv_dk2_base * plan.kappa_inv_density[t_c]
                    if int(t_c) == wi:
                        da_dm[:, wl, c_lane] = kappa_v * inv_dk2
                    else:
                        da_dm[:, wl, c_lane] = (
                            -(water_v * plan.kappa_values[t_c]) * inv_dk2
                        )

    # Pressure delta
    vap = pure_vp[None, :]  # (1, V)
    equilibrium = acts * vap * kel
    partial_gas = _mapped_partial_pressure(gas_conc, bp, temp)
    delta = partial_gas[None, :] - equilibrium
    if not np.all(np.isfinite(delta)):
        delta = np.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)

    # Differentiate the activity times the Kelvin factor.
    dkel_dm = -kel_r_coeff[:, :, None] * dr_dm[:, None, :]
    if dsigma_dm is not None:
        dkel_dm = dkel_dm + kel_sigma_coeff[:, :, None] * dsigma_dm
    dkel_dm = np.where(
        kel_unclamped[:, :, None], kel[:, :, None] * dkel_dm, 0.0
    )
    dact_kel = da_dm * kel[:, :, None] + acts[:, :, None] * dkel_dm

    # Preserve ordinary rounding, including tiny transport coefficients
    # that could underflow if multiplied by M/(RT) first. Either chain
    # product can overflow before the conversion to a mass derivative.
    with np.errstate(over="ignore", invalid="ignore"):
        df_dm = (dktr_dr * delta)[:, :, None] * dr_dm[:, None, :]
        df_dm -= (k_tr * vap)[:, :, None] * dact_kel
        df_dm *= mm_inv_rt[None, :, None]
    finite = np.isfinite(df_dm)
    if not np.all(finite):
        n, r, c = np.nonzero(~finite)
        df_dm[n, r, c] = _recover_mass_derivative(
            (dktr_dr[n, r], delta[n, r], dr_dm[n, c], mm_inv_rt[r]),
            (k_tr[n, r], pure_vp[r], dact_kel[n, r, c], mm_inv_rt[r]),
        )

    # Scale J_pp[n, r, c] = df_dm[n, r, c] * scale[n, c] / scale[n, r]
    j_pp = df_dm * (mass_scale[:, None, :] / mass_scale[:, :, None])

    if gas_scale is not None:
        # Exact diagonal gas derivatives:
        # J_pg[n, r] = k_tr[n, r] * gas_scale[r] / mass_scale[n, r]
        j_pg_diag = k_tr * (gas_scale[None, :] / mass_scale)
        # J_gg[r] = -sum_n weights[n] * k_tr[n, r]
        j_gg_diag = -(weights_active @ k_tr)
    else:
        j_pg_diag = np.zeros((n_active, n_vol), dtype=np.float64)
        j_gg_diag = np.zeros((n_vol,), dtype=np.float64)

    return j_pp, j_pg_diag, j_gg_diag


def make_cpu_arrowhead_linear_solver(  # noqa: C901
    owner: Any,
) -> Callable[[float, NDArray[np.float64], float, float], tuple[Any, Any]]:
    """Build an ODEProblem.linear_solver callback for CondensationODE."""
    layouts = build_arrowhead_layouts(owner)
    plan: FastCPUPlan = owner._fast_linear_plan
    n_total = owner._scale.size

    def linear_solver(  # noqa: C901
        time: float,
        values: NDArray[np.float64],
        h: float,
        gamma: float,
    ) -> tuple[
        Callable[[NDArray[np.float64]], NDArray[np.float64]],
        Callable[[NDArray[np.float64]], NDArray[np.float64]],
    ]:
        inv_hg = 1.0 / (h * gamma)
        if not math.isfinite(inv_hg):
            raise TrialDomainError("nonfinite Rosenbrock step factor")

        physical = values * owner._scale
        unchanged = values == owner._initial_scaled
        physical[unchanged] = owner._initial_physical[unchanged]
        masses = owner._base.particles.masses.copy()
        masses[owner._mass_b, owner._mass_n, owner._mass_t] = physical[
            : owner._mass_count
        ]
        gas = owner._base.gas.concentration.copy()
        if owner._gas_b.size:
            gas[owner._gas_b, owner._gas_s] = physical[owner._mass_count :]

        temps = None
        press = None
        if owner._forcing is not None:
            temps, press = owner._eval_forcing(time)

        box_factors: list[tuple[_BoxArrowheadLayout, Any]] = []
        for lay in layouts:
            if lay.n_active == 0 or lay.n_vol == 0:
                # Without particles J = 0. Mapped gas coordinates still
                # contribute I / (h * gamma) in both solve and matvec.
                box_factors.append((lay, None))
                continue
            m_act = masses[lay.box, lay.active_slots]
            w_act = owner._weights[lay.box][lay.active_slots]
            m_scale = owner._scale[lay.mass_start : lay.mass_end].reshape(
                lay.n_active, lay.n_vol
            )
            g_scale = (
                owner._scale[lay.gas_start : lay.gas_end]
                if lay.has_gas
                else None
            )
            visc_b = (
                None
                if owner._viscosity is None
                else float(owner._viscosity[lay.box])
            )
            j_pp, j_pg_diag, j_gg_diag = _analytic_box_blocks(
                plan,
                lay.box,
                m_act,
                gas[lay.box],
                w_act,
                m_scale,
                g_scale,
                temperature=None if temps is None else float(temps[lay.box]),
                pressure=None if press is None else float(press[lay.box]),
                dynamic_viscosity=visc_b,
            )
            if not (
                np.all(np.isfinite(j_pp))
                and np.all(np.isfinite(j_pg_diag))
                and np.all(np.isfinite(j_gg_diag))
            ):
                raise TrialDomainError(
                    "nonfinite analytic condensation Jacobian"
                )

            # M_pp = (1/(h*gamma))*I - J_pp  (N, V, V)
            a_mat = -j_pp
            diag_idx = np.arange(lay.n_vol)
            a_mat[:, diag_idx, diag_idx] += inv_hg

            if lay.has_gas and g_scale is not None:
                # B = -J_pg (diagonal in V): B[n, r, r] = -j_pg_diag[n, r]
                b_diag = -j_pg_diag  # (N, V)
                # C[n, r, c] = -J_gp[n, r, c] = w * (m_scale/g_scale) * j_pp
                c_factor = w_act[:, None] * (
                    m_scale / g_scale[None, :]
                )  # (N, V)
                c_mat = c_factor[:, :, None] * j_pp  # (N, V, V)
                d_diag = inv_hg - j_gg_diag  # (V,)

                if lay.n_vol == 1:
                    a_1d = a_mat[:, 0, 0]
                    if np.any(a_1d == 0.0):
                        raise TrialDomainError(
                            "singular local condensation block"
                        )
                    inv_a = 1.0 / a_1d
                    a_inv_b = inv_a * b_diag[:, 0]
                    schur_1d = float(
                        d_diag[0] - np.dot(c_mat[:, 0, 0], a_inv_b)
                    )
                    if schur_1d == 0.0 or not math.isfinite(schur_1d):
                        raise TrialDomainError("singular Schur complement")
                    box_factors.append(
                        (
                            lay,
                            (
                                "1d",
                                a_1d,
                                inv_a,
                                b_diag[:, 0],
                                c_mat[:, 0, 0],
                                d_diag[0],
                                a_inv_b,
                                1.0 / schur_1d,
                            ),
                        )
                    )
                else:
                    # Reuse each particle inverse for the stages and the
                    # Schur complement. Right multiplication by the diagonal
                    # gas coupling B scales the columns of A⁻¹.
                    try:
                        a_inv = np.linalg.inv(a_mat)
                    except np.linalg.LinAlgError as err:
                        raise TrialDomainError(
                            "singular local condensation block"
                        ) from err
                    a_inv_b_nd = a_inv * b_diag[:, None, :]
                    schur = np.diag(d_diag) - np.einsum(
                        "nij,njk->ik", c_mat, a_inv_b_nd
                    )
                    # LAPACK reports a zero pivot directly. lu_factor only
                    # warns, which lets a singular trial reach the solve.
                    if not np.all(np.isfinite(schur)):
                        raise TrialDomainError("nonfinite Schur complement")
                    lu, piv, info = dgetrf(schur)
                    if info != 0 or not np.all(np.isfinite(lu)):
                        raise TrialDomainError("singular Schur complement")
                    schur_lu = (lu, piv)
                    box_factors.append(
                        (
                            lay,
                            (
                                "nd",
                                a_mat,
                                a_inv,
                                b_diag,
                                c_mat,
                                d_diag,
                                a_inv_b_nd,
                                schur_lu,
                            ),
                        )
                    )
            else:
                if lay.n_vol == 1:
                    a_1d = a_mat[:, 0, 0]
                    if np.any(a_1d == 0.0):
                        raise TrialDomainError(
                            "singular local condensation block"
                        )
                    box_factors.append((lay, ("1d_nogas", a_1d, 1.0 / a_1d)))
                else:
                    try:
                        a_inv = np.linalg.inv(a_mat)
                    except np.linalg.LinAlgError as err:
                        raise TrialDomainError(
                            "singular local condensation block"
                        ) from err
                    box_factors.append((lay, ("nd_nogas", a_mat, a_inv)))

        def raw_solve(rhs: NDArray[np.float64]) -> NDArray[np.float64]:
            sol = np.empty(n_total, dtype=np.float64)
            for lay, data in box_factors:
                if data is None:
                    gas_slice = slice(lay.gas_start, lay.gas_end)
                    sol[gas_slice] = rhs[gas_slice] / inv_hg
                    continue
                kind = data[0]
                bp_rhs = rhs[lay.mass_start : lay.mass_end].reshape(
                    lay.n_active, lay.n_vol
                )
                if kind == "1d":
                    _, _, inv_a, _, c_1d, _, a_inv_b, inv_s = data
                    yp = inv_a * bp_rhs[:, 0]
                    bg = rhs[lay.gas_start]
                    xg = (bg - float(np.dot(c_1d, yp))) * inv_s
                    sol[lay.mass_start : lay.mass_end] = yp - a_inv_b * xg
                    sol[lay.gas_start] = xg
                elif kind == "nd":
                    _, _, a_inv, _, c_mat, _, a_inv_b, schur_lu = data
                    yp = np.einsum("nij,nj->ni", a_inv, bp_rhs)
                    bg = rhs[lay.gas_start : lay.gas_end]
                    schur_rhs = bg - np.einsum("nij,nj->i", c_mat, yp)
                    xg = lu_solve(schur_lu, schur_rhs)
                    xp = yp - np.einsum("nij,j->ni", a_inv_b, xg)
                    sol[lay.mass_start : lay.mass_end] = xp.reshape(-1)
                    sol[lay.gas_start : lay.gas_end] = xg
                elif kind == "1d_nogas":
                    _, _, inv_a = data
                    sol[lay.mass_start : lay.mass_end] = inv_a * bp_rhs[:, 0]
                else:
                    _, _, a_inv = data
                    sol[lay.mass_start : lay.mass_end] = np.einsum(
                        "nij,nj->ni", a_inv, bp_rhs
                    ).reshape(-1)
            return sol

        def matvec(vec: NDArray[np.float64]) -> NDArray[np.float64]:
            out = np.empty(n_total, dtype=np.float64)
            for lay, data in box_factors:
                if data is None:
                    gas_slice = slice(lay.gas_start, lay.gas_end)
                    out[gas_slice] = inv_hg * vec[gas_slice]
                    continue
                kind = data[0]
                xp = vec[lay.mass_start : lay.mass_end].reshape(
                    lay.n_active, lay.n_vol
                )
                if kind == "1d":
                    _, a_1d, _, b_1d, c_1d, d_1d, _, _ = data
                    xg = vec[lay.gas_start]
                    out[lay.mass_start : lay.mass_end] = (
                        a_1d * xp[:, 0] + b_1d * xg
                    )
                    out[lay.gas_start] = (
                        float(np.dot(c_1d, xp[:, 0])) + d_1d * xg
                    )
                elif kind == "nd":
                    _, a_mat, _, b_diag, c_mat, d_diag, _, _ = data
                    xg = vec[lay.gas_start : lay.gas_end]
                    mp = (
                        np.einsum("nij,nj->ni", a_mat, xp)
                        + b_diag * xg[None, :]
                    )
                    mg = np.einsum("nij,nj->i", c_mat, xp) + d_diag * xg
                    out[lay.mass_start : lay.mass_end] = mp.reshape(-1)
                    out[lay.gas_start : lay.gas_end] = mg
                elif kind == "1d_nogas":
                    _, a_1d, _ = data
                    out[lay.mass_start : lay.mass_end] = a_1d * xp[:, 0]
                else:
                    _, a_mat, _ = data
                    out[lay.mass_start : lay.mass_end] = np.einsum(
                        "nij,nj->ni", a_mat, xp
                    ).reshape(-1)
            return out

        return raw_solve, matvec

    return linear_solver
