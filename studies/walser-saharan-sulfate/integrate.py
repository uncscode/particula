# %%
"""Sparse Jacobian for the independent wet classes in a Particula parcel."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import bmat, csc_matrix, diags
from particula.dynamics.multivapor_parcel import (
    ParcelTendencies,
    multivapor_trajectory,
    CP,
)


def run_sparse(initial, w, times, tol=2.0e-7):
    """Advance native one-vapor mass/heat tendencies with a study Radau driver."""
    law = ParcelTendencies(initial, w, True)
    water = initial.masses[:, 0]
    scale = np.r_[initial.pressure, initial.temperature, initial.vapor, water]

    # The diagonal water block is valid at fixed gas state and temperature.
    # Totals couple classes through the three shared thermodynamic variables.
    def rhs(t, y):
        state = y * scale
        masses = initial.masses.copy()
        masses[:, 0] = state[3:]
        dp, dt, dq, flux = law.rates(state[0], state[1], state[2:3], masses)
        return np.r_[dp, dt, dq, flux[:, 0]] / scale

    def jac(t, y):
        dy = np.maximum(np.abs(y) * 1e-7, 1e-8)
        base = rhs(t, y)
        columns = []
        for j in range(3):
            changed = y.copy()
            changed[j] += dy[j]
            columns.append((rhs(t, changed) - base) / dy[j])
        changed = y.copy()
        changed[3:] += dy[3:]
        diagonal = (rhs(t, changed)[3:] - base[3:]) / dy[3:]
        dq = -initial.number * diagonal * water / initial.dry_air_mass
        top = np.stack(
            [np.zeros_like(dq), -dq * law.latent[0] / (CP * scale[1]), dq / scale[2]]
        )
        cols = np.column_stack(columns)
        return bmat(
            [
                [csc_matrix(cols[:3]), csc_matrix(top)],
                [csc_matrix(cols[3:]), diags(diagonal)],
            ],
            format="csc",
        )

    solution = solve_ivp(
        rhs,
        (0, times[-1]),
        np.ones_like(scale),
        method="Radau",
        jac=jac,
        rtol=tol,
        atol=tol * 0.001,
        t_eval=times,
        first_step=1e-4,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    state = solution.y.T * scale
    masses = np.broadcast_to(initial.masses, (len(times), *initial.masses.shape)).copy()
    masses[:, :, 0] = state[:, 3:]
    return multivapor_trajectory(
        initial, times, state[:, 0], state[:, 1], state[:, 2:3], masses, w
    )
