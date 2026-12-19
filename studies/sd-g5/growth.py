"""Continuous isothermal exchange for individual particles in a closed box.

See README.md for the illustrative SI inputs and flux equations.
"""

from dataclasses import dataclass
from math import pi, sqrt

import numpy as np
from scipy.constants import R
from scipy.integrate import solve_ivp

TEMPERATURE = 293.0
PRESSURE = 101325.0
VISCOSITY = 1.8126042751588682e-5
DENSITY = np.array([1400.0, 1800.0, 1200.0])
MOLAR_MASS = np.array([0.100, 0.200, 0.150])
TENSION = 0.035
DIFFUSIVITY = 7e-6
SATURATION = 0.01 * MOLAR_MASS[2] / (R * TEMPERATURE)
VAPOR_PATH = (
    VISCOSITY / PRESSURE * sqrt(pi * R * TEMPERATURE / (2 * MOLAR_MASS[2]))
)


def wet_flux(time_s, cores_kg, condensate_kg, vapor_kg_m3):
    """Return kg/s per member at the current composition, positive inward."""
    mass = np.column_stack((cores_kg, condensate_kg))
    radius = np.cbrt(3 * (mass / DENSITY).sum(axis=1) / (4 * pi))
    moles = mass / MOLAR_MASS
    activity = moles[:, 2] / moles.sum(axis=1)
    kelvin_length = 2 * TENSION * MOLAR_MASS[2] / (DENSITY[2] * R * TEMPERATURE)
    surface = SATURATION * activity * np.exp(kelvin_length / radius)
    kn = VAPOR_PATH / radius
    transition = 0.75 * (1 + kn) / (kn**2 + 1.283 * kn + 0.75)
    return 4 * pi * radius * DIFFUSIVITY * transition * (vapor_kg_m3 - surface)


def _check_reservoirs(values):
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected finite, nonnegative reservoirs")


def _check_phase(measured, rounding, uptake, release, *, prior_gross=0.0):
    net = uptake - release
    tolerance = 1e-9 * (uptake + release)
    # After a restart, use earlier exchange only to assess the sign
    # of transfers within the interval's rounding allowance.
    direction_limit = tolerance + min(rounding, 1e-9 * prior_gross)
    if (
        not np.isfinite([measured, rounding, uptake, release]).all()
        or abs(measured - net) > tolerance + rounding
        or (net > direction_limit and measured <= 0)
        or (net < -direction_limit and measured >= 0)
    ):
        raise ArithmeticError("Unresolved exchange budget")


def _check_budget(history, lane, volume, *, prior_gross):
    """Check both phase changes and return their rounding allowances in kg."""
    allowances = []
    # Each accepted addition rounds the new reservoir to half an ulp.
    # Account for these roundings separately in each phase, excluding inert gas.
    for reservoirs, scale in ((history[:-4], 1.0), (history[lane], -volume)):
        measured = scale * (reservoirs[..., -1] - reservoirs[..., 0]).sum()
        rounding = 0.5 * abs(scale) * np.spacing(reservoirs[..., 1:]).sum()
        _check_phase(
            measured, rounding, *history[-2:, -1], prior_gross=prior_gross
        )
        allowances.append(rounding)
    return np.array(allowances)


@dataclass(frozen=True)
class Chamber:
    """Fixed core masses (N × 2 kg), air volume and condensate gas index."""

    cores_kg: np.ndarray
    volume_m3: float
    vapor_lane: int

    def __post_init__(self):
        """Require a nonvolatile core in each neutral unit-weight member."""
        cores = np.array(self.cores_kg, dtype=float, copy=True)
        if cores.ndim != 2 or cores.shape[1] != 2 or not len(cores):
            raise ValueError("Expected two core materials per member")
        _check_reservoirs(cores)
        if not cores.any(axis=1).all():
            raise ValueError("Member without a core")
        if not np.isfinite(self.volume_m3) or self.volume_m3 <= 0:
            raise ValueError("Expected a finite positive volume")
        if type(self.vapor_lane) is not int or self.vapor_lane not in (0, 1):
            raise ValueError("Expected vapor lane 0 or 1")
        cores.flags.writeable = False
        object.__setattr__(self, "cores_kg", cores)

    def rhs(self, time_s, state, flux=wet_flux):
        """Differentiate [N condensates (kg), two gases (kg/m³), U, E (kg)]."""
        if state.shape != (len(self.cores_kg) + 4,):
            raise ValueError("Wrong growth state shape")
        _check_reservoirs(state[:-2])
        lane = len(self.cores_kg) + self.vapor_lane
        rates = np.asarray(
            flux(time_s, self.cores_kg, state[:-4], state[lane]), dtype=float
        )
        if rates.shape != state[:-4].shape or not np.isfinite(rates).all():
            raise ValueError("Expected a finite flux for each member")
        change = np.zeros_like(state, dtype=float)
        change[:-4] = rates
        change[lane] = -rates.sum() / self.volume_m3
        change[-2] = rates[rates > 0].sum()
        change[-1] = -rates[rates < 0].sum()
        return change

    def grow(
        self, condensate_kg, gas_kg_m3, duration_s, *, rtol=1e-11, flux=wet_flux
    ):
        """Return the final RHS state after synchronous growth from U = E = 0.

        A custom flux has the wet_flux signature. Fail on invalid reservoirs,
        solver failure or unresolved exchange. Inputs remain caller-owned.
        """
        solution = self._solve(condensate_kg, gas_kg_m3, duration_s, rtol, flux)
        return self._accepted(solution)[0]

    def _solve(
        self, condensate_kg, gas_kg_m3, duration_s, rtol, flux, *, dense=False
    ):
        """Optionally interpolate physical reservoirs for hazard quadrature."""
        n = len(self.cores_kg)
        if np.shape(condensate_kg) != (n,) or np.shape(gas_kg_m3) != (2,):
            raise ValueError("Expected one condensate per member and two gases")
        if not np.isfinite(duration_s) or duration_s <= 0:
            raise ValueError("Expected a finite positive duration")
        if not np.isfinite(rtol) or not 0 < rtol < 1:
            raise ValueError("Expected a relative tolerance between 0 and 1")
        start = np.concatenate((condensate_kg, gas_kg_m3, [0, 0]), dtype=float)
        _check_reservoirs(start)
        lane = n + self.vapor_lane
        inventory = start[:-4].sum() + self.volume_m3 * start[lane]
        # Set absolute tolerances in mass units, independent of the inert gas.
        atol = np.full_like(start, rtol * 1e-5 * inventory + 1e-40)
        atol[-4:-2] /= self.volume_m3
        # RK23 uses nonnegative weights for every accepted update, so
        # gross uptake and release cannot run backward at a flux reversal.
        solution = solve_ivp(
            self.rhs,
            (0, duration_s),
            start,
            args=(flux,),
            method="RK23",
            dense_output=dense,
            rtol=rtol,
            atol=atol,
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        return solution

    def _accepted(self, solution, *, prior_gross=0.0):
        """Audit gross transfers only on the committed accepted steps."""
        lane = len(self.cores_kg) + self.vapor_lane
        _check_reservoirs(solution.y)
        if (np.diff(solution.y[-2:]) < 0).any():
            raise ArithmeticError("Gross transfers decreased")
        rounding = _check_budget(
            solution.y, lane, self.volume_m3, prior_gross=prior_gross
        )
        return solution.y[:, -1].copy(), rounding
