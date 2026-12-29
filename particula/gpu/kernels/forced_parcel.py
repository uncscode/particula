"""Water growth on packed occupied classes in a forced parcel interval.

Use the closed parcel's κ-Köhler law and transport on the supplied air
state. The caller owns stage construction, donor checks and acceptance.
"""

import math

import warp as wp

from particula.dynamics.parcel import RHO_W, WATER_FACTOR
from particula.execution._condensation_ode_kernels import (
    FloatVector,
    rk23_defect,
)
from particula.gpu.kernels.parcel import (
    KELVIN_T,
    F,
    _equilibrium_slope,
    _es,
    _growth_resistance,
    _water_drive,
)

_WATER = wp.constant(F(WATER_FACTOR))
_MASS_RATE = wp.constant(F(2 * math.pi * RHO_W))


@wp.kernel
def growth(
    water_kg: FloatVector,
    dry: FloatVector,
    wet: FloatVector,
    temp: FloatVector,
    pressure: FloatVector,
    rh: FloatVector,
    kappa: F,
    h: F,
    saturation: FloatVector,
    diffusion: FloatVector,
    conductivity: FloatVector,
    activity: FloatVector,
    kelvin: FloatVector,
    equilibrium: FloatVector,
    resistance: FloatVector,
    dr2: FloatVector,
    rate: FloatVector,
    updated: FloatVector,
):
    """Write raw growth and optionally a relaxed water proposal per class.

    Inputs use kg per particle, radii in m, K, Pa and dimensionless RH and κ.
    Output factors use Pa, m²/s, W/(m K), three ratios and s/m². Raw rates
    are m²/s and kg/s per particle, positive for condensation. For h > 0 s,
    updated holds proposed kg per particle without a dry bound. A nonpositive
    squared radius signals failure via NaN. For RK23 (h = 0), copy water.
    """
    i = wp.tid()
    r = wet[i]
    d = dry[i]
    t = temp[i]
    es = _es(t)
    drag, diff, conduction = _growth_resistance(t, pressure[i], es)
    # A carried film can be nonzero even when r and d round to the same value.
    film = water_kg[i] / _WATER
    solute = kappa * d * d * d
    length = KELVIN_T / t
    drive, aw, curvature, eq = _water_drive(film, solute, length / r, rh[i])
    raw = F(2.0) * drive / drag
    saturation[i] = es
    diffusion[i] = diff
    conductivity[i] = conduction
    activity[i] = aw
    kelvin[i] = curvature
    equilibrium[i] = eq
    resistance[i] = drag
    dr2[i] = raw
    rate[i] = _MASS_RATE * r * raw

    proposal = water_kg[i]
    if h > F(0.0):  # type: ignore[operator]  # Warp scalar comparison
        slope = _equilibrium_slope(r, film, solute, length, aw, curvature, drag)
        damping = F(1.0) + h * wp.max(slope, F(0.0))
        delta = h * raw / damping
        squared = r * r + delta
        proposal = F(wp.nan)
        # Clipping can hide a negative overflow or NaN in the slope.
        if (
            wp.isfinite(slope)
            and wp.isfinite(damping)
            and wp.isfinite(squared)
            and squared > F(0.0)
        ):
            # Factor both differences of powers to retain small increments.
            new = wp.sqrt(squared)
            dr = delta / (new + r)
            proposal = water_kg[i] + _WATER * dr * (new * new + new * r + r * r)
    updated[i] = proposal


@wp.kernel
def defect(
    k1: FloatVector,
    k2: FloatVector,
    k3: FloatVector,
    k4: FloatVector,
    h: F,
    result: FloatVector,
):
    """Write signed RK23 water defects (kg/particle) from rates and step s."""
    i = wp.tid()
    result[i] = rk23_defect(h, k1[i], k2[i], k3[i], k4[i])
