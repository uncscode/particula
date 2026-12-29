"""Carrier feedback and shared donor checks for forced parcel stages.

Each thread reduces one box in ascending packed class ID order. Counts
weight kg per particle into kg per box before division by dry air mass.
"""

import warp as wp

from particula.dynamics.parcel import LATENT, WATER_FACTOR
from particula.execution._condensation_ode_kernels import FloatVector, IntVector
from particula.gpu.kernels.parcel import F, _es

# Round the weighted terms before the compensated sums, including on CUDA.
wp.set_module_options({"enable_backward": False, "fuse_fp": False})


_WATER = wp.constant(F(WATER_FACTOR))
_MAX_RADIUS = wp.constant(F(30e-6))
_MIN_TEMP = wp.constant(F(273.15))
_MAX_TEMP = wp.constant(F(308.15))


@wp.func
def _accumulate(total: F, correction: F, term: F):
    """Add one signed class contribution with Neumaier compensation."""
    updated = total + term
    if wp.abs(total) >= wp.abs(term):  # type: ignore[operator]
        correction += (total - updated) + term
    else:
        correction += (term - updated) + total
    return updated, correction


ERRORS = {
    -1: "gross demand exceeds starting vapor",
    -2: "unresolved donor depletion",
    -3: "invalid per-particle water inventory",
    -4: "unsupported wet radius or unresolved film",
    -5: "invalid vapor or temperature after exchange",
    -6: "nonphysical air state",
    -7: "invalid RK23 error norm",
    -8: "nonfinite Warp growth or water proposal",
}


@wp.kernel
def check_growth(
    offsets: IntVector,
    counts: FloatVector,
    mass: FloatVector,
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
    status: FloatVector,
):
    """Reject an invalid stage before recording it or using its rate."""
    b = wp.tid()
    status[b] = F(0.0)
    total = F(0.0)
    correction = F(0.0)
    for i in range(offsets[b], offsets[b + 1]):  # type: ignore[operator]
        term = counts[i] * rate[i]
        if (
            not wp.isfinite(term)
            or not wp.isfinite(saturation[i])
            or not wp.isfinite(diffusion[i])
            or not wp.isfinite(conductivity[i])
            or not wp.isfinite(activity[i])
            or not wp.isfinite(kelvin[i])
            or not wp.isfinite(equilibrium[i])
            or not wp.isfinite(resistance[i])
            or resistance[i] <= F(0.0)
            or not wp.isfinite(dr2[i])
            or not wp.isfinite(rate[i])
            or not wp.isfinite(updated[i])
        ):
            status[b] = F(-8.0)
            return
        total, correction = _accumulate(total, correction, term)
    # Readback reconstructs this diagnostic for each recorded evaluation,
    # including evaluations from a step that was subsequently rejected.
    if not wp.isfinite((total + correction) / mass[b]):
        status[b] = F(-8.0)


@wp.kernel
def air(
    offsets: IntVector,
    counts: FloatVector,
    dry_r3: FloatVector,
    initial: FloatVector,
    start: FloatVector,
    water: FloatVector,
    mass: FloatVector,
    density: FloatVector,
    t_blank: FloatVector,
    q_blank: FloatVector,
    q_start: FloatVector,
    rd: F,
    rv: F,
    cp: F,
    temp: FloatVector,
    q: FloatVector,
    pressure: FloatVector,
    rh: FloatVector,
    wet: FloatVector,
    class_temp: FloatVector,
    class_pressure: FloatVector,
    class_rh: FloatVector,
    status: FloatVector,
):
    """Construct trial radii (m) and air (K, kg/kg dry, Pa, RH) per box.

    Compare gross demand to step-start vapor without credit for release.
    Apply net exchange since the interval start to the current blank.
    Negative status invalidates all outputs for the batch.
    """
    b = wp.tid()
    first = offsets[b]
    last = offsets[b + 1]  # type: ignore[operator]
    gross = F(0.0)
    gross_error = F(0.0)
    liquid = F(0.0)
    liquid_error = F(0.0)
    depleted = bool(False)
    invalid_radius = bool(False)
    for i in range(first, last):
        w = water[i]
        if not wp.isfinite(w) or w < F(0.0):
            status[b] = F(-3.0)
            return
        depleted = depleted or (w == F(0.0) and start[i] > F(0.0))
        film = w / _WATER
        radius = wp.cbrt(dry_r3[i] + film)
        # The shared donor guard has priority over radius rejection.
        invalid_radius = (
            invalid_radius
            or not wp.isfinite(radius)
            or radius > _MAX_RADIUS
            or radius < wp.cbrt(dry_r3[i])
            or (w > F(0.0) and film == F(0.0))
        )
        wet[i] = radius
        demand = wp.max(counts[i] * (w - start[i]), F(0.0))
        gross, gross_error = _accumulate(gross, gross_error, demand)
        liquid, liquid_error = _accumulate(
            liquid, liquid_error, counts[i] * (w - initial[i])
        )

    required = gross + gross_error
    available = mass[b] * q_start[b]
    if (
        not wp.isfinite(required)
        or not wp.isfinite(available)
        or required > available
    ):
        status[b] = F(-1.0)
        return
    net = liquid + liquid_error
    vapor = q_blank[b] - net / mass[b]
    if depleted or (
        required > F(0.0)
        and (required == available or required / mass[b] >= q_start[b])
    ):
        status[b] = F(-2.0)
        return

    if invalid_radius:
        status[b] = F(-4.0)
        return
    t = t_blank[b] + F(LATENT) * net / (mass[b] * cp)
    if vapor < F(0.0) or t < _MIN_TEMP or t > _MAX_TEMP:
        status[b] = F(-5.0)
        return
    p = density[b] * (rd + rv * vapor) * t
    ratio = density[b] * rv * vapor * t / _es(t)
    if (
        not wp.isfinite(vapor)
        or not wp.isfinite(t)
        or not wp.isfinite(p)
        or p <= F(0.0)
        or not wp.isfinite(ratio)
    ):
        status[b] = F(-6.0)
        return
    # Match the host order when multiple proposal checks fail.
    if required > F(0.0) and vapor == F(0.0):
        status[b] = F(-2.0)
        return
    temp[b] = t
    q[b] = vapor
    pressure[b] = p
    rh[b] = ratio
    for i in range(first, last):
        class_temp[i] = t
        class_pressure[i] = p
        class_rh[i] = ratio
    status[b] = F(0.0)


@wp.func
def _scaled(error: F, before: F, after: F, rtol: F, atol: F):
    """Prevent a nonfinite component disappearing in a maximum."""
    scale = atol + rtol * wp.max(wp.abs(before), wp.abs(after))
    value = wp.abs(error) / scale
    if (
        not wp.isfinite(before)
        or not wp.isfinite(after)
        or not wp.isfinite(value)
        or not wp.isfinite(scale)
    ):
        return F(wp.inf)
    return value


@wp.kernel
def error_norm(
    offsets: IntVector,
    counts: FloatVector,
    mass: FloatVector,
    start: FloatVector,
    candidate: FloatVector,
    q_start: FloatVector,
    q_end: FloatVector,
    temp_start: FloatVector,
    temp_end: FloatVector,
    defect: FloatVector,
    cp: F,
    rtol: F,
    atol_water: F,
    atol_q: F,
    atol_temperature: F,
    status: FloatVector,
):
    """Scale one signed RK23 defect in kg/particle, kg/kg dry and K.

    Return the maximum over all components in each box or a negative
    status for a nonfinite estimate.
    """
    b = wp.tid()
    total = F(0.0)
    correction = F(0.0)
    norm = F(0.0)
    for i in range(offsets[b], offsets[b + 1]):  # type: ignore[operator]
        total, correction = _accumulate(
            total, correction, counts[i] * defect[i]
        )
        component = _scaled(defect[i], start[i], candidate[i], rtol, atol_water)
        norm = wp.max(norm, component)
    dq = (total + correction) / mass[b]
    dt = dq * F(LATENT) / cp
    norm = wp.max(norm, _scaled(dq, q_start[b], q_end[b], rtol, atol_q))
    norm = wp.max(
        norm, _scaled(dt, temp_start[b], temp_end[b], rtol, atol_temperature)
    )
    if not wp.isfinite(norm):
        norm = F(-7.0)
    status[b] = norm
