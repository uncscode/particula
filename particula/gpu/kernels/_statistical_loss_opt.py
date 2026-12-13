"""Optimized device kernels for resident statistical wall loss and dilution.

Provides per-box gas transport reuse, fast Chebyshev/series Debye evaluation,
single-slip spherical wall loss, specialized dilution/spherical/general fused
expected survival, and block-cooperative sink reduction for
``algorithm_mode="optimized"`` while remaining portable across CUDA and Warp
CPU and compatible with CUDA graph capture.
"""

# mypy: disable-error-code="valid-type"

import math
from typing import no_type_check

import warp as wp

from particula.gpu.kernels import _statistical_loss as slk
from particula.gpu.properties.gas_properties import (
    dynamic_viscosity_wp,
    molecule_mean_free_path_wp,
)
from particula.gpu.properties.particle_properties import (
    cunningham_slip_correction_wp,
)
from particula.util.constants import STANDARD_GRAVITY

wp.set_module_options({"enable_backward": False})

BLOCK_DIM = 256

_PI = wp.constant(wp.float64(math.pi))
_PI_SQ_6 = wp.constant(wp.float64(math.pi * math.pi / 6.0))
_GRAVITY = wp.constant(wp.float64(STANDARD_GRAVITY))
_TWO_NINTHS_G = wp.constant(wp.float64((2.0 / 9.0) * STANDARD_GRAVITY))
_SIX_PI = wp.constant(wp.float64(6.0 * math.pi))
_MIN_NORMAL = wp.constant(wp.float64(2.2250738585072014e-308))

# Degree-16 Chebyshev coefficients for x * D_1(x) on [1, 4] (max rel err 3e-15).
_DC0 = wp.constant(wp.float64(1.2570647515816527))
_DC1 = wp.constant(wp.float64(0.37446027824477957))
_DC2 = wp.constant(wp.float64(-0.09096900267487781))
_DC3 = wp.constant(wp.float64(0.013067378566162231))
_DC4 = wp.constant(wp.float64(-0.001053597660884334))
_DC5 = wp.constant(wp.float64(1.665186632172421e-05))
_DC6 = wp.constant(wp.float64(6.2214969214074786e-06))
_DC7 = wp.constant(wp.float64(-5.895291084843728e-07))
_DC8 = wp.constant(wp.float64(-1.2753732380866299e-08))
_DC9 = wp.constant(wp.float64(6.430224473571509e-09))
_DC10 = wp.constant(wp.float64(-3.433049407465768e-10))
_DC11 = wp.constant(wp.float64(-3.856597806705443e-11))
_DC12 = wp.constant(wp.float64(6.2828680376768744e-12))
_DC13 = wp.constant(wp.float64(-6.800273955413906e-14))
_DC14 = wp.constant(wp.float64(-6.048675297343223e-14))
_DC15 = wp.constant(wp.float64(5.006073603076362e-15))
_DC16 = wp.constant(wp.float64(-3.276041128737221e-16))

# Exact FP64 Bernoulli and tail-series constants (evaluated in Python fp64).
_DB2 = wp.constant(wp.float64(1.0 / 36.0))
_DB4 = wp.constant(wp.float64(-1.0 / 3600.0))
_DB6 = wp.constant(wp.float64(1.0 / 211680.0))
_DB8 = wp.constant(wp.float64(-1.0 / 10886400.0))
_DB10 = wp.constant(wp.float64(1.0 / 526901760.0))
_DB12 = wp.constant(wp.float64(-691.0 / 16999766784000.0))
_DB14 = wp.constant(wp.float64(7.0 / 7846048170000.0))
_INV_4 = wp.constant(wp.float64(1.0 / 4.0))
_INV_9 = wp.constant(wp.float64(1.0 / 9.0))
_INV_16 = wp.constant(wp.float64(1.0 / 16.0))
_INV_25 = wp.constant(wp.float64(1.0 / 25.0))
_INV_36 = wp.constant(wp.float64(1.0 / 36.0))
_INV_49 = wp.constant(wp.float64(1.0 / 49.0))
_INV_64 = wp.constant(wp.float64(1.0 / 64.0))
_INV_81 = wp.constant(wp.float64(1.0 / 81.0))
_INV_100 = wp.constant(wp.float64(1.0 / 100.0))
_INV_121 = wp.constant(wp.float64(1.0 / 121.0))


@no_type_check
@wp.func
def _debye_1_fast_wp(x: wp.float64) -> wp.float64:
    """Fast register-lean first Debye function D_1(x) accurate to < 4e-15."""
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    if x == zero:
        return one
    if not wp.isfinite(x) or x < zero:
        return zero
    if x <= one:
        x2 = x * x
        even = _DB14 * x2 + _DB12
        even = even * x2 + _DB10
        even = even * x2 + _DB8
        even = even * x2 + _DB6
        even = even * x2 + _DB4
        even = even * x2 + _DB2
        return one - wp.float64(0.25) * x + x2 * even
    if x >= wp.float64(4.0):
        e = wp.exp(-x)
        if x >= wp.float64(20.0):
            return (_PI_SQ_6 - (x + one) * e) / x
        # Exact 1-exp tail series: sum_{k=1}^{11} (k*x + 1)/k^2 * e^k
        ek = e
        tail = (x + one) * ek
        ek *= e
        tail += (wp.float64(2.0) * x + one) * _INV_4 * ek
        ek *= e
        tail += (wp.float64(3.0) * x + one) * _INV_9 * ek
        ek *= e
        tail += (wp.float64(4.0) * x + one) * _INV_16 * ek
        ek *= e
        tail += (wp.float64(5.0) * x + one) * _INV_25 * ek
        ek *= e
        tail += (wp.float64(6.0) * x + one) * _INV_36 * ek
        ek *= e
        tail += (wp.float64(7.0) * x + one) * _INV_49 * ek
        ek *= e
        tail += (wp.float64(8.0) * x + one) * _INV_64 * ek
        ek *= e
        tail += (wp.float64(9.0) * x + one) * _INV_81 * ek
        ek *= e
        tail += (wp.float64(10.0) * x + one) * _INV_100 * ek
        ek *= e
        tail += (wp.float64(11.0) * x + one) * _INV_121 * ek
        return (_PI_SQ_6 - tail) / x
    # Clenshaw Chebyshev evaluation of x * D_1(x) on [1, 4] (0 exp calls!)
    u = (wp.float64(2.0) * x - wp.float64(5.0)) / wp.float64(3.0)
    u2 = wp.float64(2.0) * u
    b1 = _DC16
    b2 = zero
    b0 = u2 * b1 - b2 + _DC15
    b2 = b1
    b1 = b0
    b0 = u2 * b1 - b2 + _DC14
    b2 = b1
    b1 = b0
    b0 = u2 * b1 - b2 + _DC13
    b2 = b1
    b1 = b0
    b0 = u2 * b1 - b2 + _DC12
    b2 = b1
    b1 = b0
    b0 = u2 * b1 - b2 + _DC11
    b2 = b1
    b1 = b0
    b0 = u2 * b1 - b2 + _DC10
    b2 = b1
    b1 = b0
    b0 = u2 * b1 - b2 + _DC9
    b2 = b1
    b1 = b0
    b0 = u2 * b1 - b2 + _DC8
    b2 = b1
    b1 = b0
    b0 = u2 * b1 - b2 + _DC7
    b2 = b1
    b1 = b0
    b0 = u2 * b1 - b2 + _DC6
    b2 = b1
    b1 = b0
    b0 = u2 * b1 - b2 + _DC5
    b2 = b1
    b1 = b0
    b0 = u2 * b1 - b2 + _DC4
    b2 = b1
    b1 = b0
    b0 = u2 * b1 - b2 + _DC3
    b2 = b1
    b1 = b0
    b0 = u2 * b1 - b2 + _DC2
    b2 = b1
    b1 = b0
    b0 = u2 * b1 - b2 + _DC1
    b2 = b1
    b1 = b0
    xd1 = u * b1 - b2 + _DC0
    return xd1 / x


@no_type_check
@wp.func
def _spherical_wall_rate_fast(
    eddy: wp.float64,
    radius: wp.float64,
    density: wp.float64,
    temperature: wp.float64,
    chamber_radius: wp.float64,
    viscosity: wp.float64,
    path: wp.float64,
) -> wp.float64:
    """Single-slip spherical wall loss rate reusing Cc/mu and fast Debye."""
    zero = wp.float64(0.0)
    if (
        not wp.isfinite(radius)
        or radius <= zero
        or not wp.isfinite(density)
        or density <= zero
        or not wp.isfinite(viscosity)
        or viscosity <= zero
        or not wp.isfinite(path)
        or path <= zero
    ):
        return zero
    kn = path / radius
    slip = cunningham_slip_correction_wp(kn)
    slip_over_mu = slip / viscosity
    diff = (
        slk._BOLTZMANN_CONSTANT
        * temperature
        * slip_over_mu
        / (_SIX_PI * radius)
    )
    vs = _TWO_NINTHS_G * (radius * radius) * density * slip_over_mu
    if not wp.isfinite(vs) or vs < _MIN_NORMAL:
        vs = zero
    sed_term = (wp.float64(3.0) * vs) / (wp.float64(4.0) * chamber_radius)
    if eddy <= zero or diff <= zero:
        return sed_term
    tscale = wp.sqrt(eddy * diff)
    if tscale <= zero:
        return sed_term
    d_arg = (_PI * vs) / (wp.float64(2.0) * tscale)
    return (
        wp.float64(6.0) * tscale / (_PI * chamber_radius)
    ) * _debye_1_fast_wp(d_arg) + sed_term


@no_type_check
@wp.kernel
def validate_tp_only(
    temperature: wp.array(dtype=wp.float64),
    pressure: wp.array(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
):
    """Validate parcel temperature and pressure without air transport."""
    box = wp.tid()
    t = temperature[box]
    p = pressure[box]
    if (
        not wp.isfinite(t)
        or not wp.isfinite(p)
        or t <= wp.float64(0.0)
        or p <= wp.float64(0.0)
    ):
        wp.atomic_min(status, box, -1)


@no_type_check
@wp.kernel
def loss_gas_transport(
    temperature: wp.array(dtype=wp.float64),
    pressure: wp.array(dtype=wp.float64),
    gas_transport: wp.array2d(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
):
    """Validate parcel temperature/pressure and compute viscosity and mfp."""
    box = wp.tid()
    t = temperature[box]
    p = pressure[box]
    if (
        not wp.isfinite(t)
        or not wp.isfinite(p)
        or t <= wp.float64(0.0)
        or p <= wp.float64(0.0)
    ):
        wp.atomic_min(status, box, -1)
        return
    mu = dynamic_viscosity_wp(
        t,
        slk._REF_VISCOSITY_AIR_STP,
        slk._REF_TEMPERATURE_STP,
        slk._SUTHERLAND_CONSTANT,
    )
    mfp = molecule_mean_free_path_wp(
        slk._MOLECULAR_WEIGHT_AIR, t, p, mu, slk._GAS_CONSTANT
    )
    gas_transport[box, 0] = mu
    gas_transport[box, 1] = mfp


@no_type_check
@wp.func
def _wall_rate_from_gas(
    chamber: slk.Chamber,
    temperature: wp.float64,
    viscosity: wp.float64,
    path: wp.float64,
    radius: wp.float64,
    density: wp.float64,
    charge: wp.float64,
):
    """Evaluate wet-member wall coefficient (s⁻¹) reusing parcel gas state."""
    if (
        chamber.charged == 0
        and chamber.field != wp.float64(0.0)
        and charge != wp.float64(0.0)
    ):
        return slk.coupled_wall_loss_coefficient_from_transport_wp(
            chamber.eddy,
            radius,
            density,
            temperature,
            viscosity,
            path,
            charge,
            chamber.field,
            chamber.kind - 1,
            chamber.radius,
            chamber.length,
            chamber.width,
            chamber.height,
        )
    coefficient = wp.float64(0.0)
    if chamber.kind == 1:
        coefficient = _spherical_wall_rate_fast(
            chamber.eddy,
            radius,
            density,
            temperature,
            chamber.radius,
            viscosity,
            path,
        )
    else:
        coefficient = slk.rectangle_wall_loss_coefficient_from_transport_wp(
            chamber.eddy,
            radius,
            density,
            temperature,
            chamber.length,
            chamber.width,
            chamber.height,
            viscosity,
            path,
            slk._BOLTZMANN_CONSTANT,
        )
    if chamber.charged != 0 and charge != wp.float64(0.0):
        image = slk._image_charge_enhancement_wp(
            radius,
            charge,
            temperature,
            slk._ELEMENTARY_CHARGE_VALUE,
            slk._ELECTRIC_PERMITTIVITY,
            slk._BOLTZMANN_CONSTANT,
        )
        drift = slk._electric_field_drift_from_viscosity_wp(
            radius,
            charge,
            chamber.field,
            chamber.scale,
            slk._ELEMENTARY_CHARGE_VALUE,
            viscosity,
        )
        coefficient = slk._combine_charged_wall_loss_coefficient_wp(
            coefficient, image, drift
        )
    return coefficient


@no_type_check
@wp.kernel
def integrated_loss_from_gas(
    chamber: slk.Chamber,
    temperature: wp.array(dtype=wp.float64),
    gas_transport: wp.array2d(dtype=wp.float64),
    radius: wp.array2d(dtype=wp.float64),
    density: wp.array2d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.int64),
    count: wp.array2d(dtype=wp.float64),
    duration: wp.float64,
    depth: wp.array2d(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
):
    """Evaluate integrated loss for each live flank using cached parcel gas."""
    box, slot = wp.tid()
    if status[box] != 0:
        return
    rate = chamber.coefficient
    if chamber.kind != 0 and count[box, slot] > wp.float64(0.0):
        rate = _wall_rate_from_gas(
            chamber,
            temperature[box],
            gas_transport[box, 0],
            gas_transport[box, 1],
            radius[box, slot],
            density[box, slot],
            wp.float64(charge[box, slot]),
        )
    if not wp.isfinite(rate) or rate < wp.float64(0.0):
        wp.atomic_min(status, box, -2)
        return
    depth[box, slot] = rate * duration


@no_type_check
@wp.kernel
def fused_dilution_expected_loss(
    count: wp.array2d(dtype=wp.float64),
    depth_val: wp.float64,
    survival_factor: wp.float64,
    survivors: wp.array2d(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
):
    """Register-lean expected dilution using precomputed exp(-k * dt)."""
    box, slot = wp.tid()
    if status[box] != 0:
        return
    c = count[box, slot]
    if c <= wp.float64(0.0):
        survivors[box, slot] = wp.float64(0.0)
        return
    if wp.isnan(depth_val) or depth_val < wp.float64(0.0):
        wp.atomic_min(status, box, -2)
        return
    if depth_val == wp.float64(0.0):
        survivors[box, slot] = c
    elif depth_val > wp.float64(700.0):
        survivors[box, slot] = slk._attenuate(c, depth_val)
    else:
        survivors[box, slot] = c * survival_factor


@no_type_check
@wp.kernel
def fused_spherical_neutral_expected_loss(
    eddy: wp.float64,
    chamber_radius: wp.float64,
    temperature: wp.array(dtype=wp.float64),
    gas_transport: wp.array2d(dtype=wp.float64),
    radius: wp.array2d(dtype=wp.float64),
    density: wp.array2d(dtype=wp.float64),
    count: wp.array2d(dtype=wp.float64),
    duration: wp.float64,
    survivors: wp.array2d(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
):
    """Register-lean expected neutral spherical wall loss kernel."""
    box, slot = wp.tid()
    if status[box] != 0:
        return
    c = count[box, slot]
    if c <= wp.float64(0.0):
        survivors[box, slot] = wp.float64(0.0)
        return
    rate = _spherical_wall_rate_fast(
        eddy,
        radius[box, slot],
        density[box, slot],
        temperature[box],
        chamber_radius,
        gas_transport[box, 0],
        gas_transport[box, 1],
    )
    if not wp.isfinite(rate) or rate < wp.float64(0.0):
        wp.atomic_min(status, box, -2)
        return
    survivors[box, slot] = slk._attenuate(c, rate * duration)


@no_type_check
@wp.kernel
def fused_expected_loss(
    chamber: slk.Chamber,
    temperature: wp.array(dtype=wp.float64),
    gas_transport: wp.array2d(dtype=wp.float64),
    radius: wp.array2d(dtype=wp.float64),
    density: wp.array2d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.int64),
    count: wp.array2d(dtype=wp.float64),
    duration: wp.float64,
    survivors: wp.array2d(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
):
    """Evaluate loss rate and apply expected survival in a single fused pass."""
    box, slot = wp.tid()
    if status[box] != 0:
        return
    c = count[box, slot]
    if c <= wp.float64(0.0):
        survivors[box, slot] = wp.float64(0.0)
        return
    rate = chamber.coefficient
    if chamber.kind != 0:
        rate = _wall_rate_from_gas(
            chamber,
            temperature[box],
            gas_transport[box, 0],
            gas_transport[box, 1],
            radius[box, slot],
            density[box, slot],
            wp.float64(charge[box, slot]),
        )
    if not wp.isfinite(rate) or rate < wp.float64(0.0):
        wp.atomic_min(status, box, -2)
        return
    survivors[box, slot] = slk._attenuate(c, rate * duration)


@no_type_check
@wp.kernel
def validate_tp_and_init_sink(
    temperature: wp.array(dtype=wp.float64),
    pressure: wp.array(dtype=wp.float64),
    sink: wp.array2d(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
):
    """Validate T/P and initialize sink accumulator row for fused reduction."""
    box = wp.tid()
    n_cols = sink.shape[1]
    for k in range(n_cols - 1):
        sink[box, k] = wp.float64(0.0)
    sink[box, n_cols - 1] = wp.float64(wp.inf)
    t = temperature[box]
    p = pressure[box]
    if (
        not wp.isfinite(t)
        or not wp.isfinite(p)
        or t <= wp.float64(0.0)
        or p <= wp.float64(0.0)
    ):
        wp.atomic_min(status, box, -1)


@no_type_check
@wp.kernel
def loss_gas_transport_and_init_sink(
    temperature: wp.array(dtype=wp.float64),
    pressure: wp.array(dtype=wp.float64),
    gas_transport: wp.array2d(dtype=wp.float64),
    sink: wp.array2d(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
):
    """Validate T/P, compute air transport, and initialize sink row."""
    box = wp.tid()
    n_cols = sink.shape[1]
    for k in range(n_cols - 1):
        sink[box, k] = wp.float64(0.0)
    sink[box, n_cols - 1] = wp.float64(wp.inf)
    t = temperature[box]
    p = pressure[box]
    if (
        not wp.isfinite(t)
        or not wp.isfinite(p)
        or t <= wp.float64(0.0)
        or p <= wp.float64(0.0)
    ):
        wp.atomic_min(status, box, -1)
        return
    mu = dynamic_viscosity_wp(
        t,
        slk._REF_VISCOSITY_AIR_STP,
        slk._REF_TEMPERATURE_STP,
        slk._SUTHERLAND_CONSTANT,
    )
    mfp = molecule_mean_free_path_wp(
        slk._MOLECULAR_WEIGHT_AIR, t, p, mu, slk._GAS_CONSTANT
    )
    gas_transport[box, 0] = mu
    gas_transport[box, 1] = mfp


@no_type_check
@wp.kernel
def fused_dilution_expected_loss_and_sink_tiled(  # noqa: C901
    count: wp.array2d(dtype=wp.float64),
    mass: wp.array3d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.int64),
    depth_val: wp.float64,
    survival_factor: wp.float64,
    n_blks: wp.int32,
    survivors: wp.array2d(dtype=wp.float64),
    sink: wp.array2d(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
):
    """Fused grid-stride expected dilution and single-pass sink reduction."""
    box, blk, tid = wp.tid()
    entry_status = wp.tile_sum(
        wp.tile(status[box] if tid == 0 else wp.int32(0))
    )[0]
    if entry_status != 0:
        return
    bdim = wp.block_dim()
    n = count.shape[1]
    n_sp = mass.shape[2]
    stride = n_blks * bdim
    zero = wp.float64(0.0)
    rem_num = zero
    rem_chg = zero
    ms0 = zero
    ms1 = zero
    ms2 = zero
    ms3 = zero
    smallest_loc = wp.float64(wp.inf)
    bad = int(0)
    slot = blk * bdim + tid
    while slot < n:
        c = count[box, slot]
        if c <= zero:
            survivors[box, slot] = zero
        elif wp.isnan(depth_val) or depth_val < zero:
            bad = 1
        else:
            if depth_val == zero:
                s = c
            elif depth_val > wp.float64(700.0):
                s = slk._attenuate(c, depth_val)
            else:
                s = c * survival_factor
            survivors[box, slot] = s
            w = c - s
            if w != zero:
                rem_num += w
                rem_chg += w * wp.float64(charge[box, slot])
                if n_sp >= 1:
                    ms0 += w * mass[box, slot, 0]
                if n_sp >= 2:
                    ms1 += w * mass[box, slot, 1]
                if n_sp >= 3:
                    ms2 += w * mass[box, slot, 2]
                if n_sp >= 4:
                    ms3 += w * mass[box, slot, 3]
            if s > zero and s < smallest_loc:
                smallest_loc = s
        slot += stride
    if bad != 0:
        wp.atomic_min(status, box, -2)
    b_num = wp.tile_sum(wp.tile(rem_num))[0]
    b_chg = wp.tile_sum(wp.tile(rem_chg))[0]
    b_min = wp.tile_min(wp.tile(smallest_loc))[0]
    b_m0 = wp.tile_sum(wp.tile(ms0))[0]
    b_m1 = wp.tile_sum(wp.tile(ms1))[0]
    b_m2 = wp.tile_sum(wp.tile(ms2))[0]
    b_m3 = wp.tile_sum(wp.tile(ms3))[0]
    if tid == 0:
        if (
            not wp.isfinite(b_num)
            or not wp.isfinite(b_chg)
            or not wp.isfinite(b_m0)
            or not wp.isfinite(b_m1)
            or not wp.isfinite(b_m2)
            or not wp.isfinite(b_m3)
        ):
            wp.atomic_min(status, box, -5)
        if b_num != zero:
            wp.atomic_add(sink, box, 0, b_num)
        if n_sp >= 1 and b_m0 != zero:
            wp.atomic_add(sink, box, 1, b_m0)
        if n_sp >= 2 and b_m1 != zero:
            wp.atomic_add(sink, box, 2, b_m1)
        if n_sp >= 3 and b_m2 != zero:
            wp.atomic_add(sink, box, 3, b_m2)
        if n_sp >= 4 and b_m3 != zero:
            wp.atomic_add(sink, box, 4, b_m3)
        if b_chg != zero:
            wp.atomic_add(sink, box, n_sp + 1, b_chg)
        if wp.isfinite(b_min):
            wp.atomic_min(sink, box, n_sp + 2, b_min)
    for sp in range(4, n_sp):
        ms_loc = zero
        slot = blk * bdim + tid
        while slot < n:
            w = count[box, slot] - survivors[box, slot]
            if w != zero:
                ms_loc += w * mass[box, slot, sp]
            slot += stride
        b_ms = wp.tile_sum(wp.tile(ms_loc))[0]
        if tid == 0:
            if not wp.isfinite(b_ms):
                wp.atomic_min(status, box, -5)
            elif b_ms != zero:
                wp.atomic_add(sink, box, sp + 1, b_ms)


@no_type_check
@wp.kernel
def fused_spherical_neutral_expected_loss_and_sink_tiled(  # noqa: C901
    eddy: wp.float64,
    chamber_radius: wp.float64,
    temperature: wp.array(dtype=wp.float64),
    gas_transport: wp.array2d(dtype=wp.float64),
    radius: wp.array2d(dtype=wp.float64),
    density: wp.array2d(dtype=wp.float64),
    count: wp.array2d(dtype=wp.float64),
    mass: wp.array3d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.int64),
    duration: wp.float64,
    n_blks: wp.int32,
    survivors: wp.array2d(dtype=wp.float64),
    sink: wp.array2d(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
):
    """Fused grid-stride spherical wall loss and single-pass sink reduction."""
    box, blk, tid = wp.tid()
    entry_status = wp.tile_sum(
        wp.tile(status[box] if tid == 0 else wp.int32(0))
    )[0]
    if entry_status != 0:
        return
    bdim = wp.block_dim()
    n = count.shape[1]
    n_sp = mass.shape[2]
    stride = n_blks * bdim
    zero = wp.float64(0.0)
    temp = temperature[box]
    mu = gas_transport[box, 0]
    mfp = gas_transport[box, 1]
    rem_num = zero
    rem_chg = zero
    ms0 = zero
    ms1 = zero
    ms2 = zero
    ms3 = zero
    smallest_loc = wp.float64(wp.inf)
    bad = int(0)
    slot = blk * bdim + tid
    while slot < n:
        c = count[box, slot]
        if c <= zero:
            survivors[box, slot] = zero
        else:
            rate = _spherical_wall_rate_fast(
                eddy,
                radius[box, slot],
                density[box, slot],
                temp,
                chamber_radius,
                mu,
                mfp,
            )
            if not wp.isfinite(rate) or rate < zero:
                bad = 1
            else:
                s = slk._attenuate(c, rate * duration)
                survivors[box, slot] = s
                w = c - s
                if w != zero:
                    rem_num += w
                    rem_chg += w * wp.float64(charge[box, slot])
                    if n_sp >= 1:
                        ms0 += w * mass[box, slot, 0]
                    if n_sp >= 2:
                        ms1 += w * mass[box, slot, 1]
                    if n_sp >= 3:
                        ms2 += w * mass[box, slot, 2]
                    if n_sp >= 4:
                        ms3 += w * mass[box, slot, 3]
                if s > zero and s < smallest_loc:
                    smallest_loc = s
        slot += stride
    if bad != 0:
        wp.atomic_min(status, box, -2)
    b_num = wp.tile_sum(wp.tile(rem_num))[0]
    b_chg = wp.tile_sum(wp.tile(rem_chg))[0]
    b_min = wp.tile_min(wp.tile(smallest_loc))[0]
    b_m0 = wp.tile_sum(wp.tile(ms0))[0]
    b_m1 = wp.tile_sum(wp.tile(ms1))[0]
    b_m2 = wp.tile_sum(wp.tile(ms2))[0]
    b_m3 = wp.tile_sum(wp.tile(ms3))[0]
    if tid == 0:
        if (
            not wp.isfinite(b_num)
            or not wp.isfinite(b_chg)
            or not wp.isfinite(b_m0)
            or not wp.isfinite(b_m1)
            or not wp.isfinite(b_m2)
            or not wp.isfinite(b_m3)
        ):
            wp.atomic_min(status, box, -5)
        if b_num != zero:
            wp.atomic_add(sink, box, 0, b_num)
        if n_sp >= 1 and b_m0 != zero:
            wp.atomic_add(sink, box, 1, b_m0)
        if n_sp >= 2 and b_m1 != zero:
            wp.atomic_add(sink, box, 2, b_m1)
        if n_sp >= 3 and b_m2 != zero:
            wp.atomic_add(sink, box, 3, b_m2)
        if n_sp >= 4 and b_m3 != zero:
            wp.atomic_add(sink, box, 4, b_m3)
        if b_chg != zero:
            wp.atomic_add(sink, box, n_sp + 1, b_chg)
        if wp.isfinite(b_min):
            wp.atomic_min(sink, box, n_sp + 2, b_min)
    for sp in range(4, n_sp):
        ms_loc = zero
        slot = blk * bdim + tid
        while slot < n:
            w = count[box, slot] - survivors[box, slot]
            if w != zero:
                ms_loc += w * mass[box, slot, sp]
            slot += stride
        b_ms = wp.tile_sum(wp.tile(ms_loc))[0]
        if tid == 0:
            if not wp.isfinite(b_ms):
                wp.atomic_min(status, box, -5)
            elif b_ms != zero:
                wp.atomic_add(sink, box, sp + 1, b_ms)


@no_type_check
@wp.kernel
def reduce_sink_tiled(
    count: wp.array2d(dtype=wp.float64),
    survivors: wp.array2d(dtype=wp.float64),
    mass: wp.array3d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.int64),
    sink: wp.array2d(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
):
    """Block-cooperative sink reduction for number, masses, and charge."""
    box, field, tid = wp.tid()
    if status[box] != 0:
        return
    bdim = wp.block_dim()
    n = count.shape[1]
    removed_loc = wp.float64(0.0)
    smallest_loc = wp.float64(wp.inf)
    slot = tid
    while slot < n:
        weight = count[box, slot] - survivors[box, slot]
        if field == 0:
            removed_loc += weight
            val = survivors[box, slot]
            if val > wp.float64(0.0) and val < smallest_loc:
                smallest_loc = val
        elif field == mass.shape[2] + 1:
            removed_loc += weight * wp.float64(charge[box, slot])
        else:
            removed_loc += weight * mass[box, slot, field - 1]
        slot += bdim
    removed = wp.tile_sum(wp.tile(removed_loc))[0]
    smallest = wp.tile_min(wp.tile(smallest_loc))[0]
    if tid == 0:
        if not wp.isfinite(removed):
            wp.atomic_min(status, box, -5)
        sink[box, field] = removed
        if field == 0:
            sink[box, mass.shape[2] + 2] = (
                wp.float64(0.0) if not wp.isfinite(smallest) else smallest
            )
