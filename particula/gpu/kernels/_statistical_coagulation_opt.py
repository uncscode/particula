"""Optimized device kernels for resident statistical coagulation.

Provides transport-reusing, block-cooperative tiled kernels and O(S)
incremental multi-event updates for ``algorithm_mode="optimized"`` across
standalone full-pair, standalone size-first, and coupled-pipeline execution.
All kernels are portable across CUDA (multi-thread cooperating blocks via
``wp.launch_tiled``) and Warp CPU (``wp.block_dim() == 1``) and compatible
with CUDA graph capture.
"""

# mypy: disable-error-code="valid-type"

import math
from typing import no_type_check

import warp as wp

from particula.gpu.dynamics.coagulation_funcs import (
    brownian_kernel_pair_wp,
    charged_kernel_from_transport_wp,
    charged_kernel_wp,
    kinematic_viscosity_wp,
    sedimentation_sp2016_pair_rate_wp,
)
from particula.gpu.dynamics.van_der_waals import CaptureData, capture_pair_wp
from particula.gpu.kernels import _statistical_coagulation as sck
from particula.gpu.kernels import _statistical_size_first as ssf
from particula.gpu.kernels._coagulation_config import (
    BROWNIAN_MECHANISM_FLAG,
    CHARGED_HARD_SPHERE_MECHANISM_FLAG,
    SEDIMENTATION_SP2016_MECHANISM_FLAG,
    TURBULENT_SHEAR_ST1956_MECHANISM_FLAG,
    VAN_DER_WAALS_MECHANISM_FLAG,
)
from particula.gpu.kernels._statistical_coagulation_rate import (
    _AIR_MOLAR_MASS,
    _BOLTZMANN,
    _CHARGE,
    _GAS_CONSTANT,
    _PERMITTIVITY,
    _REF_TEMPERATURE,
    _REF_VISCOSITY,
    _SUTHERLAND,
    _member_transport,
    dynamic_viscosity_wp,
    molecule_mean_free_path_wp,
)
from particula.gpu.kernels._tiled_status import block_status
from particula.gpu.kernels.coagulation import (
    _checked_positive_finite_add,
    _sanitize_positive_finite,
)

_PI = wp.constant(wp.float64(math.pi))
_SPHERE = wp.constant(wp.float64((4.0 / 3.0) * math.pi))
_SHEAR_PREFACTOR = wp.constant(wp.float64(math.sqrt(8.0 * math.pi / 15.0)))
_BIN_COUNT = wp.constant(wp.int32(ssf.BIN_COUNT))
_TILE_SLOTS = wp.constant(wp.int32(ssf.TILE_SLOTS))
_BOUND_PAD = wp.constant(wp.float64(1.0 + 32.0 * 2.220446049250313e-16))
_LAST_FOUR = wp.constant(wp.uint64(2**64 - 5))
_MAX_PAIR_BUDGET = wp.constant(wp.int64(2**62))
_REFRESH_PERIOD = wp.constant(wp.int32(64))

wp.set_module_options({"enable_backward": False})

ROW_BLOCK_DIM = 256
BOX_BLOCK_DIM = 256


@wp.struct
class Transport:
    """Precomputed per-box gas and per-cohort transport quantities."""

    # Columns: [0]=viscosity, [1]=mfp, [2]=kinematic_viscosity,
    # [3]=coulomb_denom_scale, [4]=charge_scale, [5]=shear_factor
    gas: wp.array2d(dtype=wp.float64)
    diffusivity: wp.array2d(dtype=wp.float64)
    collection_length: wp.array2d(dtype=wp.float64)
    thermal_speed: wp.array2d(dtype=wp.float64)
    settling_speed: wp.array2d(dtype=wp.float64)
    collection_length_sq: wp.array2d(dtype=wp.float64)
    thermal_speed_sq: wp.array2d(dtype=wp.float64)
    row_sed_rate: wp.array2d(dtype=wp.float64)


@no_type_check
@wp.func
def _brownian_pair_fast(
    r1: wp.float64,
    r2: wp.float64,
    d1: wp.float64,
    d2: wp.float64,
    g1_sq: wp.float64,
    g2: wp.float64,
    v1_sq: wp.float64,
    v2: wp.float64,
):
    """Algebraically equivalent 1-division Fuchs Brownian kernel."""
    sr = r1 + r2
    sd = d1 + d2
    g_sqrt = wp.sqrt(g1_sq + g2 * g2)
    v_sqrt = wp.sqrt(v1_sq + v2 * v2)
    sr2_v = (sr * sr) * v_sqrt
    d4_rg = wp.float64(4.0) * sd * (sr + g_sqrt)
    den = sr2_v + d4_rg
    rate = (_PI * sr2_v * d4_rg) / den
    if not wp.isfinite(rate) or rate <= wp.float64(0.0):
        rate = brownian_kernel_pair_wp(
            r1,
            r2,
            d1,
            d2,
            wp.sqrt(g1_sq),
            g2,
            wp.sqrt(v1_sq),
            v2,
            wp.float64(1.0),
        )
    return rate


@no_type_check
@wp.func
def _fill_box_gas(
    box: wp.int32,
    forcing: sck.Forcing,
    mask: wp.int32,
    transport: Transport,
):
    """Populate per-box gas transport and precomputed mechanism factors."""
    temp = forcing.temperature[box]
    press = forcing.pressure[box]
    mu = dynamic_viscosity_wp(
        temp, _REF_VISCOSITY, _REF_TEMPERATURE, _SUTHERLAND
    )
    mfp = molecule_mean_free_path_wp(
        _AIR_MOLAR_MASS, temp, press, mu, _GAS_CONSTANT
    )
    nu = wp.float64(0.0)
    shear_factor = wp.float64(0.0)
    if mask & TURBULENT_SHEAR_ST1956_MECHANISM_FLAG:
        nu = kinematic_viscosity_wp(mu, forcing.fluid_density[box])
        diss = forcing.dissipation[box]
        if nu > wp.float64(0.0) and diss > wp.float64(0.0):
            shear_factor = _SHEAR_PREFACTOR * wp.sqrt(diss / nu)
    coulomb_denom = wp.float64(0.0)
    charge_scale = wp.float64(0.0)
    if mask & CHARGED_HARD_SPHERE_MECHANISM_FLAG:
        ds = wp.float64(4.0) * _PI * _PERMITTIVITY * _BOLTZMANN * temp
        qs = _CHARGE * _CHARGE
        if (
            wp.isfinite(mu)
            and mu > wp.float64(0.0)
            and wp.isfinite(mfp)
            and mfp > wp.float64(0.0)
            and ds > wp.float64(1.0e-100)
            and ds < wp.float64(1.0e100)
            and qs > wp.float64(1.0e-100)
            and qs < wp.float64(1.0e100)
        ):
            coulomb_denom = ds
            charge_scale = qs
    transport.gas[box, 0] = mu
    transport.gas[box, 1] = mfp
    transport.gas[box, 2] = nu
    transport.gas[box, 3] = coulomb_denom
    transport.gas[box, 4] = charge_scale
    transport.gas[box, 5] = shear_factor


@no_type_check
@wp.func
def _fill_member_transport(
    box: wp.int32,
    slot: wp.int32,
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    mask: wp.int32,
    transport: Transport,
):
    """Populate per-cohort transport fields using precomputed parcel gas."""
    if race.status[box] != 0 or state.count[box, slot] <= wp.float64(0.0):
        return
    tr_mask = mask
    if mask & CHARGED_HARD_SPHERE_MECHANISM_FLAG:
        tr_mask = tr_mask | BROWNIAN_MECHANISM_FLAG
    d, g, v_th, v_set = _member_transport(
        tr_mask,
        race.radius[box, slot],
        race.wet_mass[box, slot],
        forcing.temperature[box],
        transport.gas[box, 0],
        transport.gas[box, 1],
        race.settling_density[box],
    )
    transport.diffusivity[box, slot] = d
    transport.collection_length[box, slot] = g
    transport.thermal_speed[box, slot] = v_th
    transport.settling_speed[box, slot] = v_set
    transport.collection_length_sq[box, slot] = g * g
    transport.thermal_speed_sq[box, slot] = v_th * v_th


@no_type_check
@wp.func
def _scale_pair_propensity(
    box: wp.int32,
    first: wp.int32,
    second: wp.int32,
    rate: wp.float64,
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
):
    """Apply finite-population weights and parcel volume to a pair kernel."""
    if not wp.isfinite(rate) or rate < wp.float64(0.0):
        return wp.float64(-1.0)
    c1 = state.count[box, first]
    c2 = state.count[box, second]
    same = first == second
    common_sg = (
        state.origin[box, first] >= 0
        and state.origin[box, second] >= 0
        and state.subgroup[box, first] == state.subgroup[box, second]
    )
    vol = forcing.volume[box]
    if (
        forcing.max_batch_size <= wp.float64(1.0)
        and (not same)
        and (not common_sg)
        and c1 >= wp.float64(1.0)
        and c2 >= wp.float64(1.0)
    ):
        term = rate * (c1 / vol) * c2
        if wp.isfinite(term) and (
            term > wp.float64(0.0) or rate == wp.float64(0.0)
        ):
            return term
        return sck._scaled_pair_rate(rate, c1, c2, vol)
    mult = sck._packet_weight(c1, c2, same, forcing.max_batch_size)
    w1 = wp.min(c1, c2) / mult
    w2 = wp.max(c1, c2)
    if same:
        w1 *= wp.float64(0.5)
    if common_sg or same:
        rep = c1
        if common_sg:
            rep = race.subgroup_count[box, state.subgroup[box, first]]
        if rep <= wp.float64(1.0):
            return wp.float64(0.0)
        w1 *= (rep - wp.float64(1.0)) / rep
    return sck._scaled_pair_rate(rate, w1, w2, vol)


@no_type_check
@wp.func
def _brownian_propensity_fast(
    box: wp.int32,
    first: wp.int32,
    second: wp.int32,
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    transport: Transport,
):
    """Compact Brownian-only pair propensity using precomputed transport."""
    if state.count[box, first] <= wp.float64(0.0) or state.count[
        box, second
    ] <= wp.float64(0.0):
        return wp.float64(0.0)
    g1 = transport.collection_length[box, first]
    v1 = transport.thermal_speed[box, first]
    rate = _brownian_pair_fast(
        race.radius[box, first],
        race.radius[box, second],
        transport.diffusivity[box, first],
        transport.diffusivity[box, second],
        g1 * g1,
        transport.collection_length[box, second],
        v1 * v1,
        transport.thermal_speed[box, second],
    )
    return _scale_pair_propensity(
        box, first, second, rate, state, race, forcing
    )


@no_type_check
@wp.func
def _general_rate_from_transport(  # noqa: C901
    box: wp.int32,
    first: wp.int32,
    second: wp.int32,
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    mask: wp.int32,
    capture: CaptureData,
    transport: Transport,
):
    """Evaluate additive pair kernel (m³/s) from precomputed transport."""
    r1 = race.radius[box, first]
    r2 = race.radius[box, second]
    d1 = transport.diffusivity[box, first]
    d2 = transport.diffusivity[box, second]
    total_rate = wp.float64(0.0)
    if mask & BROWNIAN_MECHANISM_FLAG:
        g1 = transport.collection_length[box, first]
        v1 = transport.thermal_speed[box, first]
        comp = _sanitize_positive_finite(
            _brownian_pair_fast(
                r1,
                r2,
                d1,
                d2,
                g1 * g1,
                transport.collection_length[box, second],
                v1 * v1,
                transport.thermal_speed[box, second],
            )
        )
        acc = _checked_positive_finite_add(total_rate, comp)
        if (
            total_rate > wp.float64(0.0)
            and comp > wp.float64(0.0)
            and acc <= wp.float64(0.0)
        ):
            return wp.float64(0.0)
        total_rate = acc
    if mask & CHARGED_HARD_SPHERE_MECHANISM_FLAG:
        model = mask >> wp.int32(8)
        q1 = wp.float64(state.charge[box, first])
        q2 = wp.float64(state.charge[box, second])
        raw = charged_kernel_from_transport_wp(
            model,
            r1,
            r2,
            d1,
            d2,
            transport.thermal_speed[box, first],
            transport.thermal_speed[box, second],
            q1,
            q2,
            transport.gas[box, 3],
            transport.gas[box, 4],
        )
        if raw < wp.float64(0.0):
            raw = charged_kernel_wp(
                model,
                r1,
                r2,
                race.wet_mass[box, first],
                race.wet_mass[box, second],
                q1,
                q2,
                forcing.temperature[box],
                forcing.pressure[box],
                _BOLTZMANN,
                _CHARGE,
                _PERMITTIVITY,
                _GAS_CONSTANT,
                _AIR_MOLAR_MASS,
                _REF_VISCOSITY,
                _REF_TEMPERATURE,
                _SUTHERLAND,
            )
        comp = _sanitize_positive_finite(raw)
        acc = _checked_positive_finite_add(total_rate, comp)
        if (
            total_rate > wp.float64(0.0)
            and comp > wp.float64(0.0)
            and acc <= wp.float64(0.0)
        ):
            return wp.float64(0.0)
        total_rate = acc
    if mask & SEDIMENTATION_SP2016_MECHANISM_FLAG:
        comp = _sanitize_positive_finite(
            sedimentation_sp2016_pair_rate_wp(
                r1,
                r2,
                transport.settling_speed[box, first],
                transport.settling_speed[box, second],
            )
        )
        acc = _checked_positive_finite_add(total_rate, comp)
        if (
            total_rate > wp.float64(0.0)
            and comp > wp.float64(0.0)
            and acc <= wp.float64(0.0)
        ):
            return wp.float64(0.0)
        total_rate = acc
    if mask & TURBULENT_SHEAR_ST1956_MECHANISM_FLAG:
        sf = transport.gas[box, 5]
        sr = r1 + r2
        comp = _sanitize_positive_finite(sf * sr * sr * sr)
        acc = _checked_positive_finite_add(total_rate, comp)
        if (
            total_rate > wp.float64(0.0)
            and comp > wp.float64(0.0)
            and acc <= wp.float64(0.0)
        ):
            return wp.float64(0.0)
        total_rate = acc
    if mask & VAN_DER_WAALS_MECHANISM_FLAG:
        disp = capture_pair_wp(
            capture,
            r1,
            r2,
            race.wet_mass[box, first],
            race.wet_mass[box, second],
            wp.float64(state.charge[box, first]),
            wp.float64(state.charge[box, second]),
            d1 + d2,
            forcing.temperature[box],
        )
        if disp < wp.float64(0.0):
            return wp.float64(-1.0)
        total_rate += disp
    return total_rate


@no_type_check
@wp.func
def _general_propensity_fast(
    box: wp.int32,
    first: wp.int32,
    second: wp.int32,
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    mask: wp.int32,
    capture: CaptureData,
    transport: Transport,
):
    """General pair propensity using precomputed transport."""
    if state.count[box, first] <= wp.float64(0.0) or state.count[
        box, second
    ] <= wp.float64(0.0):
        return wp.float64(0.0)
    rate = _general_rate_from_transport(
        box, first, second, state, race, forcing, mask, capture, transport
    )
    return _scale_pair_propensity(
        box, first, second, rate, state, race, forcing
    )


@no_type_check
@wp.kernel
def prepare_gas_transport(
    forcing: sck.Forcing, race: sck.Race, mask: wp.int32, transport: Transport
):
    """Evaluate per-box gas transport once per step."""
    box = wp.tid()
    if race.status[box] != 0:
        return
    _fill_box_gas(box, forcing, mask, transport)


@no_type_check
@wp.kernel
def prepare_member_transport(
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    mask: wp.int32,
    transport: Transport,
):
    """Evaluate per-cohort transport in parallel for occupied slots."""
    box, slot = wp.tid()
    if slot >= race.extent[box]:
        return
    _fill_member_transport(box, slot, state, race, forcing, mask, transport)


@no_type_check
@wp.func
def _ordered_counts(
    box: wp.int32, extent: wp.int32, state: sck.Cohorts, race: sck.Race
):
    """Rebuild grouped counts in reference slot order on the writer thread."""
    total_pop = wp.float64(0.0)
    for sl in range(extent):
        if state.origin[box, sl] >= 0:
            race.subgroup_count[box, state.subgroup[box, sl]] = wp.float64(0.0)
    for sl in range(extent):
        count = state.count[box, sl]
        total_pop += count
        if state.origin[box, sl] >= 0:
            race.subgroup_count[box, state.subgroup[box, sl]] += count
    return total_pop


@no_type_check
@wp.kernel
def admit_pairs_tiled(  # noqa: C901
    max_batch_size: wp.float64,
    state: sck.Cohorts,
    race: sck.Race,
    pair_budget: wp.int64,
    density_override: wp.float64,
    sg_last: wp.array2d(dtype=wp.int32),
):
    """Block-cooperative admit_pairs that also records per-subgroup max slot."""
    box, tid = wp.tid()
    if race.status[box] != 0:
        return
    bdim = wp.block_dim()
    sg_len = race.subgroup_count.shape[1]
    idx = tid
    while idx < sg_len:
        race.subgroup_count[box, idx] = wp.float64(0.0)
        if idx < sg_last.shape[1]:
            sg_last[box, idx] = wp.int32(-1)
        idx += bdim
    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

    slots = state.count.shape[1]
    pop = wp.float64(0.0)
    live = wp.int32(0)
    end = wp.int32(0)
    dens_sum = wp.float64(0.0)
    slot = tid
    while slot < slots:
        c = state.count[box, slot]
        if c > wp.float64(0.0):
            if state.origin[box, slot] >= 0:
                sg = state.subgroup[box, slot]
                wp.atomic_add(race.subgroup_count, box, sg, c)
                if sg < sg_last.shape[1]:
                    wp.atomic_max(sg_last, box, sg, slot)
            pop += c
            live += 1
            if slot + 1 > end:
                end = slot + 1
            if density_override < wp.float64(0.0):
                rad = race.radius[box, slot]
                dens_sum += race.wet_mass[box, slot] / (
                    _SPHERE * rad * rad * rad
                )
        slot += bdim

    total_pop = wp.tile_sum(wp.tile(pop))[0]
    total_live = wp.int64(wp.tile_sum(wp.tile(live))[0])
    max_end = wp.tile_max(wp.tile(end))[0]
    total_dens = wp.tile_sum(wp.tile(dens_sum))[0]
    if tid == 0:
        # A parallel sum can round across one and change RNG consumption.
        if max_batch_size > wp.float64(1.0):
            total_pop = _ordered_counts(box, max_end, state, race)
        if total_live * (total_live + wp.int64(1)) // wp.int64(2) > pair_budget:
            race.status[box] = -2
            return
        race.extent[box] = max_end if total_pop > wp.float64(1.0) else 0
        race.settling_density[box] = density_override
        if density_override < wp.float64(0.0) and total_live > wp.int64(0):
            race.settling_density[box] = total_dens / wp.float64(total_live)


@no_type_check
@wp.kernel
def row_hazards_brownian_tiled(  # noqa: C901
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    transport: Transport,
):
    """Block-per-row Brownian upper-triangle hazards with hoisted registers."""
    box, first, tid = wp.tid()
    if block_status(race.status, box, tid) != 0:
        return
    extent = race.extent[box]
    if first >= extent:
        return
    bdim = wp.block_dim()
    c1 = state.count[box, first]
    local_sum = wp.float64(0.0)
    bad = int(0)
    if c1 > wp.float64(0.0):
        vol = forcing.volume[box]
        inv_vol = wp.float64(1.0) / vol
        c1_over_vol = c1 * inv_vol
        c1_ge_one = c1 >= wp.float64(1.0)
        o1 = state.origin[box, first]
        sg1 = state.subgroup[box, first]
        sg1_count = wp.float64(0.0)
        if o1 >= 0:
            sg1_count = race.subgroup_count[box, sg1]
        r1 = race.radius[box, first]
        d1 = transport.diffusivity[box, first]
        g1 = transport.collection_length[box, first]
        g1_sq = g1 * g1
        v1 = transport.thermal_speed[box, first]
        v1_sq = v1 * v1

        second = first + tid
        while second < extent:
            c2 = state.count[box, second]
            if c2 > wp.float64(0.0):
                rate = _brownian_pair_fast(
                    r1,
                    race.radius[box, second],
                    d1,
                    transport.diffusivity[box, second],
                    g1_sq,
                    transport.collection_length[box, second],
                    v1_sq,
                    transport.thermal_speed[box, second],
                )
                if not wp.isfinite(rate) or rate < wp.float64(0.0):
                    bad = 1
                    break
                same = first == second
                common_sg = (
                    o1 >= 0
                    and state.origin[box, second] >= 0
                    and sg1 == state.subgroup[box, second]
                )
                term = wp.float64(0.0)
                if (
                    (not same)
                    and (not common_sg)
                    and c1_ge_one
                    and c2 >= wp.float64(1.0)
                ):
                    term = rate * c1_over_vol * c2
                    if not wp.isfinite(term) or (
                        rate > wp.float64(0.0) and term == wp.float64(0.0)
                    ):
                        term = sck._scaled_pair_rate(rate, c1, c2, vol)
                else:
                    mult = sck._event_weight(c1, c2, same)
                    w1 = wp.min(c1, c2) / mult
                    w2 = wp.max(c1, c2)
                    if same:
                        w1 *= wp.float64(0.5)
                    if common_sg or same:
                        rep = sg1_count if common_sg else c1
                        if rep <= wp.float64(1.0):
                            w1 = wp.float64(0.0)
                        else:
                            w1 *= (rep - wp.float64(1.0)) / rep
                    term = sck._scaled_pair_rate(rate, w1, w2, vol)
                if not wp.isfinite(term) or term < wp.float64(0.0):
                    bad = 1
                    break
                local_sum += term
            second += bdim
    if bad != 0:
        wp.atomic_min(race.status, box, -3)
    row_total = wp.tile_sum(wp.tile(local_sum))[0]
    if tid == 0:
        race.row_rate[box, first] = row_total


@no_type_check
@wp.kernel
def row_hazards_charged_tiled(  # noqa: C901
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    mask: wp.int32,
    transport: Transport,
):
    """Specialized register-hoisted block-per-row charged Brownian hazards."""
    box, first, tid = wp.tid()
    if block_status(race.status, box, tid) != 0:
        return
    extent = race.extent[box]
    if first >= extent:
        return
    bdim = wp.block_dim()
    c1 = state.count[box, first]
    local_sum = wp.float64(0.0)
    bad = int(0)
    if c1 > wp.float64(0.0):
        vol = forcing.volume[box]
        inv_vol = wp.float64(1.0) / vol
        c1_over_vol = c1 * inv_vol
        c1_ge_one = c1 >= wp.float64(1.0)
        o1 = state.origin[box, first]
        sg1 = state.subgroup[box, first]
        sg1_count = wp.float64(0.0)
        if o1 >= 0:
            sg1_count = race.subgroup_count[box, sg1]
        r1 = race.radius[box, first]
        m1 = race.wet_mass[box, first]
        q1 = wp.float64(state.charge[box, first])
        d1 = transport.diffusivity[box, first]
        v1 = transport.thermal_speed[box, first]
        temp = forcing.temperature[box]
        press = forcing.pressure[box]
        cd = transport.gas[box, 3]
        qs = transport.gas[box, 4]
        model = mask >> wp.int32(8)

        second = first + tid
        while second < extent:
            c2 = state.count[box, second]
            if c2 > wp.float64(0.0):
                r2 = race.radius[box, second]
                q2 = wp.float64(state.charge[box, second])
                raw = charged_kernel_from_transport_wp(
                    model,
                    r1,
                    r2,
                    d1,
                    transport.diffusivity[box, second],
                    v1,
                    transport.thermal_speed[box, second],
                    q1,
                    q2,
                    cd,
                    qs,
                )
                if raw < wp.float64(0.0):
                    raw = charged_kernel_wp(
                        model,
                        r1,
                        r2,
                        m1,
                        race.wet_mass[box, second],
                        q1,
                        q2,
                        temp,
                        press,
                        _BOLTZMANN,
                        _CHARGE,
                        _PERMITTIVITY,
                        _GAS_CONSTANT,
                        _AIR_MOLAR_MASS,
                        _REF_VISCOSITY,
                        _REF_TEMPERATURE,
                        _SUTHERLAND,
                    )
                rate = _sanitize_positive_finite(raw)
                same = first == second
                common_sg = (
                    o1 >= 0
                    and state.origin[box, second] >= 0
                    and sg1 == state.subgroup[box, second]
                )
                term = wp.float64(0.0)
                if (
                    (not same)
                    and (not common_sg)
                    and c1_ge_one
                    and c2 >= wp.float64(1.0)
                ):
                    term = rate * c1_over_vol * c2
                    if not wp.isfinite(term) or (
                        rate > wp.float64(0.0) and term == wp.float64(0.0)
                    ):
                        term = sck._scaled_pair_rate(rate, c1, c2, vol)
                else:
                    mult = sck._event_weight(c1, c2, same)
                    w1 = wp.min(c1, c2) / mult
                    w2 = wp.max(c1, c2)
                    if same:
                        w1 *= wp.float64(0.5)
                    if common_sg or same:
                        rep = sg1_count if common_sg else c1
                        if rep <= wp.float64(1.0):
                            w1 = wp.float64(0.0)
                        else:
                            w1 *= (rep - wp.float64(1.0)) / rep
                    term = sck._scaled_pair_rate(rate, w1, w2, vol)
                if not wp.isfinite(term) or term < wp.float64(0.0):
                    bad = 1
                    break
                local_sum += term
            second += bdim
    if bad != 0:
        wp.atomic_min(race.status, box, -3)
    row_total = wp.tile_sum(wp.tile(local_sum))[0]
    if tid == 0:
        race.row_rate[box, first] = row_total


@no_type_check
@wp.kernel
def row_hazards_general_tiled(
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    mask: wp.int32,
    capture: CaptureData,
    transport: Transport,
):
    """Block-per-row general upper-triangle hazards using cached transport."""
    box, first, tid = wp.tid()
    if block_status(race.status, box, tid) != 0:
        return
    extent = race.extent[box]
    if first >= extent:
        return
    bdim = wp.block_dim()
    local_sum = wp.float64(0.0)
    bad = int(0)
    if state.count[box, first] > wp.float64(0.0):
        second = first + tid
        while second < extent:
            term = _general_propensity_fast(
                box,
                first,
                second,
                state,
                race,
                forcing,
                mask,
                capture,
                transport,
            )
            if not wp.isfinite(term) or term < wp.float64(0.0):
                bad = 1
                break
            local_sum += term
            second += bdim
    if bad != 0:
        wp.atomic_min(race.status, box, -3)
    row_total = wp.tile_sum(wp.tile(local_sum))[0]
    if tid == 0:
        race.row_rate[box, first] = row_total


@no_type_check
@wp.kernel
def sum_hazards_tiled(race: sck.Race):
    """Parallel per-box row-hazard reduction."""
    box, tid = wp.tid()
    if race.status[box] != 0:
        return
    bdim = wp.block_dim()
    extent = race.extent[box]
    s = wp.float64(0.0)
    idx = tid
    while idx < extent:
        s += race.row_rate[box, idx]
        idx += bdim
    total = wp.tile_sum(wp.tile(s))[0]
    if tid == 0:
        if not wp.isfinite(total):
            race.status[box] = -3
            return
        race.rate[box] = total


@no_type_check
@wp.func
def _parallel_compact_and_insert(  # noqa: C901
    box: wp.int32,
    tid: wp.int32,
    bdim: wp.int32,
    first: wp.int32,
    second: wp.int32,
    sg1: wp.int32,
    sg2: wp.int32,
    delay_pick: wp.float64,
    extent: wp.int32,
    slots: wp.int32,
    total_pop: wp.float64,
    total_live: wp.int32,
    duration: wp.float64,
    pair_budget: wp.int64,
    mask: wp.int32,
    mean_settling: wp.bool,
    state: sck.Cohorts,
    density: wp.array(dtype=wp.float64),
    race: sck.Race,
    forcing: sck.Forcing,
    transport: Transport,
    counter: wp.array(dtype=wp.uint64),
    row_recompute: wp.array2d(dtype=wp.int32),
):
    """Block-cooperative debit, parallel compaction, and daughter insert."""
    # Thread 0 performs debit, bounds checks, and daughter mass/charge prep.
    # Compact flags: bit 0 = first_zero, bit 1 = second_zero, bit 2 = ok.
    flags_pick = wp.int32(0)
    first_new_pick = first
    second_new_pick = wp.int32(-1) if second == first else second
    daughter_pick = wp.int32(-1)
    transfer_pick = wp.float64(0.0)
    dq_pick = wp.int64(0)
    pop_out_pick = total_pop
    live_out_pick = total_live

    if tid == 0:
        transfer_pick = sck._debit(box, first, second, state)
        if transfer_pick <= wp.float64(0.0):
            race.status[box] = -5
        else:
            f_zero = state.count[box, first] == wp.float64(0.0)
            s_zero = (second != first) and (
                state.count[box, second] == wp.float64(0.0)
            )
            daughter_pick = extent
            if f_zero:
                daughter_pick -= 1
            if s_zero:
                daughter_pick -= 1
            if daughter_pick >= slots:
                race.status[box] = -2
            else:
                q1 = state.charge[box, first]
                q2 = state.charge[box, second]
                if not sck._charge_fits(q1, q2):
                    race.status[box] = -7
                else:
                    dq_pick = q1 + q2
                    mass_ok = int(1)
                    for mat in range(state.mass.shape[2]):
                        tm = (
                            state.mass[box, first, mat]
                            + state.mass[box, second, mat]
                        )
                        if not wp.isfinite(tm):
                            mass_ok = int(0)
                    if mass_ok == 0:
                        race.status[box] = -3
                    else:
                        flags_pick = wp.int32(4)
                        if f_zero:
                            flags_pick = flags_pick | wp.int32(1)
                            first_new_pick = wp.int32(-1)
                        if s_zero:
                            flags_pick = flags_pick | wp.int32(2)
                            second_new_pick = wp.int32(-1)
                        elif f_zero and second != first:
                            second_new_pick = second - 1
                        pop_out_pick = total_pop - transfer_pick
                        live_out_pick = total_live + 1
                        if f_zero:
                            live_out_pick -= 1
                        if s_zero:
                            live_out_pick -= 1

    flags = wp.tile_sum(wp.tile(flags_pick if tid == 0 else wp.int32(0)))[0]
    first_new = wp.tile_sum(
        wp.tile(first_new_pick if tid == 0 else wp.int32(0))
    )[0]
    second_new = wp.tile_sum(
        wp.tile(second_new_pick if tid == 0 else wp.int32(0))
    )[0]
    daughter = wp.tile_sum(wp.tile(daughter_pick if tid == 0 else wp.int32(0)))[
        0
    ]
    pop_out = wp.tile_sum(
        wp.tile(pop_out_pick if tid == 0 else wp.float64(0.0))
    )[0]
    live_out = wp.tile_sum(wp.tile(live_out_pick if tid == 0 else wp.int32(0)))[
        0
    ]
    if (flags & wp.int32(4)) == 0:
        return first_new, second_new, daughter, pop_out, live_out

    first_zero = (flags & wp.int32(1)) != 0
    second_zero = (flags & wp.int32(2)) != 0

    # Parallel in-place left-shift of masses + cohort fields when compacted!
    if first_zero or second_zero:
        start_shift = first + 1 if first_zero else second + 1
        # Compute daughter species mass per material before shifting slots.
        for mat in range(state.mass.shape[2]):
            d_mass = state.mass[box, first, mat] + state.mass[box, second, mat]
            _sb0 = wp.tile_sum(wp.tile(wp.int32(0)))[0]
            base = start_shift
            while base < extent:
                sl = base + tid
                keep = sl < extent and (not (second_zero and sl == second))
                val = wp.float64(0.0)
                dst = sl
                if keep:
                    val = state.mass[box, sl, mat]
                    shift = wp.int32(1)
                    if first_zero and second_zero and sl > second:
                        shift = wp.int32(2)
                    dst = sl - shift
                _sb1 = wp.tile_sum(wp.tile(wp.int32(0)))[0]
                if keep:
                    state.mass[box, dst, mat] = val
                _sb2 = wp.tile_sum(wp.tile(wp.int32(0)))[0]
                base += bdim
            if tid == 0:
                state.mass[box, daughter, mat] = d_mass

        base = start_shift
        while base < extent:
            sl = base + tid
            keep = sl < extent and (not (second_zero and sl == second))
            v_chg = wp.int64(0)
            v_org = wp.int32(0)
            v_sg = wp.int32(0)
            v_cnt = wp.float64(0.0)
            v_rad = wp.float64(0.0)
            v_wm = wp.float64(0.0)
            v_rr = wp.float64(0.0)
            v_rsed = wp.float64(0.0)
            v_rc = wp.int32(0)
            v_d = wp.float64(0.0)
            v_g = wp.float64(0.0)
            v_v = wp.float64(0.0)
            v_s = wp.float64(0.0)
            dst = sl
            if keep:
                v_chg = state.charge[box, sl]
                v_org = state.origin[box, sl]
                v_sg = state.subgroup[box, sl]
                v_cnt = state.count[box, sl]
                v_rad = race.radius[box, sl]
                v_wm = race.wet_mass[box, sl]
                v_rr = race.row_rate[box, sl]
                v_rsed = transport.row_sed_rate[box, sl]
                v_rc = row_recompute[box, sl]
                v_d = transport.diffusivity[box, sl]
                v_g = transport.collection_length[box, sl]
                v_v = transport.thermal_speed[box, sl]
                v_s = transport.settling_speed[box, sl]
                v_gsq = transport.collection_length_sq[box, sl]
                v_vsq = transport.thermal_speed_sq[box, sl]
                shift = wp.int32(1)
                if first_zero and second_zero and sl > second:
                    shift = wp.int32(2)
                dst = sl - shift
            _sb3 = wp.tile_sum(wp.tile(wp.int32(0)))[0]
            if keep:
                state.charge[box, dst] = v_chg
                state.origin[box, dst] = v_org
                state.subgroup[box, dst] = v_sg
                state.count[box, dst] = v_cnt
                race.radius[box, dst] = v_rad
                race.wet_mass[box, dst] = v_wm
                race.row_rate[box, dst] = v_rr
                transport.row_sed_rate[box, dst] = v_rsed
                row_recompute[box, dst] = v_rc
                transport.diffusivity[box, dst] = v_d
                transport.collection_length[box, dst] = v_g
                transport.thermal_speed[box, dst] = v_v
                transport.settling_speed[box, dst] = v_s
                transport.collection_length_sq[box, dst] = v_gsq
                transport.thermal_speed_sq[box, dst] = v_vsq
            _sb4 = wp.tile_sum(wp.tile(wp.int32(0)))[0]
            base += bdim
    else:
        if tid == 0:
            for mat in range(state.mass.shape[2]):
                state.mass[box, daughter, mat] = (
                    state.mass[box, first, mat] + state.mass[box, second, mat]
                )

    if tid == 0:
        for sl in range(daughter + 1, extent):
            state.count[box, sl] = wp.float64(0.0)
            race.row_rate[box, sl] = wp.float64(0.0)
            transport.row_sed_rate[box, sl] = wp.float64(0.0)
        state.charge[box, daughter] = dq_pick
        state.origin[box, daughter] = -1
        state.subgroup[box, daughter] = -1
        state.count[box, daughter] = transfer_pick
        race.row_rate[box, daughter] = wp.float64(0.0)
        transport.row_sed_rate[box, daughter] = wp.float64(0.0)
        row_recompute[box, daughter] = wp.int32(0)
        if sg1 >= 0:
            race.subgroup_count[box, sg1] = wp.max(
                wp.float64(0.0), race.subgroup_count[box, sg1] - transfer_pick
            )
        if sg2 >= 0:
            race.subgroup_count[box, sg2] = wp.max(
                wp.float64(0.0), race.subgroup_count[box, sg2] - transfer_pick
            )
        race.events[box] += 1
        race.elapsed[box] += delay_pick
        counter[box] = counter[box] + wp.uint64(1)
        new_ext = daughter + 1
        if (
            wp.int64(live_out)
            * (wp.int64(live_out) + wp.int64(1))
            // wp.int64(2)
            > pair_budget
        ):
            race.status[box] = -2
        else:
            race.extent[box] = new_ext if pop_out > wp.float64(1.0) else 0
            if race.elapsed[box] >= duration:
                race.status[box] = 1
            sck._member_properties(box, daughter, state, density, race)
            if not mean_settling:
                _fill_member_transport(
                    box, daughter, state, race, forcing, mask, transport
                )
    _sb5 = wp.tile_sum(wp.tile(wp.int32(0)))[0]
    return first_new, second_new, daughter, pop_out, live_out


@no_type_check
@wp.func
def _apply_collision_tid0(  # noqa: C901
    box: wp.int32,
    first: wp.int32,
    second: wp.int32,
    sg1: wp.int32,
    sg2: wp.int32,
    delay_pick: wp.float64,
    extent: wp.int32,
    slots: wp.int32,
    total_pop: wp.float64,
    total_live: wp.int32,
    duration: wp.float64,
    pair_budget: wp.int64,
    mask: wp.int32,
    mean_settling: wp.bool,
    state: sck.Cohorts,
    density: wp.array(dtype=wp.float64),
    race: sck.Race,
    forcing: sck.Forcing,
    transport: Transport,
    counter: wp.array(dtype=wp.uint64),
    row_recompute: wp.array2d(dtype=wp.int32),
):
    """Thread-0 debit, compaction, daughter insertion, and transport."""
    first_new = first
    second_new = second
    daughter = wp.int32(-1)
    transfer = sck._packet_weight(
        state.count[box, first],
        state.count[box, second],
        first == second,
        forcing.max_batch_size,
    )
    transfer = sck._debit_packet(box, first, second, state, transfer)
    if transfer <= wp.float64(0.0):
        race.status[box] = -5
        return first_new, second_new, daughter, total_pop, total_live
    first_zero = state.count[box, first] == wp.float64(0.0)
    second_zero = (second != first) and (
        state.count[box, second] == wp.float64(0.0)
    )
    daughter = extent
    if first_zero:
        daughter -= 1
    if second_zero:
        daughter -= 1
    if daughter >= slots:
        race.status[box] = -2
        return first_new, second_new, daughter, total_pop, total_live
    q1 = state.charge[box, first]
    q2 = state.charge[box, second]
    if not sck._charge_fits(q1, q2):
        race.status[box] = -7
        return first_new, second_new, daughter, total_pop, total_live
    dq = q1 + q2
    if not sck._compact_masses(box, first, second, daughter, state, extent):
        race.status[box] = -3
        return first_new, second_new, daughter, total_pop, total_live
    if first_zero or second_zero:
        first_new = wp.int32(-1)
        second_new = wp.int32(-1)
        dst = wp.int32(0)
        for sl in range(extent):
            if state.count[box, sl] > wp.float64(0.0):
                if sl == first:
                    first_new = dst
                if sl == second:
                    second_new = dst
                if sl != dst:
                    state.charge[box, dst] = state.charge[box, sl]
                    state.origin[box, dst] = state.origin[box, sl]
                    state.subgroup[box, dst] = state.subgroup[box, sl]
                    state.count[box, dst] = state.count[box, sl]
                    race.radius[box, dst] = race.radius[box, sl]
                    race.wet_mass[box, dst] = race.wet_mass[box, sl]
                    race.row_rate[box, dst] = race.row_rate[box, sl]
                    row_recompute[box, dst] = row_recompute[box, sl]
                    transport.diffusivity[box, dst] = transport.diffusivity[
                        box, sl
                    ]
                    transport.collection_length[box, dst] = (
                        transport.collection_length[box, sl]
                    )
                    transport.thermal_speed[box, dst] = transport.thermal_speed[
                        box, sl
                    ]
                    transport.settling_speed[box, dst] = (
                        transport.settling_speed[box, sl]
                    )
                dst += 1
        for sl in range(daughter + 1, extent):
            state.count[box, sl] = wp.float64(0.0)
            race.row_rate[box, sl] = wp.float64(0.0)
    state.charge[box, daughter] = dq
    state.origin[box, daughter] = -1
    state.subgroup[box, daughter] = -1
    state.count[box, daughter] = transfer
    race.row_rate[box, daughter] = wp.float64(0.0)
    row_recompute[box, daughter] = wp.int32(0)
    if forcing.max_batch_size > wp.float64(1.0):
        # Subtracting many packets from the original totals can round a
        # live fractional tail down to one and end a race a jump early.
        # Match reference slot order before rebuilding the pair table.
        total_pop = _ordered_counts(box, daughter + 1, state, race)
    else:
        total_pop -= transfer
        if sg1 >= 0:
            race.subgroup_count[box, sg1] = wp.max(
                wp.float64(0.0), race.subgroup_count[box, sg1] - transfer
            )
        if sg2 >= 0:
            race.subgroup_count[box, sg2] = wp.max(
                wp.float64(0.0), race.subgroup_count[box, sg2] - transfer
            )
    race.events[box] += 1
    race.elapsed[box] += delay_pick
    counter[box] = counter[box] + wp.uint64(1)
    if first_zero:
        total_live -= 1
    if second_zero:
        total_live -= 1
    total_live += 1
    new_ext = daughter + 1
    if (
        wp.int64(total_live)
        * (wp.int64(total_live) + wp.int64(1))
        // wp.int64(2)
        > pair_budget
    ):
        race.status[box] = -2
        return first_new, second_new, daughter, total_pop, total_live
    race.extent[box] = new_ext if total_pop > wp.float64(1.0) else 0
    if race.elapsed[box] >= duration:
        race.status[box] = 1
    sck._member_properties(box, daughter, state, density, race)
    if not mean_settling:
        _fill_member_transport(
            box, daughter, state, race, forcing, mask, transport
        )
    return first_new, second_new, daughter, total_pop, total_live


@no_type_check
@wp.func
def _select_first_2level(  # noqa: C901
    box: wp.int32,
    tid: wp.int32,
    bdim: wp.int32,
    extent: wp.int32,
    target: wp.float64,
    race: sck.Race,
    slice_sums: wp.array2d(dtype=wp.float64),
):
    """2-level block-parallel row CDF inversion."""
    chunk = (extent + bdim - 1) // bdim
    r_begin = tid * chunk
    r_end = wp.min(r_begin + chunk, extent)
    my_sum = wp.float64(0.0)
    for r in range(r_begin, r_end):
        my_sum += race.row_rate[box, r]
    slice_sums[box, tid] = my_sum
    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

    first_pick = wp.int32(-1)
    target_in_row_pick = wp.float64(0.0)
    if tid == 0:
        prefix = wp.float64(0.0)
        win_slice = wp.int32(-1)
        for sl_idx in range(bdim):
            ss = slice_sums[box, sl_idx]
            if ss > wp.float64(0.0):
                win_slice = sl_idx
                if target < prefix + ss:
                    break
                prefix += ss
        if win_slice >= 0:
            wb = win_slice * chunk
            we = wp.min(wb + chunk, extent)
            for r in range(wb, we):
                rr = race.row_rate[box, r]
                if rr > wp.float64(0.0):
                    first_pick = r
                    target_in_row_pick = target - prefix
                    prefix += rr
                    if target < prefix:
                        break
        if first_pick < 0:
            race.status[box] = -3
    first = wp.tile_sum(wp.tile(first_pick if tid == 0 else wp.int32(0)))[0]
    target_in_row = wp.tile_sum(
        wp.tile(target_in_row_pick if tid == 0 else wp.float64(0.0))
    )[0]
    return first, target_in_row


@no_type_check
@wp.func
def _select_second_from_slices(
    box: wp.int32,
    tid: wp.int32,
    bdim: wp.int32,
    first: wp.int32,
    extent: wp.int32,
    c_chunk: wp.int32,
    target_in_row: wp.float64,
    race: sck.Race,
    col_scratch: wp.array2d(dtype=wp.float64),
    slice_sums: wp.array2d(dtype=wp.float64),
):
    """Finish 2-level column CDF inversion after col_scratch/slice_sums fill."""
    second_pick = wp.int32(-1)
    if tid == 0:
        prefix = wp.float64(0.0)
        win_slice = wp.int32(-1)
        for sl_idx in range(bdim):
            ss = slice_sums[box, sl_idx]
            if ss > wp.float64(0.0):
                win_slice = sl_idx
                if target_in_row < prefix + ss:
                    break
                prefix += ss
        if win_slice >= 0:
            wb = first + win_slice * c_chunk
            we = wp.min(wb + c_chunk, extent)
            for col in range(wb, we):
                tm = col_scratch[box, col]
                if tm > wp.float64(0.0):
                    second_pick = col
                    prefix += tm
                    if target_in_row < prefix:
                        break
        if second_pick < 0:
            race.status[box] = -3
    return wp.tile_sum(wp.tile(second_pick if tid == 0 else wp.int32(0)))[0]


@no_type_check
@wp.kernel
def multi_event_brownian_tiled(  # noqa: C901
    state: sck.Cohorts,
    density: wp.array(dtype=wp.float64),
    race: sck.Race,
    forcing: sck.Forcing,
    transport: Transport,
    key: wp.array(dtype=wp.uint64),
    counter: wp.array(dtype=wp.uint64),
    duration: wp.float64,
    max_events: wp.int32,
    pair_budget: wp.int64,
    col_scratch: wp.array2d(dtype=wp.float64),
    row_recompute: wp.array2d(dtype=wp.int32),
    sg_last: wp.array2d(dtype=wp.int32),
    slice_sums: wp.array2d(dtype=wp.float64),
):
    """Block-cooperative O(S) incremental multi-event Brownian sampler."""
    box, tid = wp.tid()
    bdim = wp.block_dim()
    slots = state.count.shape[1]
    pop_loc = wp.float64(0.0)
    live_loc = wp.int32(0)
    s = tid
    while s < slots:
        c = state.count[box, s]
        if c > wp.float64(0.0):
            pop_loc += c
            live_loc += 1
        s += bdim
    total_pop = wp.tile_sum(wp.tile(pop_loc))[0]
    total_live = wp.tile_sum(wp.tile(live_loc))[0]
    since_refresh = wp.int32(0)
    keep_running = wp.tile_sum(
        wp.tile(
            wp.int32(1) if (tid == 0 and race.status[box] == 0) else wp.int32(0)
        )
    )[0]

    while keep_running != 0:
        extent = race.extent[box]
        target_pick = wp.float64(0.0)
        delay_pick = wp.float64(0.0)
        if tid == 0:
            delay_pick = sck._wait_for_event(
                box, race, key[box], counter, duration
            )
            if race.status[box] == 0:
                if race.events[box] >= max_events:
                    race.status[box] = -1
                else:
                    target_pick = (
                        sck._ticket(key[box], counter[box]) * race.rate[box]
                    )
        target = wp.tile_sum(
            wp.tile(target_pick if tid == 0 else wp.float64(0.0))
        )[0]
        first = wp.int32(-1)
        target_in_row = wp.float64(0.0)
        if race.status[box] == 0:
            first, target_in_row = _select_first_2level(
                box, tid, bdim, extent, target, race, slice_sums
            )
        second = wp.int32(-1)
        if race.status[box] == 0:
            ncols = extent - first
            c_chunk = (ncols + bdim - 1) // bdim
            c_begin = first + tid * c_chunk
            c_end = wp.min(c_begin + c_chunk, extent)
            c_sum = wp.float64(0.0)
            for col in range(c_begin, c_end):
                tm = _brownian_propensity_fast(
                    box, first, col, state, race, forcing, transport
                )
                col_scratch[box, col] = tm
                if tm > wp.float64(0.0):
                    c_sum += tm
            slice_sums[box, tid] = c_sum
            _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

            second = _select_second_from_slices(
                box,
                tid,
                bdim,
                first,
                extent,
                c_chunk,
                target_in_row,
                race,
                col_scratch,
                slice_sums,
            )

        if race.status[box] == 0:
            o1 = state.origin[box, first]
            sg1 = state.subgroup[box, first] if o1 >= 0 else wp.int32(-1)
            o2 = state.origin[box, second]
            sg2 = state.subgroup[box, second] if o2 >= 0 else wp.int32(-1)

            # Pre-debit subtraction bounded by sg_last
            i = tid
            while i < extent:
                rr = race.row_rate[box, i]
                row_recompute[box, i] = wp.int32(0)
                if i != first and i != second:
                    if i < first:
                        old_p1 = _brownian_propensity_fast(
                            box, i, first, state, race, forcing, transport
                        )
                        if old_p1 > wp.float64(0.5) * rr and rr > wp.float64(
                            0.0
                        ):
                            row_recompute[box, i] = wp.int32(1)
                        rr -= old_p1
                    if second != first and i < second:
                        old_p2 = _brownian_propensity_fast(
                            box, i, second, state, race, forcing, transport
                        )
                        if old_p2 > wp.float64(0.5) * rr and rr > wp.float64(
                            0.0
                        ):
                            row_recompute[box, i] = wp.int32(1)
                        rr -= old_p2
                    o_i = state.origin[box, i]
                    sg_i = state.subgroup[box, i] if o_i >= 0 else wp.int32(-1)
                    if sg_i >= 0 and (sg_i == sg1 or sg_i == sg2):
                        j_stop = extent
                        if sg_i < sg_last.shape[1]:
                            j_stop = wp.min(extent, sg_last[box, sg_i] + 1)
                        for j in range(i, j_stop):
                            if (
                                j != first
                                and j != second
                                and state.origin[box, j] >= 0
                                and state.subgroup[box, j] == sg_i
                            ):
                                old_ps = _brownian_propensity_fast(
                                    box, i, j, state, race, forcing, transport
                                )
                                if old_ps > wp.float64(
                                    0.5
                                ) * rr and rr > wp.float64(0.0):
                                    row_recompute[box, i] = wp.int32(1)
                                rr -= old_ps
                race.row_rate[box, i] = rr
                i += bdim
            _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

            first_new, second_new, daughter, total_pop, total_live = (
                _parallel_compact_and_insert(
                    box,
                    tid,
                    bdim,
                    first,
                    second,
                    sg1,
                    sg2,
                    delay_pick,
                    extent,
                    slots,
                    total_pop,
                    total_live,
                    duration,
                    pair_budget,
                    BROWNIAN_MECHANISM_FLAG,
                    False,
                    state,
                    density,
                    race,
                    forcing,
                    transport,
                    counter,
                    row_recompute,
                )
            )

            if race.status[box] == 0:
                new_extent = race.extent[box]
                if new_extent == 0:
                    if tid == 0:
                        race.rate[box] = wp.float64(0.0)
                    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]
                else:
                    since_refresh += 1
                    bad = int(0)
                    if since_refresh >= _REFRESH_PERIOD:
                        since_refresh = wp.int32(0)
                        i = tid
                        while i < new_extent:
                            rt = wp.float64(0.0)
                            if state.count[box, i] > wp.float64(0.0):
                                for j in range(i, new_extent):
                                    tm = _brownian_propensity_fast(
                                        box,
                                        i,
                                        j,
                                        state,
                                        race,
                                        forcing,
                                        transport,
                                    )
                                    if not wp.isfinite(tm) or tm < wp.float64(
                                        0.0
                                    ):
                                        bad = 1
                                        break
                                    rt += tm
                            race.row_rate[box, i] = rt
                            i += bdim
                    else:
                        if tid == 0:
                            if first_new >= 0:
                                row_recompute[box, first_new] = 1
                            if second_new >= 0:
                                row_recompute[box, second_new] = 1
                        _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

                        i = tid
                        while i < new_extent:
                            if row_recompute[box, i] == 0:
                                if i == daughter:
                                    tm = _brownian_propensity_fast(
                                        box,
                                        daughter,
                                        daughter,
                                        state,
                                        race,
                                        forcing,
                                        transport,
                                    )
                                    if not wp.isfinite(tm) or tm < wp.float64(
                                        0.0
                                    ):
                                        bad = 1
                                    race.row_rate[box, i] = tm
                                else:
                                    rr = race.row_rate[box, i]
                                    if first_new >= 0 and i < first_new:
                                        p1 = _brownian_propensity_fast(
                                            box,
                                            i,
                                            first_new,
                                            state,
                                            race,
                                            forcing,
                                            transport,
                                        )
                                        if not wp.isfinite(
                                            p1
                                        ) or p1 < wp.float64(0.0):
                                            bad = 1
                                        rr += p1
                                    if (
                                        second_new >= 0
                                        and second_new != first_new
                                        and i < second_new
                                    ):
                                        p2 = _brownian_propensity_fast(
                                            box,
                                            i,
                                            second_new,
                                            state,
                                            race,
                                            forcing,
                                            transport,
                                        )
                                        if not wp.isfinite(
                                            p2
                                        ) or p2 < wp.float64(0.0):
                                            bad = 1
                                        rr += p2
                                    pd = _brownian_propensity_fast(
                                        box,
                                        i,
                                        daughter,
                                        state,
                                        race,
                                        forcing,
                                        transport,
                                    )
                                    if not wp.isfinite(pd) or pd < wp.float64(
                                        0.0
                                    ):
                                        bad = 1
                                    rr += pd
                                    o_i = state.origin[box, i]
                                    sg_i = (
                                        state.subgroup[box, i]
                                        if o_i >= 0
                                        else wp.int32(-1)
                                    )
                                    if sg_i >= 0 and (
                                        sg_i == sg1 or sg_i == sg2
                                    ):
                                        j_stop = new_extent
                                        if sg_i < sg_last.shape[1]:
                                            j_stop = wp.min(
                                                new_extent,
                                                sg_last[box, sg_i] + 1,
                                            )
                                        for j in range(i, j_stop):
                                            if (
                                                j != first_new
                                                and j != second_new
                                                and state.origin[box, j] >= 0
                                                and state.subgroup[box, j]
                                                == sg_i
                                            ):
                                                ps = _brownian_propensity_fast(
                                                    box,
                                                    i,
                                                    j,
                                                    state,
                                                    race,
                                                    forcing,
                                                    transport,
                                                )
                                                if not wp.isfinite(
                                                    ps
                                                ) or ps < wp.float64(0.0):
                                                    bad = 1
                                                rr += ps
                                    if (not wp.isfinite(rr)) or rr < wp.float64(
                                        0.0
                                    ):
                                        row_recompute[box, i] = 1
                                    else:
                                        race.row_rate[box, i] = rr
                            i += bdim
                        _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

                        # Cooperatively recompute marked rows across block!
                        scan_from = int(0)
                        keep_fix = int(1)
                        while keep_fix != 0:
                            cand = new_extent
                            r_i = scan_from + tid
                            while r_i < new_extent:
                                if row_recompute[box, r_i] != 0 and r_i < cand:
                                    cand = r_i
                                r_i += bdim
                            next_r = wp.tile_min(wp.tile(cand))[0]
                            if next_r >= new_extent:
                                keep_fix = int(0)
                            else:
                                loc = wp.float64(0.0)
                                j = next_r + tid
                                while j < new_extent:
                                    tm = _brownian_propensity_fast(
                                        box,
                                        next_r,
                                        j,
                                        state,
                                        race,
                                        forcing,
                                        transport,
                                    )
                                    if not wp.isfinite(tm) or tm < wp.float64(
                                        0.0
                                    ):
                                        bad = 1
                                        break
                                    loc += tm
                                    j += bdim
                                rt_c = wp.tile_sum(wp.tile(loc))[0]
                                if tid == 0:
                                    race.row_rate[box, next_r] = rt_c
                                    row_recompute[box, next_r] = 0
                                scan_from = next_r + 1
                    if bad != 0:
                        wp.atomic_min(race.status, box, -3)

                    sum_loc = wp.float64(0.0)
                    r_idx = tid
                    while r_idx < new_extent:
                        sum_loc += race.row_rate[box, r_idx]
                        r_idx += bdim
                    tot_rate = wp.tile_sum(wp.tile(sum_loc))[0]
                    if tid == 0:
                        if not wp.isfinite(tot_rate):
                            race.status[box] = -3
                        else:
                            race.rate[box] = tot_rate
        keep_running = wp.tile_sum(
            wp.tile(
                wp.int32(1)
                if (tid == 0 and race.status[box] == 0)
                else wp.int32(0)
            )
        )[0]


@no_type_check
@wp.kernel
def general_select_and_collide_tiled(  # noqa: C901
    state: sck.Cohorts,
    density: wp.array(dtype=wp.float64),
    race: sck.Race,
    forcing: sck.Forcing,
    mask: wp.int32,
    capture: CaptureData,
    transport: Transport,
    key: wp.array(dtype=wp.uint64),
    counter: wp.array(dtype=wp.uint64),
    duration: wp.float64,
    max_events: wp.int32,
    pair_budget: wp.int64,
    density_override: wp.float64,
    col_scratch: wp.array2d(dtype=wp.float64),
    row_recompute: wp.array2d(dtype=wp.int32),
    sg_last: wp.array2d(dtype=wp.int32),
    slice_sums: wp.array2d(dtype=wp.float64),
    event_meta: wp.array2d(dtype=wp.int32),
):
    """Low-register select + pre-debit + collide for general mechanisms.

    ``event_meta[box, :]`` stores
    ``[first_new, second_new, daughter, sg1, sg2, active_flag]``.
    """
    box, tid = wp.tid()
    bdim = wp.block_dim()
    if tid == 0:
        event_meta[box, 5] = wp.int32(0)
    if block_status(race.status, box, tid) != 0:
        return
    extent = race.extent[box]
    mean_settling = (
        mask & SEDIMENTATION_SP2016_MECHANISM_FLAG
    ) != 0 and density_override < wp.float64(0.0)
    target_pick = wp.float64(0.0)
    delay_pick = wp.float64(0.0)
    if tid == 0:
        delay_pick = sck._wait_for_event(box, race, key[box], counter, duration)
        if race.status[box] == 0:
            if race.events[box] >= max_events:
                race.status[box] = -1
            else:
                target_pick = (
                    sck._ticket(key[box], counter[box]) * race.rate[box]
                )
    target = wp.tile_sum(wp.tile(target_pick if tid == 0 else wp.float64(0.0)))[
        0
    ]
    if race.status[box] != 0:
        return

    first, target_in_row = _select_first_2level(
        box, tid, bdim, extent, target, race, slice_sums
    )
    if race.status[box] != 0:
        return

    # Call site #1: parallel column scan for row `first`.
    ncols = extent - first
    c_chunk = (ncols + bdim - 1) // bdim
    c_begin = first + tid * c_chunk
    c_end = wp.min(c_begin + c_chunk, extent)
    c_sum = wp.float64(0.0)
    for col in range(c_begin, c_end):
        tm = _general_propensity_fast(
            box, first, col, state, race, forcing, mask, capture, transport
        )
        col_scratch[box, col] = tm
        if tm > wp.float64(0.0):
            c_sum += tm
    slice_sums[box, tid] = c_sum
    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

    second = _select_second_from_slices(
        box,
        tid,
        bdim,
        first,
        extent,
        c_chunk,
        target_in_row,
        race,
        col_scratch,
        slice_sums,
    )
    if race.status[box] != 0:
        return

    o1 = state.origin[box, first]
    sg1 = state.subgroup[box, first] if o1 >= 0 else wp.int32(-1)
    o2 = state.origin[box, second]
    sg2 = state.subgroup[box, second] if o2 >= 0 else wp.int32(-1)

    # Pre-debit subtraction in a single compact loop (call site #2!)
    if not mean_settling:
        i = tid
        while i < extent:
            rr = race.row_rate[box, i]
            row_recompute[box, i] = wp.int32(0)
            if i != first and i != second:
                o_i = state.origin[box, i]
                sg_i = state.subgroup[box, i] if o_i >= 0 else wp.int32(-1)
                is_sg = sg_i >= 0 and (sg_i == sg1 or sg_i == sg2)
                for step_k in range(2):
                    col_j = first if step_k == 0 else second
                    if (step_k == 0 or second != first) and i < col_j:
                        old_p = _general_propensity_fast(
                            box,
                            i,
                            col_j,
                            state,
                            race,
                            forcing,
                            mask,
                            capture,
                            transport,
                        )
                        if old_p > wp.float64(0.5) * rr and rr > wp.float64(
                            0.0
                        ):
                            row_recompute[box, i] = wp.int32(1)
                        rr -= old_p
                if is_sg:
                    row_recompute[box, i] = wp.int32(1)
            race.row_rate[box, i] = rr
            i += bdim
        _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

    # Count live & pop for thread 0
    pop_loc = wp.float64(0.0)
    live_loc = wp.int32(0)
    s = tid
    while s < extent:
        c = state.count[box, s]
        if c > wp.float64(0.0):
            pop_loc += c
            live_loc += 1
        s += bdim
    total_pop = wp.tile_sum(wp.tile(pop_loc))[0]
    total_live = wp.tile_sum(wp.tile(live_loc))[0]

    if tid == 0:
        first_new, second_new, daughter, _unused_pop, _unused_live = (
            _apply_collision_tid0(
                box,
                first,
                second,
                sg1,
                sg2,
                delay_pick,
                extent,
                state.count.shape[1],
                total_pop,
                total_live,
                duration,
                pair_budget,
                mask,
                mean_settling,
                state,
                density,
                race,
                forcing,
                transport,
                counter,
                row_recompute,
            )
        )
        event_meta[box, 0] = first_new
        event_meta[box, 1] = second_new
        event_meta[box, 2] = daughter
        event_meta[box, 3] = sg1
        event_meta[box, 4] = sg2
        event_meta[box, 5] = wp.int32(1 if race.status[box] == 0 else 0)


@no_type_check
@wp.kernel
def general_post_update_tiled(  # noqa: C901
    state: sck.Cohorts,
    race: sck.Race,
    forcing: sck.Forcing,
    mask: wp.int32,
    capture: CaptureData,
    transport: Transport,
    row_recompute: wp.array2d(dtype=wp.int32),
    event_meta: wp.array2d(dtype=wp.int32),
):
    """Low-register post-debit O(S) row update for general mechanisms."""
    box, tid = wp.tid()
    if race.status[box] != 0 or event_meta[box, 5] == 0:
        return
    bdim = wp.block_dim()
    new_extent = race.extent[box]
    if new_extent == 0:
        if tid == 0:
            race.rate[box] = wp.float64(0.0)
        return
    first_new = event_meta[box, 0]
    second_new = event_meta[box, 1]
    daughter = event_meta[box, 2]

    bad = int(0)
    if tid == 0:
        if first_new >= 0:
            row_recompute[box, first_new] = 1
        if second_new >= 0:
            row_recompute[box, second_new] = 1
        if daughter >= 0 and daughter < new_extent:
            row_recompute[box, daughter] = 1
    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

    # Incremental O(1)-per-row update for unmarked rows (single call site!).
    i = tid
    while i < new_extent:
        if row_recompute[box, i] == 0:
            rr = race.row_rate[box, i]
            for step_k in range(3):
                col_j = daughter
                if step_k == 0:
                    col_j = first_new
                elif step_k == 1:
                    col_j = (
                        second_new if second_new != first_new else wp.int32(-1)
                    )
                if col_j >= 0 and i < col_j:
                    tm = _general_propensity_fast(
                        box,
                        i,
                        col_j,
                        state,
                        race,
                        forcing,
                        mask,
                        capture,
                        transport,
                    )
                    if not wp.isfinite(tm) or tm < wp.float64(0.0):
                        bad = 1
                        break
                    rr += tm
            if (not wp.isfinite(rr)) or rr < wp.float64(0.0):
                row_recompute[box, i] = 1
            else:
                race.row_rate[box, i] = rr
        i += bdim
    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

    # Cooperatively recompute every marked row using all block threads!
    scan_from = int(0)
    keep_fix = int(1)
    while keep_fix != 0:
        cand = new_extent
        r_i = scan_from + tid
        while r_i < new_extent:
            if row_recompute[box, r_i] != 0 and r_i < cand:
                cand = r_i
            r_i += bdim
        next_r = wp.tile_min(wp.tile(cand))[0]
        if next_r >= new_extent:
            keep_fix = int(0)
        else:
            loc = wp.float64(0.0)
            j = next_r + tid
            while j < new_extent:
                tm = _general_propensity_fast(
                    box,
                    next_r,
                    j,
                    state,
                    race,
                    forcing,
                    mask,
                    capture,
                    transport,
                )
                if not wp.isfinite(tm) or tm < wp.float64(0.0):
                    bad = 1
                    break
                loc += tm
                j += bdim
            rt = wp.tile_sum(wp.tile(loc))[0]
            if tid == 0:
                race.row_rate[box, next_r] = rt
                row_recompute[box, next_r] = 0
            scan_from = next_r + 1
    if bad != 0:
        wp.atomic_min(race.status, box, -3)

    sum_loc = wp.float64(0.0)
    r_idx = tid
    while r_idx < new_extent:
        sum_loc += race.row_rate[box, r_idx]
        r_idx += bdim
    tot_rate = wp.tile_sum(wp.tile(sum_loc))[0]
    if tid == 0:
        if not wp.isfinite(tot_rate):
            race.status[box] = -3
        else:
            race.rate[box] = tot_rate


@no_type_check
@wp.kernel
def pipeline_compact_and_prepare_tiled(  # noqa: C901
    state: sck.Cohorts,
    density: wp.array(dtype=wp.float64),
    race: sck.Race,
    forcing: sck.Forcing,
    mask: wp.int32,
    transport: Transport,
    pair_budget: wp.int64,
    density_override: wp.float64,
    sg_last: wp.array2d(dtype=wp.int32),
):
    """Compact pipeline holes, compute properties, admit pairs and transport.

    Used by StatisticalWorkspace.collide (CUDA graph capture compatible!).
    """
    box, tid = wp.tid()
    if race.status[box] != 0:
        return
    bdim = wp.block_dim()
    slots = state.count.shape[1]

    # Check in parallel whether any empty hole precedes the last live slot.
    first_hole_loc = wp.int32(slots)
    last_live_loc = wp.int32(-1)
    sl = tid
    while sl < slots:
        if state.count[box, sl] > wp.float64(0.0):
            if sl > last_live_loc:
                last_live_loc = sl
        elif sl < first_hole_loc:
            first_hole_loc = sl
        sl += bdim
    first_hole = wp.tile_min(wp.tile(first_hole_loc))[0]
    last_live = wp.tile_max(wp.tile(last_live_loc))[0]

    # Compact holes on tid==0 ONLY when a hole precedes last_live.
    if tid == 0:
        if first_hole < last_live:
            dst = first_hole
            for sl in range(first_hole + 1, last_live + 1):
                if state.count[box, sl] > wp.float64(0.0):
                    for mat in range(state.mass.shape[2]):
                        state.mass[box, dst, mat] = state.mass[box, sl, mat]
                    state.count[box, dst] = state.count[box, sl]
                    state.charge[box, dst] = state.charge[box, sl]
                    state.origin[box, dst] = state.origin[box, sl]
                    state.subgroup[box, dst] = state.subgroup[box, sl]
                    state.count[box, sl] = wp.float64(0.0)
                    dst += 1
        _fill_box_gas(box, forcing, mask, transport)
    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

    # Zero subgroup_count and sg_last
    sg_len = race.subgroup_count.shape[1]
    idx = tid
    while idx < sg_len:
        race.subgroup_count[box, idx] = wp.float64(0.0)
        if idx < sg_last.shape[1]:
            sg_last[box, idx] = wp.int32(-1)
        idx += bdim
    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

    # Parallel member_properties + admit_pairs
    pop = wp.float64(0.0)
    live = wp.int32(0)
    end = wp.int32(0)
    dens_sum = wp.float64(0.0)
    sl = tid
    while sl < slots:
        c = state.count[box, sl]
        if c > wp.float64(0.0):
            sck._member_properties(box, sl, state, density, race)
            if state.origin[box, sl] >= 0:
                sg = state.subgroup[box, sl]
                wp.atomic_add(race.subgroup_count, box, sg, c)
                if sg < sg_last.shape[1]:
                    wp.atomic_max(sg_last, box, sg, sl)
            pop += c
            live += 1
            if sl + 1 > end:
                end = sl + 1
            if density_override < wp.float64(0.0):
                rad = race.radius[box, sl]
                dens_sum += race.wet_mass[box, sl] / (_SPHERE * rad * rad * rad)
        sl += bdim

    total_pop = wp.tile_sum(wp.tile(pop))[0]
    total_live = wp.int64(wp.tile_sum(wp.tile(live))[0])
    max_end = wp.tile_max(wp.tile(end))[0]
    total_dens = wp.tile_sum(wp.tile(dens_sum))[0]
    if tid == 0:
        # A parallel sum can round across one and change RNG consumption.
        if forcing.max_batch_size > wp.float64(1.0):
            total_pop = _ordered_counts(box, max_end, state, race)
        if total_live * (total_live + wp.int64(1)) // wp.int64(2) > pair_budget:
            race.status[box] = -2
        else:
            race.extent[box] = max_end if total_pop > wp.float64(1.0) else 0
            race.settling_density[box] = density_override
            if density_override < wp.float64(0.0) and total_live > wp.int64(0):
                race.settling_density[box] = total_dens / wp.float64(total_live)
    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]
    if race.status[box] != 0:
        return
    ext = race.extent[box]
    sl = tid
    while sl < ext:
        _fill_member_transport(box, sl, state, race, forcing, mask, transport)
        sl += bdim


@no_type_check
@wp.kernel
def finish_pipeline_status(race: sck.Race):
    """Convert completed status 1 back to 0 for StatisticalWorkspace.scatter."""
    box = wp.tid()
    if race.status[box] == 1:
        race.status[box] = 0


@no_type_check
@wp.kernel
def pipeline_general_races_tiled(  # noqa: C901
    state: sck.Cohorts,
    density: wp.array(dtype=wp.float64),
    race: sck.Race,
    forcing: sck.Forcing,
    mask: wp.int32,
    capture: CaptureData,
    transport: Transport,
    key: wp.array(dtype=wp.uint64),
    counter: wp.array(dtype=wp.uint64),
    duration: wp.float64,
    max_events: wp.int32,
    pair_budget: wp.int64,
    density_override: wp.float64,
    col_scratch: wp.array2d(dtype=wp.float64),
    row_recompute: wp.array2d(dtype=wp.int32),
    slice_sums: wp.array2d(dtype=wp.float64),
):
    """Capture-safe block-cooperative general multi-event loop.

    Uses only 2 call sites to ``_general_propensity_fast`` to keep register
    pressure low and compilation fast, while parallelizing across all threads
    in the block.
    """
    box, tid = wp.tid()
    bdim = wp.block_dim()
    slots = state.count.shape[1]
    mean_settling = (
        mask & SEDIMENTATION_SP2016_MECHANISM_FLAG
    ) != 0 and density_override < wp.float64(0.0)
    pop_loc = wp.float64(0.0)
    live_loc = wp.int32(0)
    s = tid
    while s < slots:
        c = state.count[box, s]
        if c > wp.float64(0.0):
            pop_loc += c
            live_loc += 1
        s += bdim
    total_pop = wp.tile_sum(wp.tile(pop_loc))[0]
    total_live = wp.tile_sum(wp.tile(live_loc))[0]
    keep_running = wp.tile_sum(
        wp.tile(
            wp.int32(1) if (tid == 0 and race.status[box] == 0) else wp.int32(0)
        )
    )[0]

    while keep_running != 0:
        extent = race.extent[box]
        target_pick = wp.float64(0.0)
        delay_pick = wp.float64(0.0)
        if tid == 0:
            delay_pick = sck._wait_for_event(
                box, race, key[box], counter, duration
            )
            if race.status[box] == 0:
                if race.events[box] >= max_events:
                    race.status[box] = -1
                else:
                    target_pick = (
                        sck._ticket(key[box], counter[box]) * race.rate[box]
                    )
        target = wp.tile_sum(
            wp.tile(target_pick if tid == 0 else wp.float64(0.0))
        )[0]
        first = wp.int32(-1)
        target_in_row = wp.float64(0.0)
        if race.status[box] == 0:
            first, target_in_row = _select_first_2level(
                box, tid, bdim, extent, target, race, slice_sums
            )
        second = wp.int32(-1)
        if race.status[box] == 0:
            # Call site #1: parallel column evaluation for row `first`
            ncols = extent - first
            c_chunk = (ncols + bdim - 1) // bdim
            c_begin = first + tid * c_chunk
            c_end = wp.min(c_begin + c_chunk, extent)
            c_sum = wp.float64(0.0)
            for col in range(c_begin, c_end):
                tm = _general_propensity_fast(
                    box,
                    first,
                    col,
                    state,
                    race,
                    forcing,
                    mask,
                    capture,
                    transport,
                )
                col_scratch[box, col] = tm
                if tm > wp.float64(0.0):
                    c_sum += tm
            slice_sums[box, tid] = c_sum
            _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

            second = _select_second_from_slices(
                box,
                tid,
                bdim,
                first,
                extent,
                c_chunk,
                target_in_row,
                race,
                col_scratch,
                slice_sums,
            )
        # The selected column is already block-uniform. Only the writer
        # should read the parent metadata that compaction can overwrite.
        if second >= 0:
            if tid == 0:
                o1 = state.origin[box, first]
                sg1 = state.subgroup[box, first] if o1 >= 0 else wp.int32(-1)
                o2 = state.origin[box, second]
                sg2 = state.subgroup[box, second] if o2 >= 0 else wp.int32(-1)
                (
                    _fn_unused,
                    _sn_unused,
                    _dn_unused,
                    total_pop,
                    total_live,
                ) = _apply_collision_tid0(
                    box,
                    first,
                    second,
                    sg1,
                    sg2,
                    delay_pick,
                    extent,
                    slots,
                    total_pop,
                    total_live,
                    duration,
                    pair_budget,
                    mask,
                    mean_settling,
                    state,
                    density,
                    race,
                    forcing,
                    transport,
                    counter,
                    row_recompute,
                )
            if block_status(race.status, box, tid) == 0:
                new_extent = race.extent[box]
                if new_extent == 0:
                    if tid == 0:
                        race.rate[box] = wp.float64(0.0)
                    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]
                else:
                    if mean_settling:
                        d_loc = wp.float64(0.0)
                        lv_loc = wp.int32(0)
                        sl = tid
                        while sl < new_extent:
                            if state.count[box, sl] > wp.float64(0.0):
                                rad = race.radius[box, sl]
                                d_loc += race.wet_mass[box, sl] / (
                                    _SPHERE * rad * rad * rad
                                )
                                lv_loc += 1
                            sl += bdim
                        d_tot = wp.tile_sum(wp.tile(d_loc))[0]
                        lv_tot = wp.tile_sum(wp.tile(lv_loc))[0]
                        if tid == 0 and lv_tot > 0:
                            race.settling_density[box] = d_tot / wp.float64(
                                lv_tot
                            )
                        _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]
                        sl = tid
                        while sl < new_extent:
                            _fill_member_transport(
                                box, sl, state, race, forcing, mask, transport
                            )
                            sl += bdim
                        _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

                    # Call site #2: parallel upper-triangle row rebuild
                    i = tid
                    bad = int(0)
                    while i < new_extent:
                        rt = wp.float64(0.0)
                        if state.count[box, i] > wp.float64(0.0):
                            for j in range(i, new_extent):
                                tm = _general_propensity_fast(
                                    box,
                                    i,
                                    j,
                                    state,
                                    race,
                                    forcing,
                                    mask,
                                    capture,
                                    transport,
                                )
                                if not wp.isfinite(tm) or tm < wp.float64(0.0):
                                    bad = 1
                                    break
                                rt += tm
                        race.row_rate[box, i] = rt
                        i += bdim
                    if bad != 0:
                        wp.atomic_min(race.status, box, -3)

                    sum_loc = wp.float64(0.0)
                    r_idx = tid
                    while r_idx < new_extent:
                        sum_loc += race.row_rate[box, r_idx]
                        r_idx += bdim
                    tot_rate = wp.tile_sum(wp.tile(sum_loc))[0]
                    if tid == 0:
                        if not wp.isfinite(tot_rate):
                            race.status[box] = -3
                        else:
                            race.rate[box] = tot_rate
        keep_running = wp.tile_sum(
            wp.tile(
                wp.int32(1)
                if (tid == 0 and race.status[box] == 0)
                else wp.int32(0)
            )
        )[0]


@no_type_check
@wp.func
def _add_tile_weight(
    box: wp.int32,
    bin_id: wp.int32,
    slot_idx: wp.int32,
    delta: wp.float64,
    n_tiles: wp.int32,
    envelope: ssf.Envelope,
):
    """Apply an O(n_tiles) weight delta to one bin's tile prefix and total."""
    if delta == wp.float64(0.0):
        return
    t0 = slot_idx // _TILE_SLOTS
    for t_i in range(t0, n_tiles):
        envelope.tile_prefix[box, bin_id, t_i] += delta
    envelope.maxima[box, bin_id, 0] = envelope.tile_prefix[
        box, bin_id, n_tiles - 1
    ]


@no_type_check
@wp.func
def _daughter_bin_ok(
    box: wp.int32,
    d_slot: wp.int32,
    extent: wp.int32,
    fn: wp.int32,
    sn: wp.int32,
    race: sck.Race,
    transport: Transport,
    envelope: ssf.Envelope,
):
    """Update bin maxima in-place if daughter fits within current bounds."""
    if race.status[box] != 0 or d_slot != extent or fn < 0 or sn < 0:
        return wp.int32(1)
    d_rad = race.radius[box, d_slot]
    r_lo = envelope.radius_range[box, 0]
    r_hi = envelope.radius_range[box, 1]
    if d_rad < r_lo or d_rad > r_hi:
        return wp.int32(1)
    d_diff = transport.diffusivity[box, d_slot]
    d_len = transport.collection_length[box, d_slot]
    d_spd = transport.thermal_speed[box, d_slot]
    if (
        not wp.isfinite(d_diff)
        or not wp.isfinite(d_len)
        or not wp.isfinite(d_spd)
    ):
        return wp.int32(1)
    lo_l = wp.log(r_lo)
    wd = wp.log(r_hi) - lo_l
    d_grp = int(0)
    if wd > wp.float64(0.0):
        pos = wp.float64(_BIN_COUNT) * (wp.log(d_rad) - lo_l) / wd
        d_grp = wp.clamp(wp.int32(pos), 0, _BIN_COUNT - 1)
    envelope.bin_index[box, d_slot] = d_grp
    envelope.maxima[box, d_grp, 1] = wp.max(
        envelope.maxima[box, d_grp, 1], d_rad
    )
    envelope.maxima[box, d_grp, 2] = wp.max(
        envelope.maxima[box, d_grp, 2], d_diff
    )
    envelope.maxima[box, d_grp, 3] = wp.max(
        envelope.maxima[box, d_grp, 3], wp.abs(d_len)
    )
    envelope.maxima[box, d_grp, 4] = wp.max(
        envelope.maxima[box, d_grp, 4], d_spd
    )
    return wp.int32(0)


@no_type_check
@wp.kernel
def size_first_device_loop_tiled(  # noqa: C901
    state: sck.Cohorts,
    density: wp.array(dtype=wp.float64),
    race: sck.Race,
    forcing: sck.Forcing,
    transport: Transport,
    envelope: ssf.Envelope,
    key: wp.array(dtype=wp.uint64),
    counter: wp.array(dtype=wp.uint64),
    duration: wp.float64,
    max_events: wp.int32,
    max_proposals: wp.int32,
    init_slots: wp.int32,
    row_recompute: wp.array2d(dtype=wp.int32),
    slice_sums: wp.array2d(dtype=wp.float64),
):
    """Device-resident Brownian size-first sampler with cached transport.

    Retains exact RNG consumption and event law of the reference 9-kernel loop
    while eliminating host synchronization between accepted events and
    applying O(1) incremental tile updates when radius bounds are unchanged.
    """
    box, tid = wp.tid()
    if race.status[box] != 0:
        return
    bdim = wp.block_dim()
    slots = state.count.shape[1]
    scan_limit = wp.min(slots, init_slots)

    if tid == 0:
        _fill_box_gas(box, forcing, BROWNIAN_MECHANISM_FLAG, transport)
    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

    sg_len = race.subgroup_count.shape[1]
    idx = tid
    while idx < sg_len:
        race.subgroup_count[box, idx] = wp.float64(0.0)
        idx += bdim
    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

    pop_loc = wp.float64(0.0)
    live_loc = wp.int32(0)
    end_loc = wp.int32(0)
    sl = tid
    while sl < scan_limit:
        c = state.count[box, sl]
        if c > wp.float64(0.0):
            sck._member_properties(box, sl, state, density, race)
            _fill_member_transport(
                box,
                sl,
                state,
                race,
                forcing,
                BROWNIAN_MECHANISM_FLAG,
                transport,
            )
            if state.origin[box, sl] >= 0:
                wp.atomic_add(
                    race.subgroup_count, box, state.subgroup[box, sl], c
                )
            pop_loc += c
            live_loc += 1
            if sl + 1 > end_loc:
                end_loc = sl + 1
        sl += bdim
    total_pop = wp.tile_sum(wp.tile(pop_loc))[0]
    total_live = wp.tile_sum(wp.tile(live_loc))[0]
    max_end = wp.tile_max(wp.tile(end_loc))[0]
    if tid == 0:
        race.extent[box] = max_end if total_pop > wp.float64(1.0) else 0
    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

    n_tiles = envelope.tile_prefix.shape[2]
    full_rebuild = wp.int32(1)
    keep_running = wp.tile_sum(
        wp.tile(
            wp.int32(1) if (tid == 0 and race.status[box] == 0) else wp.int32(0)
        )
    )[0]

    while keep_running != 0:
        extent = race.extent[box]
        if extent == 0:
            if tid == 0:
                race.rate[box] = wp.float64(0.0)
                race.status[box] = 1
            keep_running = wp.int32(0)
        else:
            active_tiles = (extent + _TILE_SLOTS - 1) // _TILE_SLOTS
            if full_rebuild != 0:
                g = tid
                while g < _BIN_COUNT:
                    for f in range(5):
                        envelope.maxima[box, g, f] = wp.float64(0.0)
                    for tile in range(n_tiles):
                        envelope.tile_prefix[box, g, tile] = wp.float64(0.0)
                    g += bdim
                r_min_loc = wp.float64(wp.inf)
                r_max_loc = wp.float64(0.0)
                sl = tid
                while sl < extent:
                    rad = race.radius[box, sl]
                    if rad < r_min_loc:
                        r_min_loc = rad
                    if rad > r_max_loc:
                        r_max_loc = rad
                    sl += bdim
                r_min = wp.tile_min(wp.tile(r_min_loc))[0]
                r_max = wp.tile_max(wp.tile(r_max_loc))[0]
                if tid == 0:
                    envelope.radius_range[box, 0] = r_min
                    envelope.radius_range[box, 1] = r_max
                _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

                low_log = wp.log(r_min)
                width = wp.log(r_max) - low_log
                sl = tid
                while sl < extent:
                    rad = race.radius[box, sl]
                    grp = int(0)
                    if width > wp.float64(0.0):
                        pos = (
                            wp.float64(_BIN_COUNT)
                            * (wp.log(rad) - low_log)
                            / width
                        )
                        grp = wp.clamp(wp.int32(pos), 0, _BIN_COUNT - 1)
                    envelope.bin_index[box, sl] = grp
                    d = transport.diffusivity[box, sl]
                    ln = transport.collection_length[box, sl]
                    sp = transport.thermal_speed[box, sl]
                    if (
                        not wp.isfinite(d)
                        or not wp.isfinite(ln)
                        or not wp.isfinite(sp)
                    ):
                        wp.atomic_min(race.status, box, -3)
                    else:
                        wp.atomic_max(envelope.maxima, box, grp, 1, rad)
                        wp.atomic_max(envelope.maxima, box, grp, 2, d)
                        wp.atomic_max(envelope.maxima, box, grp, 3, wp.abs(ln))
                        wp.atomic_max(envelope.maxima, box, grp, 4, sp)
                    sl += bdim
                _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]
                if race.status[box] == 0:
                    tile_idx = tid
                    while tile_idx < active_tiles:
                        start_s = tile_idx * _TILE_SLOTS
                        stop_s = wp.min(start_s + _TILE_SLOTS, extent)
                        for s_idx in range(start_s, stop_s):
                            grp = envelope.bin_index[box, s_idx]
                            envelope.tile_prefix[box, grp, tile_idx] += wp.max(
                                state.count[box, s_idx], wp.float64(1.0)
                            )
                        tile_idx += bdim
                    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

                    g = tid
                    while g < _BIN_COUNT:
                        tot = wp.float64(0.0)
                        for tile in range(n_tiles):
                            if tile < active_tiles:
                                tot += envelope.tile_prefix[box, g, tile]
                            envelope.tile_prefix[box, g, tile] = tot
                        envelope.maxima[box, g, 0] = tot
                        g += bdim
                    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

            if race.status[box] == 0:
                vol = forcing.volume[box]
                pair = tid
                while pair < _BIN_COUNT * _BIN_COUNT:
                    g1 = pair // _BIN_COUNT
                    g2 = pair % _BIN_COUNT
                    w1 = envelope.maxima[box, g1, 0]
                    w2 = envelope.maxima[box, g2, 0]
                    rt = wp.float64(0.0)
                    if w1 > wp.float64(0.0) and w2 > wp.float64(0.0):
                        g1_l = envelope.maxima[box, g1, 3]
                        v1_s = envelope.maxima[box, g1, 4]
                        kb = _BOUND_PAD * _brownian_pair_fast(
                            envelope.maxima[box, g1, 1],
                            envelope.maxima[box, g2, 1],
                            envelope.maxima[box, g1, 2],
                            envelope.maxima[box, g2, 2],
                            g1_l * g1_l,
                            envelope.maxima[box, g2, 3],
                            v1_s * v1_s,
                            envelope.maxima[box, g2, 4],
                        )
                        rt = sck._scaled_pair_rate(kb, w1, w2, vol)
                    envelope.cumulative[box, pair] = rt
                    pair += bdim
                _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

                # Parallel 2-level prefix sum over 32x32=1024 bin-pair hazards!
                row_g = tid
                while row_g < _BIN_COUNT:
                    row_base = row_g * _BIN_COUNT
                    rs = wp.float64(0.0)
                    for col_g in range(_BIN_COUNT):
                        rs += envelope.cumulative[box, row_base + col_g]
                        envelope.cumulative[box, row_base + col_g] = rs
                    slice_sums[box, row_g] = rs
                    row_g += bdim
                _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

                if tid == 0:
                    rtot = wp.float64(0.0)
                    for r_i in range(_BIN_COUNT):
                        rtot += slice_sums[box, r_i]
                        slice_sums[box, r_i] = rtot
                _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

                row_g = tid
                while row_g < _BIN_COUNT:
                    if row_g > 0:
                        off = slice_sums[box, row_g - 1]
                        row_base = row_g * _BIN_COUNT
                        for col_g in range(_BIN_COUNT):
                            envelope.cumulative[box, row_base + col_g] += off
                    row_g += bdim
                _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

                acc_flag_p = wp.int32(0)
                acc_f_p = wp.int32(0)
                acc_s_p = wp.int32(0)
                acc_b1_p = wp.int32(0)
                acc_b2_p = wp.int32(0)
                acc_w1_p = wp.float64(0.0)
                acc_w2_p = wp.float64(0.0)
                acc_delay_p = wp.float64(0.0)
                if tid == 0:
                    tot = slice_sums[box, _BIN_COUNT - 1]
                    if not wp.isfinite(tot) or tot < wp.float64(0.0):
                        race.status[box] = -3
                    else:
                        race.rate[box] = tot
                        keep_thin = int(1)
                        while race.status[box] == 0 and keep_thin != 0:
                            delay = sck._wait_for_event(
                                box, race, key[box], counter, duration
                            )
                            if race.status[box] != 0:
                                keep_thin = int(0)
                            elif envelope.proposals[box] >= max_proposals:
                                race.status[box] = -8
                                keep_thin = int(0)
                            else:
                                cursor = counter[box]
                                if cursor > _LAST_FOUR:
                                    race.status[box] = -4
                                    keep_thin = int(0)
                                else:
                                    first, second, first_bin, second_bin = (
                                        ssf._draw_members(
                                            state,
                                            race,
                                            envelope,
                                            box,
                                            key[box],
                                            cursor,
                                        )
                                    )
                                    if first < 0 or second < 0:
                                        race.status[box] = -3
                                        keep_thin = int(0)
                                    else:
                                        old_w1 = wp.max(
                                            state.count[box, first],
                                            wp.float64(1.0),
                                        )
                                        old_w2 = wp.max(
                                            state.count[box, second],
                                            wp.float64(1.0),
                                        )
                                        upper = sck._scaled_pair_rate(
                                            ssf._kernel_bound(
                                                envelope,
                                                box,
                                                first_bin,
                                                second_bin,
                                            ),
                                            old_w1,
                                            old_w2,
                                            vol,
                                        )
                                        target = _brownian_propensity_fast(
                                            box,
                                            first,
                                            second,
                                            state,
                                            race,
                                            forcing,
                                            transport,
                                        )
                                        if first != second:
                                            target *= wp.float64(0.5)
                                        if (
                                            not wp.isfinite(target)
                                            or target < wp.float64(0.0)
                                            or target > upper
                                            or upper <= wp.float64(0.0)
                                        ):
                                            race.status[box] = -3
                                            keep_thin = int(0)
                                        else:
                                            envelope.proposals[box] += 1
                                            if (
                                                sck._ticket(
                                                    key[box],
                                                    cursor + wp.uint64(3),
                                                )
                                                >= target / upper
                                            ):
                                                counter[box] = (
                                                    cursor + wp.uint64(4)
                                                )
                                                race.elapsed[box] += delay
                                                if (
                                                    race.elapsed[box]
                                                    >= duration
                                                ):
                                                    race.status[box] = 1
                                            elif race.events[box] >= max_events:
                                                race.status[box] = -1
                                                keep_thin = int(0)
                                            else:
                                                counter[box] = (
                                                    cursor + wp.uint64(3)
                                                )
                                                acc_flag_p = wp.int32(1)
                                                acc_delay_p = delay
                                                if first <= second:
                                                    acc_f_p = first
                                                    acc_s_p = second
                                                    acc_b1_p = first_bin
                                                    acc_b2_p = second_bin
                                                    acc_w1_p = old_w1
                                                    acc_w2_p = old_w2
                                                else:
                                                    acc_f_p = second
                                                    acc_s_p = first
                                                    acc_b1_p = second_bin
                                                    acc_b2_p = first_bin
                                                    acc_w1_p = old_w2
                                                    acc_w2_p = old_w1
                                                keep_thin = int(0)
                acc_flag = wp.tile_sum(
                    wp.tile(acc_flag_p if tid == 0 else wp.int32(0))
                )[0]
                acc_f = wp.tile_sum(
                    wp.tile(acc_f_p if tid == 0 else wp.int32(0))
                )[0]
                acc_s = wp.tile_sum(
                    wp.tile(acc_s_p if tid == 0 else wp.int32(0))
                )[0]
                acc_delay = wp.tile_sum(
                    wp.tile(acc_delay_p if tid == 0 else wp.float64(0.0))
                )[0]
                next_rebuild_pick = wp.int32(1)
                if acc_flag != 0:
                    o1 = state.origin[box, acc_f]
                    sg1 = (
                        state.subgroup[box, acc_f] if o1 >= 0 else wp.int32(-1)
                    )
                    o2 = state.origin[box, acc_s]
                    sg2 = (
                        state.subgroup[box, acc_s] if o2 >= 0 else wp.int32(-1)
                    )
                    fn, sn, d_slot, total_pop, total_live = (
                        _parallel_compact_and_insert(
                            box,
                            tid,
                            bdim,
                            acc_f,
                            acc_s,
                            sg1,
                            sg2,
                            acc_delay,
                            extent,
                            slots,
                            total_pop,
                            total_live,
                            duration,
                            _MAX_PAIR_BUDGET,
                            BROWNIAN_MECHANISM_FLAG,
                            False,
                            state,
                            density,
                            race,
                            forcing,
                            transport,
                            counter,
                            row_recompute,
                        )
                    )
                    if tid == 0:
                        next_rebuild_pick = _daughter_bin_ok(
                            box,
                            d_slot,
                            extent,
                            fn,
                            sn,
                            race,
                            transport,
                            envelope,
                        )
                        if next_rebuild_pick == 0:
                            dw1 = (
                                wp.max(state.count[box, acc_f], wp.float64(1.0))
                                - acc_w1_p
                            )
                            _add_tile_weight(
                                box, acc_b1_p, acc_f, dw1, n_tiles, envelope
                            )
                            if acc_s != acc_f:
                                dw2 = (
                                    wp.max(
                                        state.count[box, acc_s], wp.float64(1.0)
                                    )
                                    - acc_w2_p
                                )
                                _add_tile_weight(
                                    box,
                                    acc_b2_p,
                                    acc_s,
                                    dw2,
                                    n_tiles,
                                    envelope,
                                )
                            _add_tile_weight(
                                box,
                                envelope.bin_index[box, d_slot],
                                d_slot,
                                wp.max(
                                    state.count[box, d_slot], wp.float64(1.0)
                                ),
                                n_tiles,
                                envelope,
                            )
                full_rebuild = wp.tile_sum(
                    wp.tile(next_rebuild_pick if tid == 0 else wp.int32(0))
                )[0]
            keep_running = wp.tile_sum(
                wp.tile(
                    wp.int32(1)
                    if (tid == 0 and race.status[box] == 0)
                    else wp.int32(0)
                )
            )[0]


@no_type_check
@wp.kernel
def size_first_proposal_rate_tiled(  # noqa: C901
    state: sck.Cohorts,
    density: wp.array(dtype=wp.float64),
    race: sck.Race,
    forcing: sck.Forcing,
    transport: Transport,
    envelope: ssf.Envelope,
):
    """Evaluate Brownian size-first proposal rate in ONE tiled kernel."""
    box, tid = wp.tid()
    if race.status[box] != 0:
        return
    bdim = wp.block_dim()
    slots = state.count.shape[1]

    if tid == 0:
        _fill_box_gas(box, forcing, BROWNIAN_MECHANISM_FLAG, transport)
    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

    pop_loc = wp.float64(0.0)
    end_loc = wp.int32(0)
    sl = tid
    while sl < slots:
        c = state.count[box, sl]
        if c > wp.float64(0.0):
            sck._member_properties(box, sl, state, density, race)
            _fill_member_transport(
                box,
                sl,
                state,
                race,
                forcing,
                BROWNIAN_MECHANISM_FLAG,
                transport,
            )
            pop_loc += c
            if sl + 1 > end_loc:
                end_loc = sl + 1
        sl += bdim
    total_pop = wp.tile_sum(wp.tile(pop_loc))[0]
    max_end = wp.tile_max(wp.tile(end_loc))[0]
    if tid == 0:
        race.extent[box] = max_end if total_pop > wp.float64(1.0) else 0
    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]
    extent = race.extent[box]
    if extent == 0:
        if tid == 0:
            race.rate[box] = wp.float64(0.0)
        return

    g = tid
    while g < _BIN_COUNT:
        for f in range(5):
            envelope.maxima[box, g, f] = wp.float64(0.0)
        g += bdim
    r_min_loc = wp.float64(wp.inf)
    r_max_loc = wp.float64(0.0)
    sl = tid
    while sl < extent:
        rad = race.radius[box, sl]
        if rad < r_min_loc:
            r_min_loc = rad
        if rad > r_max_loc:
            r_max_loc = rad
        sl += bdim
    r_min = wp.tile_min(wp.tile(r_min_loc))[0]
    r_max = wp.tile_max(wp.tile(r_max_loc))[0]
    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]

    low_log = wp.log(r_min)
    width = wp.log(r_max) - low_log
    sl = tid
    while sl < extent:
        rad = race.radius[box, sl]
        grp = int(0)
        if width > wp.float64(0.0):
            pos = wp.float64(_BIN_COUNT) * (wp.log(rad) - low_log) / width
            grp = wp.clamp(wp.int32(pos), 0, _BIN_COUNT - 1)
        d = transport.diffusivity[box, sl]
        ln = transport.collection_length[box, sl]
        sp = transport.thermal_speed[box, sl]
        if not wp.isfinite(d) or not wp.isfinite(ln) or not wp.isfinite(sp):
            wp.atomic_min(race.status, box, -3)
        else:
            wp.atomic_add(
                envelope.maxima,
                box,
                grp,
                0,
                wp.max(state.count[box, sl], wp.float64(1.0)),
            )
            wp.atomic_max(envelope.maxima, box, grp, 1, rad)
            wp.atomic_max(envelope.maxima, box, grp, 2, d)
            wp.atomic_max(envelope.maxima, box, grp, 3, wp.abs(ln))
            wp.atomic_max(envelope.maxima, box, grp, 4, sp)
        sl += bdim
    _ = wp.tile_sum(wp.tile(wp.int32(0)))[0]
    if race.status[box] != 0:
        return

    vol = forcing.volume[box]
    tot_loc = wp.float64(0.0)
    pair = tid
    while pair < _BIN_COUNT * _BIN_COUNT:
        g1 = pair // _BIN_COUNT
        g2 = pair % _BIN_COUNT
        w1 = envelope.maxima[box, g1, 0]
        w2 = envelope.maxima[box, g2, 0]
        if w1 > wp.float64(0.0) and w2 > wp.float64(0.0):
            kb = _BOUND_PAD * brownian_kernel_pair_wp(
                envelope.maxima[box, g1, 1],
                envelope.maxima[box, g2, 1],
                envelope.maxima[box, g1, 2],
                envelope.maxima[box, g2, 2],
                envelope.maxima[box, g1, 3],
                envelope.maxima[box, g2, 3],
                envelope.maxima[box, g1, 4],
                envelope.maxima[box, g2, 4],
                wp.float64(1.0),
            )
            tot_loc += sck._scaled_pair_rate(kb, w1, w2, vol)
        pair += bdim
    tot = wp.tile_sum(wp.tile(tot_loc))[0]
    if tid == 0:
        if not wp.isfinite(tot) or tot < wp.float64(0.0):
            race.status[box] = -3
        race.rate[box] = tot
