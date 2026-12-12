"""Numerical parity, upper-bound validity, and trajectory tests for #1866.

Covers per-parcel gas-property reuse, the zero-charge-product fast path, and
transport-reusing charged pair rates on both Warp CPU and real CUDA, comparing
against the independent CPU dimensional kernels and the retained GPU reference
helpers.
"""

from typing import no_type_check

import numpy as np
import pytest

import particula.util.constants as constants
from particula.aerosol import Aerosol
from particula.dynamics import ChargedCoagulationStrategy, Coagulation
from particula.dynamics.coagulation import charged_dimensional_kernel as cdk
from particula.dynamics.coagulation import charged_kernel_strategy as models
from particula.execution.prepared import prepare_simulation
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData

wp = pytest.importorskip("warp")
pytestmark = pytest.mark.warp


@pytest.fixture(params=["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def device(request):
    """Run every test on Warp CPU and real CUDA when available."""
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param


_PI = wp.constant(wp.float64(3.141592653589793))

_CPU_DIMENSIONAL_ORACLES = (
    cdk.get_hard_sphere_kernel_via_system_state,
    cdk.get_coulomb_kernel_dyachkov2007_via_system_state,
    cdk.get_coulomb_kernel_gatti2008_via_system_state,
    cdk.get_coulomb_kernel_gopalakrishnan2012_via_system_state,
    cdk.get_coulomb_kernel_chahl2019_via_system_state,
)

_CHARGED_MODEL_NAMES = (
    "hard_sphere",
    "dyachkov2007",
    "gatti2008",
    "gopalakrishnan2012",
    "chahl2019",
)


from particula.gpu.dynamics.coagulation_funcs import (  # noqa: E402
    brownian_diffusivity_wp,
    charged_kernel_from_gas_wp,
    charged_kernel_from_transport_wp,
    charged_kernel_wp,
)
from particula.gpu.kernels.coagulation import _total_pair_rate  # noqa: E402
from particula.gpu.properties.gas_properties import (  # noqa: E402
    dynamic_viscosity_wp,
    molecule_mean_free_path_wp,
)
from particula.gpu.properties.particle_properties import (  # noqa: E402
    aerodynamic_mobility_wp,
    cunningham_slip_correction_wp,
    knudsen_number_wp,
    mean_thermal_speed_wp,
)


@no_type_check
@wp.kernel
def _eval_all_pairs_ref(
    mask_in: wp.int32,
    ri: wp.array(dtype=wp.float64),
    rj: wp.array(dtype=wp.float64),
    di: wp.array(dtype=wp.float64),
    dj: wp.array(dtype=wp.float64),
    gi: wp.array(dtype=wp.float64),
    gj: wp.array(dtype=wp.float64),
    si: wp.array(dtype=wp.float64),
    sj: wp.array(dtype=wp.float64),
    vi: wp.array(dtype=wp.float64),
    vj: wp.array(dtype=wp.float64),
    eps_val: wp.float64,
    nu_val: wp.float64,
    mi: wp.array(dtype=wp.float64),
    mj: wp.array(dtype=wp.float64),
    qi: wp.array(dtype=wp.float64),
    qj: wp.array(dtype=wp.float64),
    t_val: wp.float64,
    p_val: wp.float64,
    kb: wp.float64,
    qe: wp.float64,
    eps0: wp.float64,
    rg: wp.float64,
    mw: wp.float64,
    mu_ref: wp.float64,
    t_ref: wp.float64,
    suth: wp.float64,
    out: wp.array(dtype=wp.float64),
):
    k = wp.tid()
    out[k] = _total_pair_rate(
        mask_in,
        ri[k],
        rj[k],
        di[k],
        dj[k],
        gi[k],
        gj[k],
        si[k],
        sj[k],
        vi[k],
        vj[k],
        eps_val,
        nu_val,
        mi[k],
        mj[k],
        qi[k],
        qj[k],
        t_val,
        p_val,
        kb,
        qe,
        eps0,
        rg,
        mw,
        mu_ref,
        t_ref,
        suth,
    )


@no_type_check
@wp.kernel
def _eval_charged_helpers_clean(
    model: wp.int32,
    radii_i: wp.array(dtype=wp.float64),
    radii_j: wp.array(dtype=wp.float64),
    mass_i: wp.array(dtype=wp.float64),
    mass_j: wp.array(dtype=wp.float64),
    charge_i: wp.array(dtype=wp.float64),
    charge_j: wp.array(dtype=wp.float64),
    temperature: wp.array(dtype=wp.float64),
    pressure: wp.array(dtype=wp.float64),
    boltzmann_constant: wp.float64,
    elementary_charge_value: wp.float64,
    electric_permittivity: wp.float64,
    gas_constant: wp.float64,
    molecular_weight_air: wp.float64,
    ref_viscosity: wp.float64,
    ref_temperature: wp.float64,
    sutherland_constant: wp.float64,
    out_ref: wp.array(dtype=wp.float64),
    out_gas: wp.array(dtype=wp.float64),
    out_transport: wp.array(dtype=wp.float64),
    out_transport_raw: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    t = temperature[i]
    p = pressure[i]
    ref_val = charged_kernel_wp(
        model,
        radii_i[i],
        radii_j[i],
        mass_i[i],
        mass_j[i],
        charge_i[i],
        charge_j[i],
        t,
        p,
        boltzmann_constant,
        elementary_charge_value,
        electric_permittivity,
        gas_constant,
        molecular_weight_air,
        ref_viscosity,
        ref_temperature,
        sutherland_constant,
    )
    out_ref[i] = ref_val

    zero = wp.float64(0.0)
    visc = zero
    mfp = zero
    if (
        wp.isfinite(t)
        and t > zero
        and wp.isfinite(p)
        and p > zero
        and wp.isfinite(gas_constant)
        and gas_constant > zero
        and wp.isfinite(molecular_weight_air)
        and molecular_weight_air > zero
        and wp.isfinite(ref_viscosity)
        and ref_viscosity > zero
        and wp.isfinite(ref_temperature)
        and ref_temperature > zero
        and wp.isfinite(sutherland_constant)
        and sutherland_constant > zero
    ):
        visc = dynamic_viscosity_wp(
            t, ref_viscosity, ref_temperature, sutherland_constant
        )
        mfp = molecule_mean_free_path_wp(
            molecular_weight_air, t, p, visc, gas_constant
        )

    out_gas[i] = charged_kernel_from_gas_wp(
        model,
        radii_i[i],
        radii_j[i],
        mass_i[i],
        mass_j[i],
        charge_i[i],
        charge_j[i],
        t,
        visc,
        mfp,
        boltzmann_constant,
        elementary_charge_value,
        electric_permittivity,
    )

    di = zero
    dj = zero
    si = zero
    sj = zero
    if (
        wp.isfinite(visc)
        and visc > zero
        and wp.isfinite(mfp)
        and mfp > zero
        and wp.isfinite(radii_i[i])
        and radii_i[i] > zero
        and wp.isfinite(radii_j[i])
        and radii_j[i] > zero
        and wp.isfinite(mass_i[i])
        and mass_i[i] > zero
        and wp.isfinite(mass_j[i])
        and mass_j[i] > zero
        and wp.isfinite(boltzmann_constant)
        and boltzmann_constant > zero
    ):
        slip_i = cunningham_slip_correction_wp(
            knudsen_number_wp(mfp, radii_i[i])
        )
        slip_j = cunningham_slip_correction_wp(
            knudsen_number_wp(mfp, radii_j[i])
        )
        di = brownian_diffusivity_wp(
            t,
            aerodynamic_mobility_wp(radii_i[i], slip_i, visc),
            boltzmann_constant,
        )
        dj = brownian_diffusivity_wp(
            t,
            aerodynamic_mobility_wp(radii_j[i], slip_j, visc),
            boltzmann_constant,
        )
        si = mean_thermal_speed_wp(mass_i[i], t, boltzmann_constant)
        sj = mean_thermal_speed_wp(mass_j[i], t, boltzmann_constant)

    denom_scale = (
        wp.float64(4.0) * _PI * electric_permittivity * boltzmann_constant * t
    )
    q_scale = elementary_charge_value * elementary_charge_value
    c_den = zero
    q_sc = zero
    if (
        denom_scale > wp.float64(1.0e-100)
        and denom_scale < wp.float64(1.0e100)
        and q_scale > wp.float64(1.0e-100)
        and q_scale < wp.float64(1.0e100)
    ):
        c_den = denom_scale
        q_sc = q_scale

    trn_raw = charged_kernel_from_transport_wp(
        model,
        radii_i[i],
        radii_j[i],
        di,
        dj,
        si,
        sj,
        charge_i[i],
        charge_j[i],
        c_den,
        q_sc,
    )
    out_transport_raw[i] = trn_raw
    out_transport[i] = ref_val if trn_raw < zero else trn_raw


def _default_constants() -> tuple[float, ...]:
    return (
        float(constants.BOLTZMANN_CONSTANT),
        float(constants.ELEMENTARY_CHARGE_VALUE),
        float(constants.ELECTRIC_PERMITTIVITY),
        float(constants.GAS_CONSTANT),
        float(constants.MOLECULAR_WEIGHT_AIR),
        float(constants.REF_VISCOSITY_AIR_STP),
        float(constants.REF_TEMPERATURE_STP),
        float(constants.SUTHERLAND_CONSTANT),
    )


def _run_helpers(
    device: str,
    model: int,
    ri: np.ndarray,
    rj: np.ndarray,
    mi: np.ndarray,
    mj: np.ndarray,
    qi: np.ndarray,
    qj: np.ndarray,
    t: np.ndarray,
    p: np.ndarray,
    const_values: tuple[float, ...] | None = None,
):
    n = len(ri)
    if const_values is None:
        const_values = _default_constants()
    in_arrs = [
        wp.array(
            np.asarray(arr, dtype=np.float64), dtype=wp.float64, device=device
        )
        for arr in (ri, rj, mi, mj, qi, qj, t, p)
    ]
    out_ref = wp.empty(n, dtype=wp.float64, device=device)
    out_gas = wp.empty(n, dtype=wp.float64, device=device)
    out_trn = wp.empty(n, dtype=wp.float64, device=device)
    out_raw = wp.empty(n, dtype=wp.float64, device=device)
    wp.launch(
        _eval_charged_helpers_clean,
        dim=n,
        inputs=[
            wp.int32(model),
            *in_arrs,
            *(wp.float64(c) for c in const_values),
            out_ref,
            out_gas,
            out_trn,
            out_raw,
        ],
        device=device,
    )
    wp.synchronize_device(device)
    return out_ref.numpy(), out_gas.numpy(), out_trn.numpy(), out_raw.numpy()


@pytest.mark.parametrize("model", range(5))
def test_fast_charged_helpers_match_reference_and_cpu_oracle(device, model):
    """Compare gas-hoisted and transport helpers to GPU reference and CPU oracle."""
    rng = np.random.default_rng(1866 + model)
    n = 2048
    ri = 10.0 ** rng.uniform(-9.0, -4.5, n)
    rj = 10.0 ** rng.uniform(-9.0, -4.5, n)
    mi = (4.0 / 3.0) * np.pi * ri**3 * rng.uniform(900.0, 2200.0, n)
    mj = (4.0 / 3.0) * np.pi * rj**3 * rng.uniform(900.0, 2200.0, n)
    # Include neutral-neutral, neutral-charged, charged-neutral, like, opposite.
    charge_pool = np.array([0.0, 0.0, 0.0, -5.0, -2.0, -1.0, 1.0, 2.0, 5.0])
    qi = rng.choice(charge_pool, size=n)
    qj = rng.choice(charge_pool, size=n)
    t = rng.uniform(200.0, 320.0, n)
    p = rng.uniform(40_000.0, 105_000.0, n)

    ref, gas, trn, raw = _run_helpers(
        device, model, ri, rj, mi, mj, qi, qj, t, p
    )

    # Qualified pairs should take the fast transport path without fallback.
    assert np.all(raw >= 0.0)

    # Near-zero rates: check absolute error; positive rates: check relative error.
    pos = ref > 1e-30
    near_zero = ~pos
    if np.any(near_zero):
        np.testing.assert_allclose(
            gas[near_zero], ref[near_zero], rtol=0.0, atol=1e-32
        )
        np.testing.assert_allclose(
            trn[near_zero], ref[near_zero], rtol=0.0, atol=1e-32
        )

    rel_gas = np.max(np.abs(gas[pos] - ref[pos]) / ref[pos])
    rel_trn = np.max(np.abs(trn[pos] - ref[pos]) / ref[pos])
    assert rel_gas < 5e-15, f"model={model} gas max_rel={rel_gas}"
    assert rel_trn < 1e-13, f"model={model} transport max_rel={rel_trn}"

    # Verify swapped-pair symmetry (i, j) == (j, i).
    _, gas_sw, trn_sw, _ = _run_helpers(
        device, model, rj, ri, mj, mi, qj, qi, t, p
    )
    np.testing.assert_allclose(gas_sw, gas, rtol=1e-14, atol=1e-32)
    np.testing.assert_allclose(trn_sw, trn, rtol=1e-14, atol=1e-32)

    # Compare a representative subset directly against the independent CPU oracle.
    cpu_fn = _CPU_DIMENSIONAL_ORACLES[model]
    for idx in range(0, 64, 4):
        with np.errstate(divide="ignore", invalid="ignore"):
            expected = float(
                cpu_fn(
                    np.array([ri[idx], rj[idx]]),
                    np.array([mi[idx], mj[idx]]),
                    np.array([qi[idx], qj[idx]]),
                    float(t[idx]),
                    float(p[idx]),
                )[0, 1]
            )
        if expected > 1e-30:
            np.testing.assert_allclose(gas[idx], expected, rtol=1e-10, atol=0.0)
            np.testing.assert_allclose(trn[idx], expected, rtol=1e-10, atol=0.0)


@pytest.mark.parametrize("model", range(5))
def test_fast_charged_helpers_extreme_edges_and_invalid_inputs(device, model):
    """Verify extreme charges, subnormal products, domain edges, and safe zeros."""
    ri = np.array(
        [
            1e-8,
            1e-8,
            1e-8,
            1e-8,
            1e-35,
            1e35,
            0.0,
            -1e-8,
            np.nan,
            np.inf,
            1e-8,
        ]
    )
    rj = np.array(
        [
            2e-8,
            2e-8,
            2e-8,
            2e-8,
            2e-35,
            2e35,
            2e-8,
            2e-8,
            2e-8,
            2e-8,
            2e-8,
        ]
    )
    mi = np.array(
        [
            1e-20,
            1e-20,
            1e-20,
            1e-20,
            1e-90,
            1e90,
            1e-20,
            1e-20,
            1e-20,
            1e-20,
            1e-20,
        ]
    )
    mj = np.array(
        [
            2e-20,
            2e-20,
            2e-20,
            2e-20,
            2e-90,
            2e90,
            2e-20,
            2e-20,
            2e-20,
            2e-20,
            2e-20,
        ]
    )
    # Lanes: extreme repulsion, extreme attraction, subnormal charge product,
    # zero*inf invalid, tiny radius fallback, huge radius fallback, invalid radii, NaN charge
    qi = np.array(
        [
            1e200,
            -1e200,
            1e-200,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            np.nan,
        ]
    )
    qj = np.array(
        [
            1e200,
            1e200,
            1e-200,
            np.inf,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            0.0,
        ]
    )
    t = np.full(len(ri), 298.15)
    p = np.full(len(ri), 101325.0)

    ref, gas, trn, raw = _run_helpers(
        device, model, ri, rj, mi, mj, qi, qj, t, p
    )

    # Lanes 4 and 5 (1e-35, 1e35) must trigger out-of-qualified-range fallback (-1.0).
    assert raw[4] == -1.0
    assert raw[5] == -1.0
    # Extreme repulsion and all invalid lanes must return exact 0.0.
    for idx in (0, 3, 6, 7, 8, 9, 10):
        assert ref[idx] == 0.0
        assert gas[idx] == 0.0
        assert trn[idx] == 0.0
    # Extreme attraction and subnormal product match reference closely.
    for idx in (1, 2):
        assert ref[idx] > 0.0
        np.testing.assert_allclose(gas[idx], ref[idx], rtol=1e-13, atol=0.0)
        np.testing.assert_allclose(trn[idx], ref[idx], rtol=1e-13, atol=0.0)


def _make_adversarial_population(
    n_boxes: int = 3,
    n_slots: int = 24,
    *,
    occupancy: float = 0.75,
    charge_mode: str = "mixed",
    seed: int = 1866,
) -> tuple[ParticleData, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    base_mass = np.geomspace(1e-22, 1e-16, n_slots)
    comp = np.stack(
        [
            np.linspace(0.2, 0.5, n_slots),
            np.linspace(0.5, 0.2, n_slots),
            np.full(n_slots, 0.2),
            np.full(n_slots, 0.1),
        ],
        axis=1,
    )
    masses = np.broadcast_to(
        (base_mass[:, None] * comp)[None, ...], (n_boxes, n_slots, 4)
    ).copy()
    counts = np.broadcast_to(
        np.linspace(1.0, 3.0, n_boxes)[:, None], (n_boxes, n_slots)
    ).copy()
    if charge_mode == "neutral":
        charge = np.zeros((n_boxes, n_slots), dtype=np.float64)
    elif charge_mode == "mixed":
        q = rng.choice(
            np.array([0.0, 0.0, -5.0, -1.0, 1.0, 5.0]), size=(n_boxes, n_slots)
        )
        charge = q.astype(np.float64)
    else:
        q = rng.choice(
            np.array([-5.0, -2.0, -1.0, 1.0, 2.0, 5.0]), size=(n_boxes, n_slots)
        )
        charge = q.astype(np.float64)

    if occupancy < 1.0:
        for b in range(n_boxes):
            active = rng.permutation(n_slots)[: int(n_slots * occupancy)]
            inactive = np.ones(n_slots, dtype=bool)
            inactive[active] = False
            counts[b, inactive] = 0.0
            masses[b, inactive, :] = 0.0
            charge[b, inactive] = 0.0

    densities = np.array([1000.0, 1400.0, 1770.0, 2160.0], dtype=np.float64)
    volumes = np.linspace(1e-12, 3e-12, n_boxes, dtype=np.float64)
    temps = np.linspace(220.0, 315.0, n_boxes, dtype=np.float64)
    press = np.linspace(55_000.0, 102_000.0, n_boxes, dtype=np.float64)
    return (
        ParticleData(
            masses=masses,
            population=counts,
            charge=charge,
            density=densities,
            volume=volumes,
            distribution_type="particle_resolved",
        ),
        temps,
        press,
    )


@pytest.mark.parametrize("model_name", _CHARGED_MODEL_NAMES)
@pytest.mark.parametrize(
    "mechanisms",
    [
        ("charged_hard_sphere",),
        ("brownian", "charged_hard_sphere"),
        (
            "brownian",
            "charged_hard_sphere",
            "sedimentation_sp2016",
            "turbulent_shear_st1956",
        ),
    ],
)
def test_adversarial_upper_bound_covers_every_active_pair(
    device, model_name, mechanisms
):
    """Exhaustively enumerate every active pair and verify majorant >= pair_rate."""
    from particula.gpu.conversion import to_warp_particle_data
    from particula.gpu.kernels._coagulation_config import (
        CoagulationMechanismConfig,
    )
    from particula.gpu.kernels.coagulation import _prepare_coagulation_step_gpu

    cpu_p, temps, press = _make_adversarial_population(
        n_boxes=3, n_slots=24, occupancy=0.75, charge_mode="mixed"
    )
    gpu_p = to_warp_particle_data(cpu_p, device=device)
    t_wp = wp.array(temps, dtype=wp.float64, device=device)
    p_wp = wp.array(press, dtype=wp.float64, device=device)
    extra = {}
    if "turbulent_shear_st1956" in mechanisms:
        extra["turbulent_dissipation"] = 0.05
        extra["fluid_density"] = 1.2
    prepared = _prepare_coagulation_step_gpu(
        gpu_p,
        t_wp,
        p_wp,
        1e-6,
        max_collisions=12,
        mechanism_config=CoagulationMechanismConfig(
            mechanisms=mechanisms, charged_model=model_name
        ),
        **extra,
    )
    work = prepared.brownian_parallel
    work.prepare_rates(prepared.budget_failure)
    wp.synchronize_device(device)
    majorants = work.majorants.numpy()

    # Independently enumerate every unordered active pair using the reference
    # _total_pair_rate on Warp CPU to verify both bound coverage and tightness.
    args = prepared.selector_inputs
    radii = args[15].numpy()
    diffs = args[16].numpy()
    g_terms = args[17].numpy()
    speeds = args[18].numpy()
    settling = args[19].numpy()
    tot_m = args[22].numpy()
    charges = args[23].numpy()
    active_idx = args[24].numpy()
    counts = work.counts.numpy()
    mask = int(args[28])
    consts = _default_constants()

    for b in range(3):
        c = int(counts[b])
        pairs_i, pairs_j = np.triu_indices(c, 1)
        idx_i = active_idx[b, pairs_i]
        idx_j = active_idx[b, pairs_j]
        n_p = len(idx_i)
        out = wp.empty(n_p, dtype=wp.float64, device="cpu")
        nu_val = (
            float(work.gas_transport.numpy()[b, 0]) / 1.2 if (mask & 8) else 0.0
        )
        eps_val = 0.05 if (mask & 8) else 0.0
        wp.launch(
            _eval_all_pairs_ref,
            dim=n_p,
            inputs=[
                wp.int32(mask),
                wp.array(radii[b, idx_i], dtype=wp.float64, device="cpu"),
                wp.array(radii[b, idx_j], dtype=wp.float64, device="cpu"),
                wp.array(diffs[b, idx_i], dtype=wp.float64, device="cpu"),
                wp.array(diffs[b, idx_j], dtype=wp.float64, device="cpu"),
                wp.array(g_terms[b, idx_i], dtype=wp.float64, device="cpu"),
                wp.array(g_terms[b, idx_j], dtype=wp.float64, device="cpu"),
                wp.array(speeds[b, idx_i], dtype=wp.float64, device="cpu"),
                wp.array(speeds[b, idx_j], dtype=wp.float64, device="cpu"),
                wp.array(settling[b, idx_i], dtype=wp.float64, device="cpu"),
                wp.array(settling[b, idx_j], dtype=wp.float64, device="cpu"),
                wp.float64(eps_val),
                wp.float64(nu_val),
                wp.array(tot_m[b, idx_i], dtype=wp.float64, device="cpu"),
                wp.array(tot_m[b, idx_j], dtype=wp.float64, device="cpu"),
                wp.array(charges[b, idx_i], dtype=wp.float64, device="cpu"),
                wp.array(charges[b, idx_j], dtype=wp.float64, device="cpu"),
                wp.float64(temps[b]),
                wp.float64(press[b]),
                *(wp.float64(v) for v in consts),
                out,
            ],
            device="cpu",
        )
        ref_rates = out.numpy()
        ref_max = float(np.max(ref_rates))
        # Exact match within fp64 rounding AND upper bound covers every pair
        # (within the 8-machine-epsilon tolerance of _safe_acceptance_probability).
        np.testing.assert_allclose(majorants[b], ref_max, rtol=1e-13, atol=0.0)
        assert majorants[b] * (1.0 + 8.0 * np.finfo(np.float64).eps) >= ref_max


@pytest.mark.parametrize("charge_mode", ["neutral", "mixed", "charged"])
@pytest.mark.parametrize("model_name", _CHARGED_MODEL_NAMES)
def test_common_rng_trajectory_matches_reference_kernel(
    device, charge_mode, model_name
):
    """Compare step-by-step merges and inventories under common random tickets."""
    from particula.gpu.conversion import to_warp_particle_data
    from particula.gpu.kernels._coagulation_config import (
        CoagulationMechanismConfig,
    )
    from particula.gpu.kernels.coagulation import (
        _enqueue_prepared_coagulation_call,
        _native_coagulation_kernel,
        _prepare_coagulation_step_gpu,
        apply_coagulation_kernel,
        coagulation_preflight_gpu,
        initialize_coagulation_rng_states,
    )

    cpu_p, temps, press = _make_adversarial_population(
        n_boxes=3, n_slots=40, occupancy=0.8, charge_mode=charge_mode, seed=99
    )
    cpu_p.volume[:] = np.linspace(1e-14, 3e-14, 3, dtype=np.float64)
    mech = CoagulationMechanismConfig(
        mechanisms=("charged_hard_sphere",), charged_model=model_name
    )
    preflight = coagulation_preflight_gpu(
        to_warp_particle_data(cpu_p, device=device),
        wp.array(temps, dtype=wp.float64, device=device),
        wp.array(press, dtype=wp.float64, device=device),
        1.0,
        max_collisions=20,
        mechanism_config=mech,
    )
    dt = 0.5 * float(np.min(preflight["max_time_step"]))

    def make_prepared():
        return _prepare_coagulation_step_gpu(
            to_warp_particle_data(cpu_p, device=device),
            wp.array(temps, dtype=wp.float64, device=device),
            wp.array(press, dtype=wp.float64, device=device),
            dt,
            max_collisions=20,
            rng_seed=77,
            initialize_rng=True,
            mechanism_config=mech,
        )

    opt = make_prepared()
    ref = make_prepared()
    initialize_coagulation_rng_states(
        77, ref.selector_inputs[27], device=device
    )

    init_mass = np.sum(cpu_p.masses * cpu_p.population[..., None], axis=1)
    init_charge = np.sum(cpu_p.charge * cpu_p.population, axis=1)
    total_merges = 0
    for _ in range(15):
        active_before = np.count_nonzero(opt.concentration.numpy() > 0, axis=1)
        wp.launch(
            _native_coagulation_kernel,
            dim=ref.n_boxes,
            inputs=ref.selector_inputs,
            device=device,
        )
        wp.launch(
            apply_coagulation_kernel,
            dim=(ref.n_boxes, ref.max_collisions),
            inputs=[
                ref.masses,
                ref.concentration,
                ref.charge,
                ref.collision_pairs,
                ref.n_collisions,
            ],
            device=device,
        )
        _enqueue_prepared_coagulation_call(opt)
        wp.synchronize_device(device)

        n_opt = opt.n_collisions.numpy()
        n_ref = ref.n_collisions.numpy()
        np.testing.assert_array_equal(n_opt, n_ref)
        for b in range(opt.n_boxes):
            k = int(n_opt[b])
            np.testing.assert_array_equal(
                opt.collision_pairs.numpy()[b, :k],
                ref.collision_pairs.numpy()[b, :k],
            )
        active_after = np.count_nonzero(opt.concentration.numpy() > 0, axis=1)
        np.testing.assert_array_equal(active_before - active_after, n_opt)
        np.testing.assert_allclose(
            opt.masses.numpy(), ref.masses.numpy(), rtol=1e-14, atol=0.0
        )
        np.testing.assert_allclose(
            opt.charge.numpy(), ref.charge.numpy(), rtol=1e-14, atol=0.0
        )
        total_merges += int(np.sum(n_opt))

    assert total_merges > 0
    final_mass = np.sum(
        opt.masses.numpy() * opt.concentration.numpy()[..., None], axis=1
    )
    final_charge = np.sum(
        opt.charge.numpy() * opt.concentration.numpy(), axis=1
    )
    np.testing.assert_allclose(final_mass, init_mass, rtol=1e-14, atol=1e-30)
    np.testing.assert_allclose(
        final_charge, init_charge, rtol=1e-13, atol=1e-12
    )


def test_forcing_changes_refresh_hoisted_gas_properties(device):
    """Updating temperature/pressure in place refreshes gas transport & majorants."""
    from particula.gpu.conversion import to_warp_particle_data
    from particula.gpu.kernels._coagulation_config import (
        CoagulationMechanismConfig,
    )
    from particula.gpu.kernels.coagulation import _prepare_coagulation_step_gpu

    cpu_p, temps, press = _make_adversarial_population(
        n_boxes=2, n_slots=16, occupancy=1.0, charge_mode="mixed"
    )
    t_wp = wp.array(temps, dtype=wp.float64, device=device)
    p_wp = wp.array(press, dtype=wp.float64, device=device)
    prepared = _prepare_coagulation_step_gpu(
        to_warp_particle_data(cpu_p, device=device),
        t_wp,
        p_wp,
        1e-6,
        max_collisions=8,
        mechanism_config=CoagulationMechanismConfig(
            mechanisms=("charged_hard_sphere",), charged_model="hard_sphere"
        ),
    )
    work = prepared.brownian_parallel
    work.prepare_rates(prepared.budget_failure)
    wp.synchronize_device(device)
    gas_before = work.gas_transport.numpy().copy()
    maj_before = work.majorants.numpy().copy()

    # Change forcing in place (warmer temperature, lower pressure).
    new_temps = np.array([340.0, 205.0], dtype=np.float64)
    new_press = np.array([45_000.0, 120_000.0], dtype=np.float64)
    wp.copy(t_wp, wp.array(new_temps, dtype=wp.float64, device=device))
    wp.copy(p_wp, wp.array(new_press, dtype=wp.float64, device=device))

    work.prepare_rates(prepared.budget_failure)
    wp.synchronize_device(device)
    gas_after = work.gas_transport.numpy().copy()
    maj_after = work.majorants.numpy().copy()

    assert not np.allclose(gas_before, gas_after, rtol=1e-3, atol=0.0)
    assert not np.allclose(maj_before, maj_after, rtol=1e-2, atol=0.0)

    # Compare refreshed majorants against a freshly prepared call at new T/P.
    fresh = _prepare_coagulation_step_gpu(
        to_warp_particle_data(cpu_p, device=device),
        wp.array(new_temps, dtype=wp.float64, device=device),
        wp.array(new_press, dtype=wp.float64, device=device),
        1e-6,
        max_collisions=8,
        mechanism_config=CoagulationMechanismConfig(
            mechanisms=("charged_hard_sphere",), charged_model="hard_sphere"
        ),
    )
    fresh.brownian_parallel.prepare_rates(fresh.budget_failure)
    wp.synchronize_device(device)
    np.testing.assert_array_equal(
        gas_after, fresh.brownian_parallel.gas_transport.numpy()
    )
    np.testing.assert_array_equal(
        maj_after, fresh.brownian_parallel.majorants.numpy()
    )


def test_reordered_independent_boxes_and_subcycling(device):
    """Permuting boxes yields identically permuted results; subcycling conserves state."""
    from particula.gpu.conversion import to_warp_particle_data
    from particula.gpu.kernels._coagulation_config import (
        CoagulationMechanismConfig,
    )
    from particula.gpu.kernels._coagulation_subcycling import (
        CoagulationSubcyclingConfig,
    )
    from particula.gpu.kernels.coagulation import (
        _enqueue_prepared_coagulation_call,
        _prepare_coagulation_step_gpu,
        adaptive_coagulation_step_gpu,
    )

    cpu_p, temps, press = _make_adversarial_population(
        n_boxes=4, n_slots=24, occupancy=0.75, charge_mode="mixed", seed=314
    )
    perm = np.array([2, 0, 3, 1])
    cpu_perm = ParticleData(
        masses=cpu_p.masses[perm].copy(),
        population=cpu_p.population[perm].copy(),
        charge=cpu_p.charge[perm].copy(),
        density=cpu_p.density.copy(),
        volume=cpu_p.volume[perm].copy(),
        distribution_type="particle_resolved",
    )
    rng_init = np.array([101, 202, 303, 404], dtype=np.uint32)
    mech = CoagulationMechanismConfig(
        mechanisms=("charged_hard_sphere",), charged_model="hard_sphere"
    )

    orig = _prepare_coagulation_step_gpu(
        to_warp_particle_data(cpu_p, device=device),
        wp.array(temps, dtype=wp.float64, device=device),
        wp.array(press, dtype=wp.float64, device=device),
        2e-4,
        max_collisions=12,
        rng_states=wp.array(rng_init, dtype=wp.uint32, device=device),
        mechanism_config=mech,
    )
    reord = _prepare_coagulation_step_gpu(
        to_warp_particle_data(cpu_perm, device=device),
        wp.array(temps[perm], dtype=wp.float64, device=device),
        wp.array(press[perm], dtype=wp.float64, device=device),
        2e-4,
        max_collisions=12,
        rng_states=wp.array(rng_init[perm], dtype=wp.uint32, device=device),
        mechanism_config=mech,
    )
    _enqueue_prepared_coagulation_call(orig)
    _enqueue_prepared_coagulation_call(reord)
    wp.synchronize_device(device)

    np.testing.assert_array_equal(
        reord.brownian_parallel.majorants.numpy(),
        orig.brownian_parallel.majorants.numpy()[perm],
    )
    np.testing.assert_array_equal(
        reord.n_collisions.numpy(), orig.n_collisions.numpy()[perm]
    )
    np.testing.assert_array_equal(
        reord.masses.numpy(), orig.masses.numpy()[perm]
    )
    np.testing.assert_array_equal(
        reord.charge.numpy(), orig.charge.numpy()[perm]
    )

    # Subcycling across multiple passes preserves total mass, charge, and merge count.
    cpu_sub = ParticleData(
        masses=cpu_p.masses.copy(),
        population=cpu_p.population.copy(),
        charge=cpu_p.charge.copy(),
        density=cpu_p.density.copy(),
        volume=np.linspace(1e-14, 3e-14, 4, dtype=np.float64),
        distribution_type="particle_resolved",
    )
    gpu_sub = to_warp_particle_data(cpu_sub, device=device)
    init_mass = np.sum(cpu_sub.masses * cpu_sub.population[..., None], axis=1)
    init_charge = np.sum(cpu_sub.charge * cpu_sub.population, axis=1)
    init_active = np.count_nonzero(cpu_sub.population > 0, axis=1)
    res = adaptive_coagulation_step_gpu(
        gpu_sub,
        wp.array(temps, dtype=wp.float64, device=device),
        wp.array(press, dtype=wp.float64, device=device),
        5e-4,
        max_collisions=4,
        rng_seed=55,
        initialize_rng=True,
        mechanism_config=mech,
        subcycling=CoagulationSubcyclingConfig(
            min_substep=1e-7,
            max_subcycles=32,
            max_device_bytes=64 * 1024 * 1024,
        ),
    )
    assert res.diagnostics["substep_count"] >= 2
    final_mass = np.sum(
        gpu_sub.masses.numpy() * gpu_sub.population.numpy()[..., None], axis=1
    )
    final_charge = np.sum(
        gpu_sub.charge.numpy() * gpu_sub.population.numpy(), axis=1
    )
    final_active = np.count_nonzero(gpu_sub.population.numpy() > 0, axis=1)
    np.testing.assert_allclose(final_mass, init_mass, rtol=1e-14, atol=1e-30)
    np.testing.assert_allclose(
        final_charge, init_charge, rtol=1e-13, atol=1e-12
    )
    np.testing.assert_array_equal(
        init_active - final_active, res.n_collisions.numpy()
    )


def test_prepared_charged_forcing_and_checkpoint_resume(device):
    """Prepared simulation with charged coagulation survives forcing update & resume."""
    cpu_p, temps, press = _make_adversarial_population(
        n_boxes=2, n_slots=20, occupancy=1.0, charge_mode="mixed", seed=123
    )
    aerosol = Aerosol(
        particles=cpu_p,
        gas=GasData(
            name=["air"],
            molar_mass=np.array([constants.MOLECULAR_WEIGHT_AIR]),
            concentration=np.ones((2, 1), dtype=np.float64),
            partitioning=np.array([False]),
        ),
        environment=EnvironmentData(
            temperature=temps,
            pressure=press,
            saturation_ratio=np.ones((2, 1), dtype=np.float64),
        ),
    )
    process = Coagulation(
        ChargedCoagulationStrategy(
            "particle_resolved", models.HardSphereKernelStrategy()
        )
    )
    with prepare_simulation(
        (process,), aerosol, device=device, time_step=1e-4, root_seed=19
    ) as sim:
        sim.step()
        ckpt = sim.checkpoint()
        sim.update_environment(
            temperature=np.array([250.0, 310.0]),
            pressure=np.array([70_000.0, 105_000.0]),
        )
        sim.step()
        expected_after = sim.snapshot()

    with process.resume(ckpt) as resumed:
        resumed.update_environment(
            temperature=np.array([250.0, 310.0]),
            pressure=np.array([70_000.0, 105_000.0]),
        )
        resumed.step()
        actual_after = resumed.snapshot()

    np.testing.assert_array_equal(
        actual_after.particles.masses, expected_after.particles.masses
    )
    np.testing.assert_array_equal(
        actual_after.particles.charge, expected_after.particles.charge
    )
    np.testing.assert_array_equal(
        actual_after.particles.population, expected_after.particles.population
    )


def test_multistep_independent_seeds_statistical_equivalence(device):
    """Verify multi-step event counts, number decay, and mean radius agree."""
    from particula.gpu.conversion import to_warp_particle_data
    from particula.gpu.kernels._coagulation_config import (
        CoagulationMechanismConfig,
    )
    from particula.gpu.kernels.coagulation import (
        _enqueue_prepared_coagulation_call,
        _native_coagulation_kernel,
        _prepare_coagulation_step_gpu,
        apply_coagulation_kernel,
        coagulation_preflight_gpu,
        initialize_coagulation_rng_states,
    )

    n_boxes = 32
    n_slots = 48
    cpu_p, temps, press = _make_adversarial_population(
        n_boxes=n_boxes,
        n_slots=n_slots,
        occupancy=1.0,
        charge_mode="mixed",
        seed=404,
    )
    cpu_p.volume[:] = 1e-14
    mech = CoagulationMechanismConfig(
        mechanisms=("charged_hard_sphere",), charged_model="hard_sphere"
    )
    preflight = coagulation_preflight_gpu(
        to_warp_particle_data(cpu_p, device=device),
        wp.array(temps, dtype=wp.float64, device=device),
        wp.array(press, dtype=wp.float64, device=device),
        1.0,
        max_collisions=24,
        mechanism_config=mech,
    )
    dt = 0.5 * float(np.min(preflight["max_time_step"]))

    # Run optimized with seed 1001 and reference with independent seed 2002.
    opt = _prepare_coagulation_step_gpu(
        to_warp_particle_data(cpu_p, device=device),
        wp.array(temps, dtype=wp.float64, device=device),
        wp.array(press, dtype=wp.float64, device=device),
        dt,
        max_collisions=24,
        rng_seed=1001,
        initialize_rng=True,
        mechanism_config=mech,
    )
    ref = _prepare_coagulation_step_gpu(
        to_warp_particle_data(cpu_p, device=device),
        wp.array(temps, dtype=wp.float64, device=device),
        wp.array(press, dtype=wp.float64, device=device),
        dt,
        max_collisions=24,
        rng_seed=2002,
        initialize_rng=True,
        mechanism_config=mech,
    )
    initialize_coagulation_rng_states(
        2002, ref.selector_inputs[27], device=device
    )

    for _ in range(60):
        _enqueue_prepared_coagulation_call(opt)
        wp.launch(
            _native_coagulation_kernel,
            dim=ref.n_boxes,
            inputs=ref.selector_inputs,
            device=device,
        )
        wp.launch(
            apply_coagulation_kernel,
            dim=(ref.n_boxes, ref.max_collisions),
            inputs=[
                ref.masses,
                ref.concentration,
                ref.charge,
                ref.collision_pairs,
                ref.n_collisions,
            ],
            device=device,
        )
    wp.synchronize_device(device)

    opt_active = np.count_nonzero(opt.concentration.numpy() > 0, axis=1)
    ref_active = np.count_nonzero(ref.concentration.numpy() > 0, axis=1)
    opt_events = n_slots - opt_active
    ref_events = n_slots - ref_active
    assert np.mean(opt_events) > 5.0

    # Two-sample comparison with 3.5-sigma uncertainty margin on event counts.
    se_events = np.sqrt(
        np.var(opt_events, ddof=1) / n_boxes
        + np.var(ref_events, ddof=1) / n_boxes
    )
    assert abs(np.mean(opt_events) - np.mean(ref_events)) <= max(
        3.5 * se_events, 1.0
    )

    # Compare mean active radius across the ensemble.
    opt_r = opt.selector_inputs[15].numpy()
    ref_r = ref.selector_inputs[15].numpy()
    opt_mean_r = np.array(
        [
            np.mean(opt_r[b, opt.concentration.numpy()[b] > 0])
            for b in range(n_boxes)
        ]
    )
    ref_mean_r = np.array(
        [
            np.mean(ref_r[b, ref.concentration.numpy()[b] > 0])
            for b in range(n_boxes)
        ]
    )
    se_r = np.sqrt(
        np.var(opt_mean_r, ddof=1) / n_boxes
        + np.var(ref_mean_r, ddof=1) / n_boxes
    )
    assert abs(np.mean(opt_mean_r) - np.mean(ref_mean_r)) <= 3.5 * se_r


@pytest.mark.parametrize("bad_mode", ["fast", "", None, 0, True])
def test_algorithm_mode_validation_rejects_invalid_values(bad_mode):
    """Reject unknown or non-string algorithm_mode before touching devices."""
    from particula.gpu.kernels._coagulation_config import (
        CoagulationMechanismConfig,
        resolve_coagulation_mechanism_config,
    )

    with pytest.raises(ValueError, match="algorithm_mode"):
        resolve_coagulation_mechanism_config(
            CoagulationMechanismConfig(algorithm_mode=bad_mode)
        )
    with pytest.raises(ValueError, match="algorithm_mode"):
        Coagulation(
            ChargedCoagulationStrategy(
                "particle_resolved", models.HardSphereKernelStrategy()
            ),
            algorithm_mode=bad_mode,
        )


def test_resolved_reference_algorithm_mode_matches_legacy_and_preflight(device):
    """Reference mode skips gas_transport, matches serial oracle bit-for-bit."""
    from particula.gpu.conversion import to_warp_particle_data
    from particula.gpu.kernels._coagulation_config import (
        CoagulationMechanismConfig,
    )
    from particula.gpu.kernels.coagulation import (
        _enqueue_prepared_coagulation_call,
        _native_coagulation_kernel,
        _prepare_coagulation_step_gpu,
        apply_coagulation_kernel,
        coagulation_preflight_gpu,
        initialize_coagulation_rng_states,
    )

    cpu_p, temps, press = _make_adversarial_population(
        n_boxes=3, n_slots=24, occupancy=0.75, charge_mode="mixed", seed=77
    )
    cpu_p.volume[:] = np.linspace(1e-14, 3e-14, 3, dtype=np.float64)
    mech_opt = CoagulationMechanismConfig(
        mechanisms=("charged_hard_sphere",),
        charged_model="hard_sphere",
        algorithm_mode="optimized",
    )
    mech_ref = CoagulationMechanismConfig(
        mechanisms=("charged_hard_sphere",),
        charged_model="hard_sphere",
        algorithm_mode="reference",
    )
    rep_opt = coagulation_preflight_gpu(
        to_warp_particle_data(cpu_p, device=device),
        wp.array(temps, dtype=wp.float64, device=device),
        wp.array(press, dtype=wp.float64, device=device),
        1e-5,
        max_collisions=12,
        mechanism_config=mech_opt,
    )
    rep_ref = coagulation_preflight_gpu(
        to_warp_particle_data(cpu_p, device=device),
        wp.array(temps, dtype=wp.float64, device=device),
        wp.array(press, dtype=wp.float64, device=device),
        1e-5,
        max_collisions=12,
        mechanism_config=mech_ref,
    )
    # Optimized allocates one 16-byte (viscosity, mean_free_path) pair per box.
    assert (
        rep_opt["workspace_and_collision_bytes"]
        - rep_ref["workspace_and_collision_bytes"]
        == 3 * 16
    )

    dt = 0.5 * float(np.min(rep_ref["max_time_step"]))
    prep_ref = _prepare_coagulation_step_gpu(
        to_warp_particle_data(cpu_p, device=device),
        wp.array(temps, dtype=wp.float64, device=device),
        wp.array(press, dtype=wp.float64, device=device),
        dt,
        max_collisions=12,
        rng_seed=91,
        initialize_rng=True,
        mechanism_config=mech_ref,
    )
    prep_serial = _prepare_coagulation_step_gpu(
        to_warp_particle_data(cpu_p, device=device),
        wp.array(temps, dtype=wp.float64, device=device),
        wp.array(press, dtype=wp.float64, device=device),
        dt,
        max_collisions=12,
        rng_seed=91,
        initialize_rng=True,
        mechanism_config=mech_ref,
    )
    assert prep_ref.brownian_parallel.gas_transport is None
    assert prep_ref.brownian_parallel.algorithm_mode == "reference"
    initialize_coagulation_rng_states(
        91, prep_serial.selector_inputs[27], device=device
    )

    for _ in range(5):
        wp.launch(
            _native_coagulation_kernel,
            dim=prep_serial.n_boxes,
            inputs=prep_serial.selector_inputs,
            device=device,
        )
        wp.launch(
            apply_coagulation_kernel,
            dim=(prep_serial.n_boxes, prep_serial.max_collisions),
            inputs=[
                prep_serial.masses,
                prep_serial.concentration,
                prep_serial.charge,
                prep_serial.collision_pairs,
                prep_serial.n_collisions,
            ],
            device=device,
        )
        _enqueue_prepared_coagulation_call(prep_ref)
        wp.synchronize_device(device)

        assert (
            prep_ref.masses.numpy().tobytes()
            == prep_serial.masses.numpy().tobytes()
        )
        assert (
            prep_ref.charge.numpy().tobytes()
            == prep_serial.charge.numpy().tobytes()
        )
        assert (
            prep_ref.n_collisions.numpy().tobytes()
            == prep_serial.n_collisions.numpy().tobytes()
        )


def test_prepared_resolved_algorithm_mode_checkpoint_provenance(device):
    """Prepared resolved checkpoints enforce algorithm_mode on resume."""
    cpu_p, temps, press = _make_adversarial_population(
        n_boxes=2, n_slots=16, occupancy=1.0, charge_mode="mixed", seed=202
    )
    aerosol = Aerosol(
        particles=cpu_p,
        gas=GasData(
            name=["air"],
            molar_mass=np.array([constants.MOLECULAR_WEIGHT_AIR]),
            concentration=np.ones((2, 1), dtype=np.float64),
            partitioning=np.array([False]),
        ),
        environment=EnvironmentData(
            temperature=temps,
            pressure=press,
            saturation_ratio=np.ones((2, 1), dtype=np.float64),
        ),
    )
    strategy = ChargedCoagulationStrategy(
        "particle_resolved", models.HardSphereKernelStrategy()
    )
    proc_ref = Coagulation(strategy, algorithm_mode="reference")
    proc_opt = Coagulation(strategy, algorithm_mode="optimized")

    with prepare_simulation(
        (proc_ref,), aerosol, device=device, time_step=1e-4, root_seed=31
    ) as sim_ref:
        assert (
            sim_ref._bindings["coagulation"].brownian_parallel.algorithm_mode
            == "reference"
        )
        if device != "cpu":
            sim_ref.capture()
        sim_ref.step()
        ckpt_ref = sim_ref.checkpoint()
        sim_ref.step()
        expected = sim_ref.snapshot()

    # Cross-mode resume must be rejected cleanly.
    with pytest.raises(ValueError):
        proc_opt.resume(ckpt_ref)

    # Matching-mode resume continues identically.
    with proc_ref.resume(ckpt_ref) as resumed:
        resumed.step()
        actual = resumed.snapshot()
    np.testing.assert_array_equal(
        actual.particles.masses, expected.particles.masses
    )
    np.testing.assert_array_equal(
        actual.particles.charge, expected.particles.charge
    )


def test_statistical_coagulation_algorithm_mode_parity_and_checkpoints(device):
    """Statistical GPU coagulation aligns with algorithm_mode and checkpoints."""
    from particula.gpu.kernels._coagulation_config import (
        CoagulationMechanismConfig,
    )
    from particula.gpu.statistical_coagulation import WarpStatisticalCoagulation
    from particula.gpu.tests.statistical_coagulation_test import _population
    from particula.particles.tests.statistical_particle_data_test import (
        _build_test_aerosol,
    )

    particles = _population((10.0, 6.0))
    aerosol = _build_test_aerosol(particles.copy())
    env = aerosol.environment

    with pytest.raises(ValueError, match="algorithm_mode"):
        WarpStatisticalCoagulation(
            particles, device=device, algorithm_mode="invalid"
        )

    owner_opt = WarpStatisticalCoagulation(
        particles,
        device=device,
        algorithm_mode="optimized",
        max_pair_evaluations=512,
    )
    owner_ref = WarpStatisticalCoagulation(
        particles,
        device=device,
        algorithm_mode="reference",
        max_pair_evaluations=512,
    )
    # Conflicting carrier vs mechanism_config algorithm_mode must fail closed.
    with pytest.raises(ValueError, match="algorithm_mode"):
        owner_ref.total_propensity(
            env.temperature,
            env.pressure,
            mechanism_config=CoagulationMechanismConfig(
                mechanisms=("charged_hard_sphere",),
                algorithm_mode="optimized",
            ),
        )
    with pytest.raises(ValueError, match="algorithm_mode"):
        owner_opt.step(
            env.temperature,
            env.pressure,
            0.0,
            mechanism_config=CoagulationMechanismConfig(
                mechanisms=("charged_hard_sphere",),
                algorithm_mode="reference",
            ),
        )
    with pytest.raises(ValueError, match="algorithm_mode"):
        owner_ref.get_workspace_bytes(
            CoagulationMechanismConfig(
                mechanisms=("charged_hard_sphere",),
            )
        )
    for model_name in _CHARGED_MODEL_NAMES:
        r_opt = owner_opt.total_propensity(
            env.temperature,
            env.pressure,
            mechanism_config=CoagulationMechanismConfig(
                mechanisms=("charged_hard_sphere",),
                charged_model=model_name,
                algorithm_mode="optimized",
            ),
        )
        r_ref = owner_ref.total_propensity(
            env.temperature,
            env.pressure,
            mechanism_config=CoagulationMechanismConfig(
                mechanisms=("charged_hard_sphere",),
                charged_model=model_name,
                algorithm_mode="reference",
            ),
        )
        np.testing.assert_allclose(r_opt, r_ref, rtol=1e-13, atol=0.0)

    # Prepared statistical coagulation honors algorithm_mode and checkpointing.
    strategy = ChargedCoagulationStrategy(
        "particle_resolved", models.HardSphereKernelStrategy()
    )
    proc_ref = Coagulation(
        strategy,
        algorithm_mode="reference",
        statistical_max_pair_evaluations=512,
    )
    proc_opt = Coagulation(
        strategy,
        algorithm_mode="optimized",
        statistical_max_pair_evaluations=512,
    )
    with proc_ref.prepare(
        aerosol, device=device, time_step=0.5, root_seed=23
    ) as sim_ref:
        assert sim_ref._carrier.algorithm_mode == "reference"
        sim_ref.step()
        ckpt = sim_ref.checkpoint()
        sim_ref.step()
        snap_ref = sim_ref.snapshot()

    with pytest.raises(ValueError, match="original process configuration"):
        proc_opt.resume(ckpt)

    with proc_ref.resume(ckpt) as resumed:
        assert resumed._carrier.algorithm_mode == "reference"
        resumed.step()
        snap_resumed = resumed.snapshot()
    np.testing.assert_allclose(
        snap_resumed.particles.species_mass_inventory,
        snap_ref.particles.species_mass_inventory,
        rtol=1e-14,
        atol=0.0,
    )
    np.testing.assert_allclose(
        snap_resumed.particles.charge_inventory,
        snap_ref.particles.charge_inventory,
        rtol=1e-14,
        atol=0.0,
    )
