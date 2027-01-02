"""Vectorized CPU fast path for fixed-step and adaptive native condensation.

Implements ``algorithm_mode="optimized"`` (algebraically equivalent FP64) and
``algorithm_mode="mixed_precision"`` (FP32 geometry, transition correction,
and Kelvin exponential with exact FP64 composition, pressure difference, and
conservative inventory updates) for standard isothermal and latent-heat
condensation strategies on native NumPy containers.

Staggered sweeps reuse frozen geometry while advancing gas sequentially.
Optimized calls fall back to the reference path for unsupported material
laws, surface tables and custom pressure calculations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from particula import _cpu_batch
from particula._citation_guard import unqualified
from particula.aerosol import Aerosol
from particula.dynamics.condensation._citations import record_fast
from particula.dynamics.condensation._native_step import (
    UnderflowTransfer,
    debit_gas,
    gas_limit,
    move_empty_pdf_pivots,
    validate_bin_mass,
    validate_native_step_storage,
    validate_native_time_step,
)
from particula.dynamics.condensation.condensation_strategies import (
    MIN_PARTICLE_RADIUS_M,
    CondensationIsothermal,
    CondensationIsothermalStaggered,
    CondensationLatentHeat,
    _native_gas_pressures,
    _native_neutral_activities,
    _native_pure_pressures,
    _pure_vapor_pressure_from_strategy,
    _vapor_path,
)
from particula.dynamics.condensation.mass_transfer import _independent_heat_rate
from particula.dynamics.condensation.species_mapping import (
    condensation_population_weights,
)
from particula.gas.properties.pressure_function import get_partial_pressure
from particula.gas.properties.thermal_conductivity import (
    _unobserved_conductivity as get_thermal_conductivity,
)
from particula.gas.vapor_pressure_strategies import (
    AntoineVaporPressureStrategy,
    ArblasterLiquidVaporPressureStrategy,
    ClausiusClapeyronStrategy,
    ConstantVaporPressureStrategy,
    TableVaporPressureStrategy,
    VaporPressureStrategy,
    WaterBuckStrategy,
    _native_hybrid,
)
from particula.particles.activity_strategies import (
    ActivityBAT,
    ActivityIdealMass,
    ActivityIdealMolar,
    ActivityIdealVolume,
    ActivityKappaParameter,
)
from particula.particles.surface_strategies import (
    SurfaceStrategyMass,
    SurfaceStrategyMolar,
    SurfaceStrategyVolume,
)
from particula.util.constants import GAS_CONSTANT

_INV_SPHERE = 3.0 / (4.0 * math.pi)
_FOUR_PI = 4.0 * math.pi
_MAX_KELVIN = 100.0
_KELVIN_F32_LIMIT = np.float32(80.0)
_FS_NUM = 0.75
_FS_DEN = 0.283
_FS_NUM_F32 = np.float32(0.75)
_FS_DEN_F32 = np.float32(0.283)
_MASS_SCALE_UP = 1.0e18
_RADIUS_SCALE_DOWN_F32 = np.float32(1.0e-6)
_MIN_RADIUS_F32 = np.float32(MIN_PARTICLE_RADIUS_M)


@dataclass(frozen=True)
class _BoxFastPlan:
    """Validated per-box transport, thermodynamic, and material constants."""

    sources: NDArray[np.intp]
    targets: NDArray[np.intp]
    vol_molar: NDArray[np.float64]
    vol_diff: NDArray[np.float64]
    vol_acc: NDArray[np.float64]
    a_num: NDArray[np.float64]
    a_lin: NDArray[np.float64]
    cached_pure_vp: NDArray[np.float64] | None
    latent_heat: NDArray[np.float64] | None
    heat_transition_factor: NDArray[np.float64] | None
    thermal_conductivity: float
    temperature: float
    pressure: float
    vapor_paths: NDArray[np.float64]
    weights: NDArray[np.float64]
    volume: float

    @property
    def pure_vp(self) -> NDArray[np.float64]:
        """Return cached pressures (Pa) only for a fixed environment."""
        if self.cached_pure_vp is None:
            raise ValueError("forced rates require a stage temperature")
        return self.cached_pure_vp


@dataclass(frozen=True)
class FastCPUPlan:
    """Immutable validated plan shared across substeps or ODE RHS calls."""

    strategy: Any
    n_boxes: int
    n_particles: int
    n_species: int
    n_gas: int
    inv_density: NDArray[np.float64]
    # Activity kind: "ideal" (inv_ref), "kappa", or "general"
    activity_kind: str
    activity_inv_ref: NDArray[np.float64] | None
    kappa_inv_density: NDArray[np.float64] | None
    kappa_values: NDArray[np.float64] | None
    kappa_water_index: int
    # Surface parameters
    surface_tension: NDArray[np.float64]
    surface_density: NDArray[np.float64]
    surface_phase_index: NDArray[np.intp] | None
    surface_weight_inv_ref: NDArray[np.float64] | None
    boxes: tuple[_BoxFastPlan, ...]
    update_gases: bool
    is_resolved: bool
    is_latent_strategy: bool
    # Precomputed BAT regions: tuple of (weight, c1, c2, scaled_mmr_over_rhor)
    bat_regions: tuple[tuple[float, float, float, float], ...] = ()
    bat_inv_molar: tuple[float, float] = (0.0, 0.0)


def _supports_fast_physics(strategy: Any) -> bool:
    """Admit only material and pressure laws implemented by the fused rates."""
    if "step" in vars(strategy) or "mass_transfer_rate" in vars(strategy):
        return False
    activity = strategy.activity_strategy
    surface = strategy.surface_strategy
    vapor = strategy.vapor_pressure_strategy
    if activity is None or surface is None or vapor is None:
        return False
    # The rate and its analytic gas derivative both assume p = c R T / M.
    vapors = vapor if isinstance(vapor, (list, tuple)) else (vapor,)
    for item in vapors:
        partial = getattr(item, "partial_pressure", None)
        if (
            getattr(partial, "__func__", None)
            is not VaporPressureStrategy.partial_pressure
        ):
            return False
    if type(activity) not in (
        ActivityIdealMass,
        ActivityIdealMolar,
        ActivityIdealVolume,
        ActivityKappaParameter,
        ActivityBAT,
    ):
        return False
    if type(surface) not in (
        SurfaceStrategyMass,
        SurfaceStrategyMolar,
        SurfaceStrategyVolume,
    ):
        return False
    if (
        np.ndim(surface.surface_tension) > 1
        or np.ndim(surface.get_density()) > 1
        or surface.surface_tension_table is not None
        or surface.temperature_table is not None
    ):
        return False
    return True


def supports_fast_cpu_staggered(strategy: Any) -> bool:
    """Return whether both sweeps can share frozen transport and equilibrium."""
    return type(
        strategy
    ) is CondensationIsothermalStaggered and _supports_fast_physics(strategy)


def _compute_frozen_transport_and_equilibrium(
    plan: FastCPUPlan,
    box: int,
    masses: NDArray[np.float64],
    *,
    mixed_precision: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Precompute (k_coeff, equilibrium_vp) once for staggered sweeps."""
    bp = plan.boxes[box]
    n_particles = masses.shape[0]
    n_vol = bp.targets.size
    if n_particles == 0 or n_vol == 0:
        empty = np.zeros((n_particles, n_vol), dtype=np.float64)
        return empty, empty

    rt = GAS_CONSTANT * bp.temperature
    inv_rt = 1.0 / rt
    total_vol = masses @ plan.inv_density
    sigma = _compute_surface_tension(plan, masses, bp.targets)
    surf_rho = plan.surface_density[bp.targets][None, :]

    if mixed_precision:
        tv32 = (total_vol * _MASS_SCALE_UP).astype(np.float32)
        r32 = np.maximum(
            np.cbrt(tv32 * np.float32(_INV_SPHERE)) * _RADIUS_SCALE_DOWN_F32,
            _MIN_RADIUS_F32,
        )
        inv_r32 = np.float32(1.0) / r32
        vkn32 = inv_r32[:, None] * bp.vapor_paths.astype(np.float32)[None, :]
        an32 = bp.a_num.astype(np.float32)[None, :]
        al32 = bp.a_lin.astype(np.float32)[None, :]
        tr32 = (an32 * (np.float32(1.0) + vkn32)) / (
            vkn32 * (vkn32 + al32) + an32
        )
        transport = (
            r32[:, None]
            * tr32
            * (_FOUR_PI * bp.vol_diff).astype(np.float32)[None, :]
        ).astype(np.float64)
        kr_ratio32 = (
            2.0 * sigma * bp.vol_molar[None, :] * inv_rt / surf_rho
        ).astype(np.float32) * inv_r32[:, None]
        if np.any(kr_ratio32 > _KELVIN_F32_LIMIT):
            kelvin = np.exp(
                np.minimum(kr_ratio32.astype(np.float64), _MAX_KELVIN)
            )
        else:
            kelvin = np.exp(kr_ratio32).astype(np.float64)
    else:
        radius = np.maximum(
            np.cbrt(total_vol * _INV_SPHERE), MIN_PARTICLE_RADIUS_M
        )
        inv_r = 1.0 / radius
        vkn = inv_r[:, None] * bp.vapor_paths[None, :]
        tr = (bp.a_num[None, :] * (1.0 + vkn)) / (
            vkn * (vkn + bp.a_lin[None, :]) + bp.a_num[None, :]
        )
        transport = radius[:, None] * tr * (_FOUR_PI * bp.vol_diff)[None, :]
        kr_ratio = (
            (2.0 * sigma * bp.vol_molar[None, :] * inv_rt) / surf_rho
        ) * inv_r[:, None]
        kelvin = np.exp(np.minimum(kr_ratio, _MAX_KELVIN))

    acts = _compute_activities(plan, masses, bp.targets, bp.temperature)
    equilibrium = acts * (bp.pure_vp[None, :] * kelvin)
    k_coeff = transport * (bp.vol_molar * inv_rt)[None, :]
    return k_coeff, equilibrium


def execute_staggered_box_cpu(  # noqa: C901
    strategy: Any,
    aerosol: Aerosol,
    time_step: float,
    *,
    mixed_precision: bool = False,
) -> Aerosol:
    """Execute one staggered box step by reusing frozen geometry/transport."""
    from particula.dynamics.condensation._native_step import (
        retire_evaporated_slots,
    )

    particles = aerosol.particles
    gas = aerosol.gas
    validate_native_time_step(time_step)
    strategy._validate_native_staggered_controls()
    validate_native_step_storage(particles, gas, strategy.update_gases)
    plan = build_fast_cpu_plan(strategy, aerosol, fixed_step=True)
    bp = plan.boxes[0]
    n_particles = particles.n_particles
    if time_step == 0.0 or n_particles == 0 or bp.sources.size == 0:
        return aerosol

    # Compute frozen particle geometry, transport, and equilibrium vapor
    # pressure ONCE for both Gauss-Seidel sweeps (exact model semantics).
    k_coeff, equilibrium = _compute_frozen_transport_and_equilibrium(
        plan, 0, particles.masses[0], mixed_precision=mixed_precision
    )
    if np.any(particles.population[0] == 0.0):
        k_coeff[particles.population[0] == 0.0] = 0.0

    record_fast(plan, particles.masses, particles.population)
    # Preserve exact RNG draw order from CondensationIsothermalStaggered.
    theta = strategy._get_theta_values(n_particles)
    batches = strategy._make_batches(n_particles)
    occupied = particles.population[0] > 0.0
    working_masses = particles.masses[0].copy()
    working_gas = gas.concentration[0].copy()
    residual = strategy._gas_roundoff
    if strategy.update_gases and residual is None:
        residual = np.zeros_like(working_gas)
    is_resolved = particles.distribution_type == "particle_resolved"

    transfer = (
        UnderflowTransfer(
            particles,
            0,
            bp.weights,
            bp.targets,
            gas.concentration[0, bp.sources] if strategy.update_gases else None,
            strategy._underflow_carry,
        )
        if strategy._underflow_carry or np.any(occupied & (bp.weights == 0))
        else None
    )
    for duration in (theta * time_step, (1.0 - theta) * time_step):
        for batch in batches:
            indices = batch[(duration[batch] > 0.0) & occupied[batch]]
            if indices.size == 0:
                continue
            partial_gas = _mapped_partial_pressure(
                working_gas, bp, bp.temperature
            )
            delta = partial_gas[None, :] - equilibrium[indices]
            if not np.all(np.isfinite(delta)):
                delta = np.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)
            rates = k_coeff[indices] * delta
            try:
                with np.errstate(over="raise", invalid="raise"):
                    proposals = rates * duration[indices, None]
            except FloatingPointError as error:
                raise ValueError(
                    "native staggered proposal overflow"
                ) from error
            if not np.all(np.isfinite(proposals)):
                raise ValueError("native staggered proposal overflow")
            w_batch = bp.weights[indices]
            m_batch = working_masses[indices]
            batch_evap = False
            for lane in range(bp.targets.size):
                s_idx = int(bp.sources[lane])
                t_idx = int(bp.targets[lane])
                gas_c = float(working_gas[s_idx])
                new_col, transferred, lane_evap = _finalize_species_fast(
                    m_batch[:, t_idx],
                    w_batch,
                    proposals[:, lane],
                    gas_limit(gas_c, residual, s_idx),
                    all_positive_weights=True,
                )
                if lane_evap:
                    batch_evap = True
                m_batch[:, t_idx] = new_col
                if strategy.update_gases:
                    working_gas[s_idx] = debit_gas(
                        gas_c, transferred, residual, s_idx
                    )
            working_masses[indices] = m_batch
            if batch_evap and not is_resolved:
                validate_bin_mass(m_batch, particles.population[0, indices])
            if is_resolved and batch_evap:
                empty = np.all(m_batch == 0.0, axis=1)
                if np.any(empty):
                    occupied[indices[empty]] = False
            if transfer is not None:
                transfer.check(
                    working_masses, working_gas[bp.sources], batch=indices
                )
    move_empty_pdf_pivots(particles, working_masses)
    np.copyto(particles.masses[0], working_masses)
    if strategy.update_gases:
        np.copyto(gas.concentration[0], working_gas)
    retire_evaporated_slots(particles)
    return aerosol


def supports_fast_cpu_condensation(strategy: Any, aerosol: Aerosol) -> bool:
    """Return whether the standard vectorized CPU fast path applies."""
    return (
        type(strategy) in (CondensationIsothermal, CondensationLatentHeat)
        # Prescribed airflow uses the native FP64 slot-wise heat balance.
        and not (
            isinstance(strategy, CondensationLatentHeat)
            and strategy._has_ventilation
        )
        and not aerosol.fields.particle_names()
        and _supports_fast_physics(strategy)
    )


def _broadcast_species(
    value: Any, width: int, name: str, *, positive: bool = True
) -> NDArray[np.float64]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.full(width, float(arr), dtype=np.float64)
    elif arr.shape == (1,) and width > 1:
        arr = np.full(width, float(arr[0]), dtype=np.float64)
    elif arr.shape != (width,):
        raise ValueError(f"{name} must be scalar or length {width}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    if positive and np.any(arr <= 0.0):
        raise ValueError(f"{name} must be positive")
    return arr.astype(np.float64, copy=False)


def _batched_vapor_paths(molar, diffusion, temps, press, viscosity):
    """Compute a (box, vapor) path matrix [m] from current forcing."""
    if viscosity is not None:
        # The legacy scalar gas helper validates scalar T and P.
        return np.stack(
            [
                _vapor_path(molar, diffusion, t, p, mu)
                for t, p, mu in zip(temps, press, viscosity, strict=True)
            ]
        )
    return _vapor_path(molar, diffusion, temps[:, None], press, None)


def _mapped_partial_pressure(gas_conc, bp, temperature):
    """Return ideal pressures (Pa) in mapped order for one or more boxes."""
    # Match get_partial_pressure and preflight. Rounding RT/M first can
    # turn a finite pressure into infinity and silently zero the flux.
    concentration = np.asarray(gas_conc[..., bp.sources], dtype=np.float64)
    return concentration * GAS_CONSTANT * temperature / bp.vol_molar


def _validate_ambient_pressures(concentrations, molar_mass, temperatures):
    """Check ideal partial pressures (Pa) in full gas order for each box."""
    # Use the solver's plain float64 inputs. A mask or extended precision
    # can otherwise hide an overflowing pressure from the finiteness check.
    with np.errstate(over="ignore"):
        partial = get_partial_pressure(
            np.asarray(concentrations, dtype=np.float64),
            np.asarray(molar_mass, dtype=np.float64),
            np.asarray(temperatures, dtype=np.float64)[:, None],
        )
    if not np.all(np.isfinite(partial)):
        raise ValueError("partial gas pressure must be finite")


def build_fast_cpu_plan(  # noqa: C901
    strategy: Any,
    aerosol: Aerosol,
    dynamic_viscosity: NDArray[np.float64] | None = None,
    *,
    fixed_step: bool = False,
    forced: bool = False,
) -> FastCPUPlan:
    """Prepare transport for fixed steps or the adaptive solver.

    With fixed_step=True, validate ambient pressures for a rate query or
    first fixed step here. Adaptive rates check the full gas at each stage.
    Forced adaptive rates also evaluate pure pressures there, starting
    with the initial rate. The stored temperature may be outside the law's
    domain even when every forced temperature is valid.
    """
    if forced and fixed_step:
        raise ValueError("forced plans require the adaptive solver")
    particles = aerosol.particles
    # Shared transport can skip per-box admission. Adaptive trials have
    # their own mass domain check in CondensationODE._admissible.
    if fixed_step and particles.distribution_type != "particle_resolved":
        validate_bin_mass(particles.masses, particles.population)
    n_boxes, n_particles, n_species = particles.masses.shape
    inv_density = 1.0 / np.asarray(particles.density, dtype=np.float64)

    activity = strategy.activity_strategy
    activity_kind = "general"
    activity_inv_ref: NDArray[np.float64] | None = None
    kappa_inv_density: NDArray[np.float64] | None = None
    kappa_values: NDArray[np.float64] | None = None
    kappa_water_index = 0

    bat_regions: tuple[tuple[float, float, float, float], ...] = ()
    bat_inv_molar: tuple[float, float] = (0.0, 0.0)
    if type(activity) is ActivityIdealMass:
        activity_kind = "ideal"
        activity_inv_ref = np.ones(n_species, dtype=np.float64)
    elif type(activity) is ActivityIdealMolar:
        activity_kind = "ideal"
        molar_ref = _broadcast_species(
            activity.molar_mass, n_species, "activity.molar_mass"
        )
        activity_inv_ref = 1.0 / molar_ref
    elif type(activity) is ActivityIdealVolume:
        activity_kind = "ideal"
        dens_ref = _broadcast_species(
            activity.density, n_species, "activity.density"
        )
        activity_inv_ref = 1.0 / dens_ref
    elif type(activity) is ActivityKappaParameter:
        activity_kind = "kappa"
        molar_ref = _broadcast_species(
            activity.molar_mass, n_species, "activity.molar_mass"
        )
        dens_ref = _broadcast_species(
            activity.density, n_species, "activity.density"
        )
        k_arr = _broadcast_species(
            activity.kappa, n_species, "activity.kappa", positive=False
        )
        if np.any(k_arr < 0.0):
            raise ValueError("activity.kappa must be nonnegative")
        wi = int(activity.water_index)
        if not 0 <= wi < n_species:
            raise ValueError("water_index out of range")
        activity_inv_ref = 1.0 / molar_ref
        kappa_inv_density = 1.0 / dens_ref
        kappa_values = k_arr
        kappa_water_index = wi
    elif type(activity) is ActivityBAT:
        activity_kind = "bat"
        if n_species != 2:
            raise ValueError("BAT requires two particle materials")
        from particula.activity.bat_blending import get_bat_blending_weights
        from particula.activity.bat_coefficients import (
            G19_FIT_HIGH,
            G19_FIT_LOW,
            G19_FIT_MID,
            get_bat_fit_coefficient,
        )
        from particula.activity.convert_functional_group import (
            get_bat_hydroxyl_equivalent_descriptors,
        )
        from particula.activity.ratio import get_molar_mass_ratio

        # Preparation and fallback candidates do not establish observed use.
        descriptors = unqualified(get_bat_hydroxyl_equivalent_descriptors)
        blending = unqualified(get_bat_blending_weights)
        mmr_raw = get_molar_mass_ratio(activity.molar_mass_g)
        o2c_oh, mmr_oh = descriptors(
            oxygen2carbon=activity.oxygen2carbon,
            molar_mass_ratio=mmr_raw,
            functional_group=activity.functional_group,
        )
        if all(np.size(v) == 1 for v in (o2c_oh, mmr_oh, activity.density)):
            o2c_f = float(np.asarray(o2c_oh).item())
            mmr_f = float(np.asarray(mmr_oh).item())
            dens_f = float(np.asarray(activity.density).item())
            weights_bat = blending(mmr_f, o2c_f)
            rhor = 997.0 / dens_f

            def _region_tuple(
                w_val: float, fit: Any
            ) -> tuple[float, float, float, float]:
                c1 = float(
                    np.asarray(
                        get_bat_fit_coefficient(mmr_f, o2c_f, fit.a1)
                    ).item()
                )
                c2 = float(
                    np.asarray(
                        get_bat_fit_coefficient(mmr_f, o2c_f, fit.a2)
                    ).item()
                )
                ratio = (
                    mmr_f * float(fit.s[1]) * (1.0 + o2c_f) ** float(fit.s[0])
                ) / rhor
                return (float(w_val), c1, c2, ratio)

            if float(weights_bat[1]) > 0.0:
                if float(weights_bat[0]) > 0.0:
                    bat_regions = (
                        _region_tuple(float(weights_bat[0]), G19_FIT_LOW),
                        _region_tuple(float(weights_bat[1]), G19_FIT_MID),
                    )
                else:
                    bat_regions = (
                        _region_tuple(float(weights_bat[2]), G19_FIT_HIGH),
                        _region_tuple(float(weights_bat[1]), G19_FIT_MID),
                    )
            else:
                bat_regions = (_region_tuple(1.0, G19_FIT_HIGH),)
            bat_inv_molar = (
                1.0 / 0.01801528,
                1.0 / float(activity.molar_mass_kg),
            )

    surface = strategy.surface_strategy
    surf_tension = _broadcast_species(
        surface.surface_tension, n_species, "surface.surface_tension"
    )
    surf_density = _broadcast_species(
        surface.get_density(), n_species, "surface.density"
    )
    surf_phase: NDArray[np.intp] | None = None
    surf_weight_inv_ref: NDArray[np.float64] | None = None
    if surface.phase_index is not None:
        raw_phase = np.asarray(surface.phase_index, dtype=np.intp)
        if raw_phase.shape == (n_species,):
            surf_phase = raw_phase
            if type(surface) is SurfaceStrategyMass:
                surf_weight_inv_ref = np.ones(n_species, dtype=np.float64)
            elif type(surface) is SurfaceStrategyVolume:
                surf_weight_inv_ref = 1.0 / surf_density
            elif type(surface) is SurfaceStrategyMolar:
                smm = _broadcast_species(
                    surface.molar_mass, n_species, "surface.molar_mass"
                )
                surf_weight_inv_ref = 1.0 / smm

    box_plans: list[_BoxFastPlan] = []
    gas_part = aerosol.gas.partitioning
    uniform_part = gas_part.ndim == 1 or bool(
        n_boxes > 0 and np.all(gas_part == gas_part[0])
    )
    if (
        n_boxes >= 4
        and uniform_part
        and particles.distribution_type in ("particle_resolved", "discrete")
    ):
        temps_all = np.asarray(
            aerosol.environment.temperature, dtype=np.float64
        )
        press_all = np.asarray(aerosol.environment.pressure, dtype=np.float64)
        if not np.all(np.isfinite(temps_all) & (temps_all > 0.0)):
            raise ValueError("temperature must be positive and finite")
        if not np.all(np.isfinite(press_all) & (press_all > 0.0)):
            raise ValueError("pressure must be positive and finite")
        # Transport parameters are shared, but gas inventories vary by box.
        concentrations = aerosol.gas.concentration
        if not np.all(np.isfinite(concentrations)) or np.any(
            concentrations < 0
        ):
            raise ValueError("gas concentration must be finite and nonnegative")
        view0 = _cpu_batch.box_view(aerosol, 0)
        sources0, targets0, molar0, diff0, acc0 = strategy._native_parameters(
            view0.particles,
            view0.gas,
            float(temps_all[0]),
            float(press_all[0]),
        )
        strategy._resolve_strategies()
        if fixed_step:
            _validate_ambient_pressures(concentrations, molar0, temps_all)
        sources = sources0.astype(np.intp, copy=True)
        targets = targets0.astype(np.intp, copy=True)
        vol_molar = molar0[sources].astype(np.float64, copy=True)
        vol_diff = diff0[sources].astype(np.float64, copy=True)
        factors = strategy._native_heat_factors(view0.gas)
        heat_factors = None if factors is None else factors[sources]
        vol_acc = acc0[sources].astype(np.float64, copy=True)
        a_num = _FS_NUM * vol_acc
        a_lin = 1.0 + _FS_DEN * vol_acc
        mfp_all = _batched_vapor_paths(
            vol_molar, vol_diff, temps_all, press_all, dynamic_viscosity
        )
        weights_all = particles.population / particles.volume[:, None]
        temp_cache: dict[
            float,
            tuple[
                NDArray[np.float64] | None, NDArray[np.float64] | None, float
            ],
        ] = {}
        for box in range(n_boxes):
            temp = float(temps_all[box])
            cached = temp_cache.get(temp)
            if cached is None:
                pure_vp_vol = None
                if not forced:
                    pure_vp_vol = _native_pure_pressures(
                        strategy.vapor_pressure_strategy,
                        len(view0.gas.name),
                        temp,
                    )[sources].astype(np.float64, copy=True)
                heat_full = strategy._native_latent_heat_values(view0.gas, temp)
                heat_vol = (
                    None if heat_full is None else heat_full[sources].copy()
                )
                tk = (
                    float(get_thermal_conductivity(temp))
                    if heat_vol is not None
                    else 0.0
                )
                cached = (pure_vp_vol, heat_vol, tk)
                temp_cache[temp] = cached
            pure_vp_vol, heat_vol, tk = cached
            box_plans.append(
                _BoxFastPlan(
                    sources=sources,
                    targets=targets,
                    vol_molar=vol_molar,
                    vol_diff=vol_diff,
                    vol_acc=vol_acc,
                    a_num=a_num,
                    a_lin=a_lin,
                    cached_pure_vp=pure_vp_vol,
                    latent_heat=heat_vol,
                    heat_transition_factor=heat_factors,
                    thermal_conductivity=tk,
                    temperature=temp,
                    pressure=float(press_all[box]),
                    vapor_paths=mfp_all[box],
                    weights=weights_all[box],
                    volume=float(particles.volume[box]),
                )
            )
    else:
        for box in range(n_boxes):
            view = _cpu_batch.box_view(aerosol, box)
            temp = float(view.environment.temperature[0])
            pres = float(view.environment.pressure[0])
            sources, targets, molar, diffusion, accommodation = (
                strategy._native_parameters(
                    view.particles, view.gas, temp, pres
                )
            )
            strategy._resolve_strategies()
            pure_vp_full = None
            if fixed_step:
                pure_vp_full, _ = _native_gas_pressures(
                    strategy.vapor_pressure_strategy, view.gas, temp
                )
            elif not forced:
                pure_vp_full = _native_pure_pressures(
                    strategy.vapor_pressure_strategy, len(view.gas.name), temp
                )
            pure_vp_vol = (
                None
                if pure_vp_full is None
                else pure_vp_full[sources].astype(np.float64, copy=True)
            )
            factors = strategy._native_heat_factors(view.gas)
            heat_factors = None if factors is None else factors[sources]
            heat_full = strategy._native_latent_heat_values(view.gas, temp)
            heat_vol = None if heat_full is None else heat_full[sources].copy()
            visc_b = (
                None
                if dynamic_viscosity is None
                else float(dynamic_viscosity[box])
            )
            vol_molar = molar[sources].astype(np.float64, copy=True)
            vol_diff = diffusion[sources].astype(np.float64, copy=True)
            vol_acc = accommodation[sources].astype(np.float64, copy=True)
            box_plans.append(
                _BoxFastPlan(
                    sources=sources.astype(np.intp, copy=True),
                    targets=targets.astype(np.intp, copy=True),
                    vol_molar=vol_molar,
                    vol_diff=vol_diff,
                    vol_acc=vol_acc,
                    a_num=_FS_NUM * vol_acc,
                    a_lin=1.0 + _FS_DEN * vol_acc,
                    cached_pure_vp=pure_vp_vol,
                    latent_heat=heat_vol,
                    heat_transition_factor=heat_factors,
                    thermal_conductivity=(
                        float(get_thermal_conductivity(temp))
                        if heat_vol is not None
                        else 0.0
                    ),
                    temperature=temp,
                    pressure=pres,
                    vapor_paths=_vapor_path(
                        vol_molar, vol_diff, temp, pres, visc_b
                    ),
                    weights=condensation_population_weights(
                        view.particles
                    ).copy(),
                    volume=float(view.particles.volume[0]),
                )
            )

    return FastCPUPlan(
        strategy=strategy,
        n_boxes=n_boxes,
        n_particles=n_particles,
        n_species=n_species,
        n_gas=len(aerosol.gas.name),
        inv_density=inv_density,
        activity_kind=activity_kind,
        activity_inv_ref=activity_inv_ref,
        kappa_inv_density=kappa_inv_density,
        kappa_values=kappa_values,
        kappa_water_index=kappa_water_index,
        surface_tension=surf_tension,
        surface_density=surf_density,
        surface_phase_index=surf_phase,
        surface_weight_inv_ref=surf_weight_inv_ref,
        boxes=tuple(box_plans),
        update_gases=bool(strategy.update_gases),
        is_resolved=(particles.distribution_type == "particle_resolved"),
        is_latent_strategy=isinstance(strategy, CondensationLatentHeat),
        bat_regions=bat_regions,
        bat_inv_molar=bat_inv_molar,
    )


@unqualified
def _compute_activities(  # noqa: C901
    plan: FastCPUPlan,
    masses: NDArray[np.float64],
    targets: NDArray[np.intp],
    temperature: float,
    particle_view: Any | None = None,
) -> NDArray[np.float64]:
    """Compute neutral activities for mapped target lanes, shape (N, n_vol)."""
    n_particles = masses.shape[0]
    n_vol = targets.size
    if n_vol == 0 or n_particles == 0:
        return np.zeros((n_particles, n_vol), dtype=np.float64)

    if plan.activity_kind == "ideal" and plan.activity_inv_ref is not None:
        total = masses @ plan.activity_inv_ref
        inv_total = np.zeros_like(total)
        np.divide(1.0, total, out=inv_total, where=total > 0.0)
        if targets.size == masses.shape[1] and np.array_equal(
            targets, np.arange(masses.shape[1])
        ):
            return (masses * plan.activity_inv_ref[None, :]) * inv_total[
                :, None
            ]
        return (
            masses[:, targets] * plan.activity_inv_ref[targets][None, :]
        ) * inv_total[:, None]

    if (
        plan.activity_kind == "kappa"
        and plan.activity_inv_ref is not None
        and plan.kappa_inv_density is not None
        and plan.kappa_values is not None
    ):
        total_moles = masses @ plan.activity_inv_ref
        inv_moles = np.zeros_like(total_moles)
        np.divide(1.0, total_moles, out=inv_moles, where=total_moles > 0.0)
        acts = (
            masses[:, targets] * plan.activity_inv_ref[targets][None, :]
        ) * inv_moles[:, None]
        wi = plan.kappa_water_index
        water_lanes = np.flatnonzero(targets == wi)
        if water_lanes.size > 0:
            vols = masses * plan.kappa_inv_density[None, :]
            water_v = vols[:, wi]
            total_v = np.add.reduce(vols, axis=1)
            solute_v = total_v - water_v
            kappa_v = vols @ plan.kappa_values - (
                plan.kappa_values[wi] * water_v
            )
            water_act = np.zeros(n_particles, dtype=np.float64)
            has_water = water_v > 0.0
            pure_water = has_water & (solute_v <= 0.0)
            mixed = has_water & (solute_v > 0.0)
            water_act[pure_water] = 1.0
            if np.any(mixed):
                water_act[mixed] = 1.0 / (1.0 + kappa_v[mixed] / water_v[mixed])
            acts[:, water_lanes] = water_act[:, None]
        return acts

    if plan.activity_kind == "bat":
        acts = np.zeros((n_particles, n_vol), dtype=np.float64)
        nonzero = (masses[:, 0] > 0.0) | (masses[:, 1] > 0.0)
        if np.any(nonzero):
            if plan.bat_regions:
                from particula.util.machine_limit import get_safe_exp

                m_nz = masses[nonzero]
                inv_mw, inv_mo = plan.bat_inv_molar
                w_moles = m_nz[:, 0] * inv_mw
                o_moles = m_nz[:, 1] * inv_mo
                x_org = o_moles / (w_moles + o_moles)
                one_m_x = 1.0 - x_org
                gibbs = np.zeros_like(x_org)
                dgibbs = np.zeros_like(x_org)
                nz_x = x_org != 0.0
                safe_x = np.where(nz_x, x_org, 1.0)
                for w_reg, c1, c2, ratio in plan.bat_regions:
                    phi2 = x_org / (x_org + one_m_x * ratio)
                    one_m_phi2 = 1.0 - phi2
                    sum1 = c1 + c2 * (1.0 - 2.0 * phi2)
                    g_r = phi2 * one_m_phi2 * sum1
                    phi_over_x = np.where(nz_x, phi2 / safe_x, 1.0 / ratio)
                    dg_r = (
                        (1.0 - 2.0 * phi2) * sum1 - 2.0 * c2 * phi2 * one_m_phi2
                    ) * (ratio * phi_over_x * phi_over_x)
                    if w_reg == 1.0:
                        gibbs += g_r
                        dgibbs += dg_r
                    else:
                        gibbs += w_reg * g_r
                        dgibbs += w_reg * dg_r
                water_a = get_safe_exp(gibbs - x_org * dgibbs) * one_m_x
                org_a = get_safe_exp(gibbs + one_m_x * dgibbs) * x_org
            else:
                water_a, org_a = plan.strategy.activity_strategy._activity_pair(
                    masses[nonzero]
                )
            for lane, t_idx in enumerate(targets):
                acts[nonzero, lane] = water_a if int(t_idx) == 0 else org_a
        return acts

    if particle_view is not None:
        return _native_neutral_activities(
            plan.strategy.activity_strategy,
            particle_view,
            temperature,
            targets,
        )
    # Fallback using raw activity method directly on (N, S) masses.
    raw = np.asarray(
        plan.strategy.activity_strategy.activity(masses), dtype=np.float64
    )
    if raw.ndim == 1:
        raw = raw[:, None]
    return raw[:, targets]


def _compute_surface_tension(
    plan: FastCPUPlan,
    masses: NDArray[np.float64],
    targets: NDArray[np.intp],
) -> NDArray[np.float64]:
    """Return surface tension for target lanes: (1, n_vol) or (N, n_vol)."""
    if plan.surface_phase_index is None or plan.surface_weight_inv_ref is None:
        return plan.surface_tension[targets][None, :]
    weights = masses * plan.surface_weight_inv_ref[None, :]
    n_particles = masses.shape[0]
    out = np.empty((n_particles, targets.size), dtype=np.float64)
    phases = plan.surface_phase_index
    cache: dict[int, NDArray[np.float64]] = {}
    for lane, target in enumerate(targets):
        phase_id = int(phases[target])
        if phase_id not in cache:
            members = np.flatnonzero(phases == phase_id)
            phase_w = weights[:, members]
            w_sum = np.add.reduce(phase_w, axis=1)
            weighted = phase_w @ plan.surface_tension[members]
            fallback = float(np.mean(plan.surface_tension[members]))
            sigma = np.full(n_particles, fallback, dtype=np.float64)
            np.divide(weighted, w_sum, out=sigma, where=w_sum > 0.0)
            cache[phase_id] = sigma
        out[:, lane] = cache[phase_id]
    return out


def _evaluate_box_rates_blocked(  # noqa: C901
    plan: FastCPUPlan,
    bp: _BoxFastPlan,
    masses: NDArray[np.float64],
    population: NDArray[np.float64],
    gas_conc: NDArray[np.float64],
    temp: float,
    vapor_paths: NDArray[np.float64],
    pure_vp: NDArray[np.float64],
    *,
    mixed_precision: bool = False,
    latent_heat: NDArray[np.float64] | None = None,
    thermal_k: float = 0.0,
    chunk: int = 2048,
) -> NDArray[np.float64]:
    """L2-cache-blocked in-place ufunc rate kernel for large (N, V) boxes."""
    n = masses.shape[0]
    v = bp.targets.size
    out = np.empty((n, v), dtype=np.float64)
    rt = GAS_CONSTANT * temp
    inv_rt = 1.0 / rt
    sigma = plan.surface_tension[bp.targets][None, :]
    surf_rho = plan.surface_density[bp.targets][None, :]
    kr_base = (2.0 * sigma * bp.vol_molar[None, :] * inv_rt) / surf_rho
    p_gas = _mapped_partial_pressure(gas_conc, bp, temp)
    k_scale = (_FOUR_PI * bp.vol_diff)[None, :]
    m_inv_rt = (bp.vol_molar * inv_rt)[None, :]
    mfp_s = vapor_paths[None, :]
    a_num = bp.a_num[None, :]
    a_lin = bp.a_lin[None, :]
    vp = pure_vp[None, :]
    is_ideal = plan.activity_kind == "ideal"
    inv_ref = plan.activity_inv_ref
    if is_ideal and inv_ref is None:
        raise ValueError("blocked ideal rate evaluation requires inv_ref")
    full_contig = v == masses.shape[1] and np.array_equal(
        bp.targets, np.arange(masses.shape[1])
    )
    has_zero_pop = bool(np.any(population == 0.0))

    if bp.latent_heat is not None and (latent_heat is None or thermal_k <= 0.0):
        raise ValueError(
            "blocked latent-heat evaluation requires latent_heat and "
            "positive thermal_k"
        )
    if latent_heat is not None:
        r_spec = GAS_CONSTANT / bp.vol_molar
        inv_temp = 1.0 / temp
        lh_scale = (
            bp.vol_diff
            * latent_heat
            * (inv_temp / thermal_k)
            * (latent_heat * inv_temp / r_spec - 1.0)
        )[None, :]
        lh_const = (r_spec * temp)[None, :]
    else:
        lh_scale = None
        lh_const = None

    c_max = min(chunk, n)
    buf1 = np.empty((c_max, v), dtype=np.float64)
    buf2 = np.empty((c_max, v), dtype=np.float64)
    buf3 = np.empty((c_max, v), dtype=np.float64)
    if mixed_precision:
        buf1_32 = np.empty((c_max, v), dtype=np.float32)
        buf2_32 = np.empty((c_max, v), dtype=np.float32)
        mfp_s32 = mfp_s.astype(np.float32)
        a_num32 = a_num.astype(np.float32)
        a_lin32 = a_lin.astype(np.float32)
        k_scale32 = k_scale.astype(np.float32)
        kr_base32 = kr_base.astype(np.float32)

    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        c = e - s
        b1, b2, b3 = buf1[:c], buf2[:c], buf3[:c]
        # Keep the vapor factor in the output slice until transport is ready.
        oc = out[s:e]
        mc = masses[s:e]
        tv = mc @ plan.inv_density
        if mixed_precision:
            f1, f2 = buf1_32[:c], buf2_32[:c]
            tv32 = (tv * _MASS_SCALE_UP).astype(np.float32)
            r32 = np.cbrt(tv32 * np.float32(_INV_SPHERE))
            r32 *= _RADIUS_SCALE_DOWN_F32
            np.maximum(r32, _MIN_RADIUS_F32, out=r32)
            inv_r32 = np.reciprocal(r32)
            np.multiply(inv_r32[:, None], mfp_s32, out=f1)
            np.add(f1, a_lin32, out=f2)
            np.multiply(f2, f1, out=f2)
            np.add(f2, a_num32, out=f2)
            np.add(f1, np.float32(1.0), out=f1)
            np.multiply(f1, a_num32, out=f1)
            np.divide(f1, f2, out=f1)
            if bp.heat_transition_factor is not None:
                np.copyto(oc, f1)
            np.multiply(f1, r32[:, None], out=f1)
            np.multiply(f1, k_scale32, out=f1)
            np.copyto(b1, f1)

            np.multiply(inv_r32[:, None], kr_base32, out=f2)
            if np.any(f2 > _KELVIN_F32_LIMIT):
                np.copyto(b2, f2)
                np.minimum(b2, _MAX_KELVIN, out=b2)
                np.exp(b2, out=b2)
            else:
                np.exp(f2, out=f2)
                np.copyto(b2, f2)
        else:
            r = np.cbrt(tv * _INV_SPHERE)
            np.maximum(r, MIN_PARTICLE_RADIUS_M, out=r)
            inv_r = np.reciprocal(r)
            np.multiply(inv_r[:, None], mfp_s, out=b1)
            np.add(b1, a_lin, out=b2)
            np.multiply(b2, b1, out=b2)
            np.add(b2, a_num, out=b2)
            np.add(b1, 1.0, out=b1)
            np.multiply(b1, a_num, out=b1)
            np.divide(b1, b2, out=b1)
            if bp.heat_transition_factor is not None:
                np.copyto(oc, b1)
            np.multiply(b1, r[:, None], out=b1)
            np.multiply(b1, k_scale, out=b1)

            np.multiply(inv_r[:, None], kr_base, out=b2)
            np.minimum(b2, _MAX_KELVIN, out=b2)
            np.exp(b2, out=b2)

        if is_ideal and inv_ref is not None:
            tm = mc @ inv_ref
            inv_tm = np.zeros_like(tm)
            np.divide(1.0, tm, out=inv_tm, where=tm > 0.0)
            if full_contig:
                np.multiply(mc, inv_ref[None, :], out=b3)
            else:
                np.multiply(
                    mc[:, bp.targets], inv_ref[bp.targets][None, :], out=b3
                )
            np.multiply(b3, inv_tm[:, None], out=b3)
        else:
            np.copyto(b3, _compute_activities(plan, mc, bp.targets, temp))

        # b3 holds equilibrium = kelvin * pure_vp * activity
        np.multiply(b3, vp, out=b3)
        np.multiply(b3, b2, out=b3)
        # b2 holds delta = p_gas - equilibrium
        np.subtract(p_gas[None, :], b3, out=b2)
        if not np.all(np.isfinite(b2)):
            np.nan_to_num(b2, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.multiply(b1, b2, out=b1)
        if lh_scale is None or lh_const is None:
            np.multiply(b1, m_inv_rt, out=oc)
        elif bp.heat_transition_factor is not None:
            if has_zero_pop:
                b3[population[s:e] == 0.0] = 0.0
            oc[:] = _independent_heat_rate(
                b1 / lh_const,
                b3 * lh_scale,
                lh_const,
                oc,
                bp.heat_transition_factor,
            )
        else:
            # b3 becomes thermal_factor = equilibrium * lh_scale + lh_const
            np.multiply(b3, lh_scale, out=b3)
            np.add(b3, lh_const, out=b3)
            if np.any(b3 <= 0.0):
                raise ValueError(
                    "Thermal resistance factor must be positive; check inputs."
                )
            np.divide(b1, b3, out=oc)
        if has_zero_pop:
            oc[population[s:e] == 0.0] = 0.0
    return out


@unqualified
def evaluate_fast_box_rates(  # noqa: C901
    plan: FastCPUPlan,
    box: int,
    masses: NDArray[np.float64],
    population: NDArray[np.float64],
    gas_conc: NDArray[np.float64],
    *,
    mixed_precision: bool = False,
    temperature: float | None = None,
    pressure: float | None = None,
    dynamic_viscosity: float | None = None,
    particle_view: Any | None = None,
) -> NDArray[np.float64]:
    """Compute per-particle mass transfer rates [kg/s], shape (N, n_vol)."""
    bp = plan.boxes[box]
    n_particles = masses.shape[0]
    n_vol = bp.targets.size
    if n_particles == 0 or n_vol == 0:
        return np.zeros((n_particles, n_vol), dtype=np.float64)

    temp = bp.temperature if temperature is None else float(temperature)
    pres = bp.pressure if pressure is None else float(pressure)
    if temperature is None and pressure is None and dynamic_viscosity is None:
        vapor_paths = bp.vapor_paths
        pure_vp = bp.pure_vp
        latent_heat = bp.latent_heat
        thermal_k = bp.thermal_conductivity
    else:
        vapor_paths = _vapor_path(
            bp.vol_molar, bp.vol_diff, temp, pres, dynamic_viscosity
        )
        if temperature is not None:
            pure_vp = _native_pure_pressures(
                plan.strategy.vapor_pressure_strategy, plan.n_gas, temp
            )[bp.sources]
            heat_strat = getattr(plan.strategy, "_latent_heat_strategy", None)
            if heat_strat is not None:
                h_raw = np.asarray(
                    heat_strat.latent_heat(temp), dtype=np.float64
                )
                if h_raw.ndim == 0:
                    latent_heat = np.full(n_vol, float(h_raw), dtype=np.float64)
                else:
                    latent_heat = h_raw[bp.sources]
                thermal_k = float(get_thermal_conductivity(temp))
            else:
                latent_heat = None
                thermal_k = 0.0
        else:
            pure_vp = bp.pure_vp
            latent_heat = bp.latent_heat
            thermal_k = bp.thermal_conductivity

    if (
        plan.activity_kind in ("ideal", "kappa")
        and plan.surface_phase_index is None
        and n_particles * n_vol >= 100_000
    ):
        return _evaluate_box_rates_blocked(
            plan,
            bp,
            masses,
            population,
            gas_conc,
            temp,
            vapor_paths,
            pure_vp,
            mixed_precision=mixed_precision,
            latent_heat=latent_heat,
            thermal_k=thermal_k,
        )

    rt = GAS_CONSTANT * temp
    inv_rt = 1.0 / rt
    total_vol = masses @ plan.inv_density
    sigma = _compute_surface_tension(plan, masses, bp.targets)
    surf_rho = plan.surface_density[bp.targets][None, :]

    if mixed_precision:
        tv32 = (total_vol * _MASS_SCALE_UP).astype(np.float32)
        r32 = np.maximum(
            np.cbrt(tv32 * np.float32(_INV_SPHERE)) * _RADIUS_SCALE_DOWN_F32,
            _MIN_RADIUS_F32,
        )
        inv_r32 = np.float32(1.0) / r32
        vkn32 = inv_r32[:, None] * vapor_paths.astype(np.float32)[None, :]
        an32 = bp.a_num.astype(np.float32)[None, :]
        al32 = bp.a_lin.astype(np.float32)[None, :]
        tr32 = (an32 * (np.float32(1.0) + vkn32)) / (
            vkn32 * (vkn32 + al32) + an32
        )
        transport = (
            r32[:, None]
            * tr32
            * (_FOUR_PI * bp.vol_diff).astype(np.float32)[None, :]
        ).astype(np.float64)
        kr_ratio32 = (
            2.0 * sigma * bp.vol_molar[None, :] * inv_rt / surf_rho
        ).astype(np.float32) * inv_r32[:, None]
        if np.any(kr_ratio32 > _KELVIN_F32_LIMIT):
            kelvin = np.exp(
                np.minimum(kr_ratio32.astype(np.float64), _MAX_KELVIN)
            )
        else:
            kelvin = np.exp(kr_ratio32).astype(np.float64)
    else:
        radius = np.maximum(
            np.cbrt(total_vol * _INV_SPHERE), MIN_PARTICLE_RADIUS_M
        )
        inv_r = 1.0 / radius
        vkn = inv_r[:, None] * vapor_paths[None, :]
        tr = (bp.a_num[None, :] * (1.0 + vkn)) / (
            vkn * (vkn + bp.a_lin[None, :]) + bp.a_num[None, :]
        )
        transport = radius[:, None] * tr * (_FOUR_PI * bp.vol_diff)[None, :]
        kr_ratio = (
            (2.0 * sigma * bp.vol_molar[None, :] * inv_rt) / surf_rho
        ) * inv_r[:, None]
        kelvin = np.exp(np.minimum(kr_ratio, _MAX_KELVIN))

    acts = _compute_activities(
        plan, masses, bp.targets, temp, particle_view=particle_view
    )
    equilibrium = acts * (pure_vp[None, :] * kelvin)
    partial_gas = _mapped_partial_pressure(gas_conc, bp, temp)
    delta = partial_gas[None, :] - equilibrium
    if not np.all(np.isfinite(delta)):
        delta = np.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)

    if latent_heat is None:
        rates = (transport * delta) * (bp.vol_molar * inv_rt)[None, :]
    else:
        r_spec = GAS_CONSTANT / bp.vol_molar
        inv_temp = 1.0 / temp
        if bp.heat_transition_factor is not None:
            equilibrium[population == 0.0] = 0.0
        diff_term = (
            bp.vol_diff[None, :]
            * latent_heat[None, :]
            * equilibrium
            * (inv_temp / thermal_k)
        )
        corr_term = (latent_heat * inv_temp / r_spec - 1.0)[None, :]
        base = (r_spec * temp)[None, :]
        if bp.heat_transition_factor is not None:
            rates = _independent_heat_rate(
                (transport * delta) / base,
                diff_term * corr_term,
                base,
                tr32 if mixed_precision else tr,
                bp.heat_transition_factor,
            )
        else:
            thermal_factor = diff_term * corr_term + base
            if np.any(thermal_factor <= 0.0):
                raise ValueError(
                    "Thermal resistance factor must be positive; check inputs."
                )
            rates = (transport * delta) / thermal_factor

    if np.any(population == 0.0):
        rates[population == 0.0] = 0.0
    return rates


def _fast_weighted_sum(
    values: NDArray[np.float64], weights: NDArray[np.float64]
) -> float:
    """Weighted sum with exact fsum for small arrays and BLAS dot for large."""
    try:
        with np.errstate(over="raise", invalid="raise"):
            if values.size <= 256:
                result = math.fsum(values * weights)
            else:
                result = float(np.dot(values, weights))
    except (FloatingPointError, OverflowError) as error:
        raise ValueError("native condensation inventory overflow") from error
    if not math.isfinite(result):
        raise ValueError("native condensation inventory must remain finite")
    return result


def _finalize_species_fast(  # noqa: C901
    masses_s: NDArray[np.float64],
    weights: NDArray[np.float64],
    proposal_s: NDArray[np.float64],
    gas_c: float,
    *,
    all_positive_weights: bool = False,
) -> tuple[NDArray[np.float64], float, bool]:
    """Limit evaporation then uptake with conservative ULP reconciliation.

    Returns ``(updated_masses, realized_uptake_kg_m3, any_evaporation)``.
    """
    if (
        all_positive_weights
        and proposal_s.size > 0
        and float(np.min(proposal_s)) >= 0.0
    ):
        uptake = proposal_s
        demand = _fast_weighted_sum(uptake, weights)
        if demand > gas_c:
            scale = float(np.nextafter(gas_c / demand, 0.0))
            uptake = uptake * max(scale, 0.0)
        updated = masses_s + uptake
        if not np.all(np.isfinite(updated)):
            raise ValueError("native condensation masses must remain finite")
        for _ in range(4):
            transferred = _fast_weighted_sum(updated - masses_s, weights)
            if transferred <= gas_c:
                return updated, transferred, False
            gaining = updated > masses_s
            updated[gaining] = np.nextafter(updated[gaining], masses_s[gaining])
        raise ValueError(
            "native condensation transfer is not representable conservatively"
        )

    # Fast rates already zero unoccupied slots. A density rounded to zero
    # still permits a finite per-member change at an occupied node.
    delta = np.maximum(proposal_s, -masses_s)
    evap_mask = delta < 0.0
    any_evap = bool(np.any(evap_mask))
    if any_evap:
        evaporated_mass = np.where(
            evap_mask, np.maximum(masses_s + delta, 0.0), masses_s
        )
        release = -_fast_weighted_sum(evaporated_mass - masses_s, weights)
    else:
        evaporated_mass = masses_s
        release = 0.0

    uptake = np.maximum(delta, 0.0)
    demand = _fast_weighted_sum(uptake, weights)
    available = gas_c + release
    if not math.isfinite(available):
        raise ValueError(
            "native condensation available inventory must remain finite"
        )
    if demand > available:
        scale = float(np.nextafter(available / demand, 0.0))
        uptake = uptake * max(scale, 0.0)

    updated = evaporated_mass + uptake
    if not np.all(np.isfinite(updated)):
        raise ValueError("native condensation masses must remain finite")
    for _ in range(4):
        transferred = _fast_weighted_sum(updated - masses_s, weights)
        if transferred <= gas_c:
            return updated, transferred, any_evap
        gaining = updated > masses_s
        updated[gaining] = np.nextafter(updated[gaining], masses_s[gaining])
    raise ValueError(
        "native condensation transfer is not representable conservatively"
    )


def rate_mass_condensation_cpu(
    process: Any, aerosol: Aerosol
) -> NDArray[np.float64]:
    """Evaluate vectorized per-box condensation mass-density rates [kg/m³/s]."""
    _cpu_batch.validate(aerosol)
    process._validate_batch(aerosol)
    plan = build_fast_cpu_plan(
        process.condensation_strategy, aerosol, fixed_step=True
    )
    mixed = process.algorithm_mode == "mixed_precision"
    out = np.zeros_like(aerosol.particles.masses)
    for box, bp in enumerate(plan.boxes):
        if bp.targets.size == 0:
            continue
        rates_vol = evaluate_fast_box_rates(
            plan,
            box,
            aerosol.particles.masses[box],
            aerosol.particles.population[box],
            aerosol.gas.concentration[box],
            mixed_precision=mixed,
        )
        weighted = rates_vol * bp.weights[:, None]
        out[box, :, bp.targets] = weighted.T
    record_fast(plan, aerosol.particles.masses, aerosol.particles.population)
    return out


def _can_batch_multibox_cpu(plan: FastCPUPlan) -> bool:
    """Return True when all boxes share layout for 3D (B, N, V) evaluation."""
    if plan.n_boxes < 4 or plan.n_particles == 0:
        return False
    if (
        plan.activity_kind not in ("ideal", "kappa")
        or plan.activity_inv_ref is None
    ):
        return False
    if plan.surface_phase_index is not None:
        return False
    bp0 = plan.boxes[0]
    if bp0.targets.size == 0:
        return False
    has_heat0 = bp0.latent_heat is not None
    for bp in plan.boxes[1:]:
        if not (
            np.array_equal(bp.sources, bp0.sources)
            and np.array_equal(bp.targets, bp0.targets)
            and (bp.latent_heat is not None) == has_heat0
        ):
            return False
    return True


def _can_batch_pressure_law(law):
    """Require native laws whose coefficients preserve scalar arithmetic."""
    if type(law) in (TableVaporPressureStrategy, WaterBuckStrategy):
        coefficients = ()
    elif type(law) is ConstantVaporPressureStrategy:
        # The constant law fills a float64 result regardless of input dtype.
        return (
            "pure_vapor_pressure" not in vars(law)
            and np.ndim(law.vapor_pressure) == 0
        )
    elif type(law) is AntoineVaporPressureStrategy:
        coefficients = (law.a, law.b, law.c)
    elif type(law) is ClausiusClapeyronStrategy:
        coefficients = (
            law.latent_heat,
            law.temperature_initial,
            law.pressure_initial,
        )
    elif type(law) is ArblasterLiquidVaporPressureStrategy:
        coefficients = law.coefficients
    elif _native_hybrid(law):
        if not (
            _can_batch_pressure_law(law.liquid_strategy)
            and _can_batch_pressure_law(law.clausius_strategy)
        ):
            return False
        coefficients = (law.boiling_point, law.transition_width)
    else:
        return False
    # NumPy can keep a Python float calculation in the coefficient's dtype
    # but promote it with a float64 array, reversing flux near equilibrium.
    return "pure_vapor_pressure" not in vars(law) and all(
        type(value) in (float, int, np.float64) for value in coefficients
    )


@unqualified
def _batched_pure_pressures(vapor, n_gas, temperatures):
    """Return validated pure pressures (Pa) in box by full gas order."""
    # Custom laws, including either child of a hybrid, may require a scalar.
    if (
        isinstance(vapor, (list, tuple))
        and len(vapor) == n_gas
        and all(_can_batch_pressure_law(law) for law in vapor)
    ):
        pure = _pure_vapor_pressure_from_strategy(vapor, temperatures).T
        if pure.shape != (temperatures.size, n_gas):
            raise ValueError(
                "vapor pressure must be scalar or full-gas ordered"
            )
        if not np.all(np.isfinite(pure)) or np.any(pure < 0):
            raise ValueError(
                "pure vapor pressure must be finite and nonnegative"
            )
        return pure
    return np.stack(
        [_native_pure_pressures(vapor, n_gas, temp) for temp in temperatures]
    )


@unqualified
def _batched_box_thermo(
    plan: FastCPUPlan,
    temps: NDArray[np.float64] | None,
    press: NDArray[np.float64] | None,
    viscosity: NDArray[np.float64] | None,
    base_temps: NDArray[np.float64],
    base_press: NDArray[np.float64],
    base_mfps: NDArray[np.float64],
    base_vp: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute per-box (temps, mfps, pure_vp) arrays for 3D batched ODE RHS."""
    if temps is None and press is None and base_vp is not None:
        return base_temps, base_mfps, base_vp
    b_temps = (
        base_temps if temps is None else np.asarray(temps, dtype=np.float64)
    )
    b_press = (
        base_press if press is None else np.asarray(press, dtype=np.float64)
    )
    bp0 = plan.boxes[0]
    b_mfps = _batched_vapor_paths(
        bp0.vol_molar, bp0.vol_diff, b_temps, b_press, viscosity
    )
    if temps is None:
        if base_vp is None:
            raise ValueError("forced rates require a stage temperature")
        return b_temps, b_mfps, base_vp
    b_vp = _batched_pure_pressures(
        plan.strategy.vapor_pressure_strategy, plan.n_gas, b_temps
    )[:, bp0.sources]
    return b_temps, b_mfps, b_vp


def _evaluate_batched_3d_rates(  # noqa: C901
    plan: FastCPUPlan,
    masses: NDArray[np.float64],
    population: NDArray[np.float64],
    gas_conc: NDArray[np.float64],
    temps: NDArray[np.float64],
    mfps: NDArray[np.float64],
    pure_vp: NDArray[np.float64],
    latent_heat: NDArray[np.float64] | None,
    thermal_k: NDArray[np.float64] | None,
    *,
    mixed_precision: bool,
) -> NDArray[np.float64]:
    """Evaluate per-particle mass rates [kg/s] with shape (B, N, V)."""
    bp0 = plan.boxes[0]
    rts = GAS_CONSTANT * temps  # (B,)
    inv_rts = 1.0 / rts  # (B,)
    total_vol = masses @ plan.inv_density  # (B, N)
    sigma = plan.surface_tension[bp0.targets][None, None, :]
    surf_rho = plan.surface_density[bp0.targets][None, None, :]

    if mixed_precision:
        tv32 = (total_vol * _MASS_SCALE_UP).astype(np.float32)
        r32 = np.maximum(
            np.cbrt(tv32 * np.float32(_INV_SPHERE)) * _RADIUS_SCALE_DOWN_F32,
            _MIN_RADIUS_F32,
        )
        inv_r32 = np.float32(1.0) / r32
        vkn32 = inv_r32[:, :, None] * mfps.astype(np.float32)[:, None, :]
        an32 = bp0.a_num.astype(np.float32)[None, None, :]
        al32 = bp0.a_lin.astype(np.float32)[None, None, :]
        tr32 = (an32 * (np.float32(1.0) + vkn32)) / (
            vkn32 * (vkn32 + al32) + an32
        )
        transport = (
            r32[:, :, None]
            * tr32
            * (_FOUR_PI * bp0.vol_diff).astype(np.float32)[None, None, :]
        ).astype(np.float64)
        kr32 = (
            2.0
            * sigma
            * bp0.vol_molar[None, None, :]
            * inv_rts[:, None, None]
            / surf_rho
        ).astype(np.float32) * inv_r32[:, :, None]
        if np.any(kr32 > _KELVIN_F32_LIMIT):
            kelvin = np.exp(np.minimum(kr32.astype(np.float64), _MAX_KELVIN))
        else:
            kelvin = np.exp(kr32).astype(np.float64)
    else:
        radius = np.maximum(
            np.cbrt(total_vol * _INV_SPHERE), MIN_PARTICLE_RADIUS_M
        )
        inv_r = 1.0 / radius
        vkn = inv_r[:, :, None] * mfps[:, None, :]
        tr = (bp0.a_num[None, None, :] * (1.0 + vkn)) / (
            vkn * (vkn + bp0.a_lin[None, None, :]) + bp0.a_num[None, None, :]
        )
        transport = (
            radius[:, :, None] * tr * (_FOUR_PI * bp0.vol_diff)[None, None, :]
        )
        kr = (
            2.0
            * sigma
            * bp0.vol_molar[None, None, :]
            * inv_rts[:, None, None]
            / surf_rho
        ) * inv_r[:, :, None]
        kelvin = np.exp(np.minimum(kr, _MAX_KELVIN))

    inv_ref = plan.activity_inv_ref
    if inv_ref is None:
        raise ValueError("batched CPU path requires activity_inv_ref")
    total_amt = masses @ inv_ref  # (B, N)
    inv_amt = np.zeros_like(total_amt)
    np.divide(1.0, total_amt, out=inv_amt, where=total_amt > 0.0)
    acts = (
        masses[:, :, bp0.targets] * inv_ref[bp0.targets][None, None, :]
    ) * inv_amt[:, :, None]
    if (
        plan.activity_kind == "kappa"
        and plan.kappa_inv_density is not None
        and plan.kappa_values is not None
    ):
        wi = plan.kappa_water_index
        water_lanes = np.flatnonzero(bp0.targets == wi)
        if water_lanes.size > 0:
            vols = masses * plan.kappa_inv_density[None, None, :]
            water_v = vols[:, :, wi]
            total_v = np.add.reduce(vols, axis=2)
            solute_v = total_v - water_v
            kappa_v = (vols @ plan.kappa_values) - (
                plan.kappa_values[wi] * water_v
            )
            water_act = np.zeros_like(water_v)
            has_w = water_v > 0.0
            water_act[has_w & (solute_v <= 0.0)] = 1.0
            mixed_w = has_w & (solute_v > 0.0)
            if np.any(mixed_w):
                water_act[mixed_w] = 1.0 / (
                    1.0 + kappa_v[mixed_w] / water_v[mixed_w]
                )
            acts[:, :, water_lanes] = water_act[:, :, None]
    equilibrium = acts * (pure_vp[:, None, :] * kelvin)
    partial_gas = _mapped_partial_pressure(gas_conc, bp0, temps[:, None])
    delta = partial_gas[:, None, :] - equilibrium
    if not np.all(np.isfinite(delta)):
        delta = np.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)
    if bp0.latent_heat is not None and (
        latent_heat is None or thermal_k is None
    ):
        raise ValueError(
            "batched latent-heat evaluation requires latent_heat and thermal_k"
        )
    if latent_heat is None or thermal_k is None:
        rates = (transport * delta) * (
            bp0.vol_molar[None, None, :] * inv_rts[:, None, None]
        )
    else:
        r_spec = GAS_CONSTANT / bp0.vol_molar
        inv_t = 1.0 / temps
        if bp0.heat_transition_factor is not None:
            equilibrium[population == 0.0] = 0.0
        diff_term = (
            bp0.vol_diff[None, None, :]
            * latent_heat[:, None, :]
            * equilibrium
            * (inv_t / thermal_k)[:, None, None]
        )
        corr_term = (latent_heat * inv_t[:, None] / r_spec[None, :] - 1.0)[
            :, None, :
        ]
        base = (temps[:, None] * r_spec[None, :])[:, None, :]
        if bp0.heat_transition_factor is not None:
            rates = _independent_heat_rate(
                (transport * delta) / base,
                diff_term * corr_term,
                base,
                tr32 if mixed_precision else tr,
                bp0.heat_transition_factor,
            )
        else:
            thermal_factor = diff_term * corr_term + base
            if np.any(thermal_factor <= 0.0):
                raise ValueError(
                    "Thermal resistance factor must be positive; check inputs."
                )
            rates = (transport * delta) / thermal_factor
    if np.any(population == 0.0):
        rates[population == 0.0] = 0.0
    return rates


def execute_mass_condensation_cpu(  # noqa: C901
    process: Any,
    aerosol: Aerosol,
    time_step: float,
    sub_steps: int = 1,
    *,
    context: Any = None,
    time: float = 0.0,
) -> Aerosol:
    """Execute fixed-step CPU condensation with hoisted validation."""
    from particula.box_process import validate_time
    from particula.execution import CPUExecutionContext

    validate_time(time)
    step = _cpu_batch.duration(time_step, sub_steps)
    validate_native_time_step(step)
    if not isinstance(aerosol, Aerosol):
        raise TypeError("MassCondensation requires a native Aerosol")
    writers = process._writer_fields(aerosol)
    _cpu_batch.validate(aerosol, writers)
    process._validate_batch(aerosol)
    n_boxes = aerosol.particles.n_boxes
    if context is not None:
        if not isinstance(context, CPUExecutionContext):
            raise TypeError("context must be CPUExecutionContext")
        context._begin(n_boxes)

    # Validate storage aliasing and physical strategy parameters upfront once.
    validate_native_step_storage(
        aerosol.particles,
        aerosol.gas,
        bool(process.condensation_strategy.update_gases),
    )
    plan = build_fast_cpu_plan(
        process.condensation_strategy, aerosol, fixed_step=True
    )
    if step == 0.0:
        return aerosol

    mixed = process.algorithm_mode == "mixed_precision"
    # Allocate reusable staging buffers once across all substeps while
    # preserving per-substep failure atomicity against caller storage.
    next_masses = aerosol.particles.masses.copy()
    next_gas = aerosol.gas.concentration.copy()
    residual = process._gas_roundoff
    carries = process._underflow_carry
    next_pop = (
        aerosol.particles.population.copy()
        if plan.is_resolved
        else aerosol.particles.population
    )
    next_charge = (
        aerosol.particles.charge.copy()
        if plan.is_resolved
        else aerosol.particles.charge
    )
    energies = np.empty(n_boxes, dtype=np.float64)
    all_pos_by_box = [
        bool(np.all(plan.boxes[b].weights > 0.0))
        and not (carries is not None and carries[b])
        for b in range(n_boxes)
    ]
    use_batched_3d = _can_batch_multibox_cpu(plan)
    if use_batched_3d:
        b_temps = np.array(
            [bp.temperature for bp in plan.boxes], dtype=np.float64
        )
        b_mfps = np.array(
            [bp.vapor_paths for bp in plan.boxes], dtype=np.float64
        )
        b_pure_vp = np.stack([bp.pure_vp for bp in plan.boxes], axis=0)
        b_vols = np.array([bp.volume for bp in plan.boxes], dtype=np.float64)
        b_weights_fixed = np.stack([bp.weights for bp in plan.boxes], axis=0)
        # _can_batch_multibox_cpu checks that all boxes agree on heat use.
        if plan.boxes[0].latent_heat is not None:
            heat_by_box = cast(
                list[NDArray[np.float64]], [bp.latent_heat for bp in plan.boxes]
            )
            b_heat = np.stack(heat_by_box, axis=0)
        else:
            b_heat = None
        b_tk = (
            np.array(
                [bp.thermal_conductivity for bp in plan.boxes],
                dtype=np.float64,
            )
            if b_heat is not None
            else None
        )

    for substep in range(sub_steps):
        if substep > 0:
            np.copyto(next_masses, aerosol.particles.masses)
            if plan.update_gases:
                np.copyto(next_gas, aerosol.gas.concentration)
                # Evaporation can leave finite gas with overflowing pressure.
                _validate_ambient_pressures(
                    next_gas,
                    aerosol.gas.molar_mass,
                    aerosol.environment.temperature,
                )
            if plan.is_resolved:
                np.copyto(next_pop, aerosol.particles.population)
                np.copyto(next_charge, aerosol.particles.charge)

        record_fast(plan, next_masses, next_pop)
        if use_batched_3d:
            bp0 = plan.boxes[0]
            rates_3d = _evaluate_batched_3d_rates(
                plan,
                next_masses,
                next_pop,
                next_gas,
                b_temps,
                b_mfps,
                b_pure_vp,
                b_heat,
                b_tk,
                mixed_precision=mixed,
            )
            try:
                with np.errstate(over="raise", invalid="raise"):
                    props_3d = rates_3d * step
            except FloatingPointError as error:
                raise ValueError(
                    "native condensation proposal must remain finite"
                ) from error
            if not np.all(np.isfinite(props_3d)):
                raise ValueError(
                    "native condensation proposal must remain finite"
                )
            w_all = (
                next_pop / b_vols[:, None]
                if plan.is_resolved
                else b_weights_fixed
            )
            # Fast vectorized pure-growth path across all (box, lane) pairs
            # when every particle has positive weight and nonnegative proposal.
            # Nonfinite reductions fall through to checked per-lane accounting.
            if all(all_pos_by_box) and float(np.min(props_3d)) >= 0.0:
                with np.errstate(over="ignore", invalid="ignore"):
                    demands = np.einsum("bnv,bn->bv", props_3d, w_all)
                gas_avail = next_gas[:, bp0.sources]
                limit = gas_limit(
                    gas_avail, residual, (slice(None), bp0.sources)
                )
                if np.all(np.isfinite(demands)) and np.all(demands <= limit):
                    old_sub = next_masses[:, :, bp0.targets]
                    updated_sub = old_sub + props_3d
                    with np.errstate(over="ignore", invalid="ignore"):
                        transferred = np.einsum(
                            "bnv,bn->bv", updated_sub - old_sub, w_all
                        )
                    if (
                        np.all(np.isfinite(updated_sub))
                        and np.all(np.isfinite(transferred))
                        and np.all(transferred <= limit)
                    ):
                        if b_heat is not None:
                            energies[:] = (
                                np.sum(transferred * b_heat, axis=1) * b_vols
                            )
                            if not np.all(np.isfinite(energies)):
                                raise ValueError(
                                    "native latent heat energy must be finite"
                                )
                        else:
                            energies.fill(0.0)
                        next_masses[:, :, bp0.targets] = updated_sub
                        if plan.update_gases:
                            next_gas[:, bp0.sources] = debit_gas(
                                gas_avail,
                                transferred,
                                residual,
                                (slice(None), bp0.sources),
                            )
                        np.copyto(aerosol.particles.masses, next_masses)
                        if plan.update_gases:
                            np.copyto(aerosol.gas.concentration, next_gas)
                        if plan.is_latent_strategy:
                            process._record_latent_heat(energies.copy())
                            strat_obj = process.condensation_strategy
                            strat_obj.last_latent_heat_energy = (
                                float(energies[0]) if n_boxes == 1 else None
                            )
                        continue

            for box in range(n_boxes):
                m_box = next_masses[box]
                g_box = next_gas[box]
                p_box = next_pop[box]
                weights = w_all[box]
                box_evap = False
                energy_box = 0.0
                all_pos = all_pos_by_box[box]
                carry = None if carries is None else carries[box]
                underflow = not all_pos and (
                    bool(carry) or np.any((p_box > 0) & (weights == 0))
                )
                for lane in range(bp0.targets.size):
                    s_idx = int(bp0.sources[lane])
                    t_idx = int(bp0.targets[lane])
                    old_col = m_box[:, t_idx]
                    new_col, transferred, lane_evap = _finalize_species_fast(
                        old_col,
                        weights,
                        props_3d[box, :, lane],
                        gas_limit(float(g_box[s_idx]), residual, (box, s_idx)),
                        all_positive_weights=all_pos,
                    )
                    if lane_evap:
                        box_evap = True
                    if b_heat is not None and not underflow:
                        energy_box += (
                            transferred
                            * float(b_vols[box])
                            * float(b_heat[box, lane])
                        )
                    m_box[:, t_idx] = new_col
                    if plan.update_gases:
                        g_box[s_idx] = debit_gas(
                            float(g_box[s_idx]),
                            transferred,
                            residual,
                            (box, s_idx),
                        )
                if underflow:
                    transfer = UnderflowTransfer(
                        aerosol.particles,
                        box,
                        weights,
                        bp0.targets,
                        aerosol.gas.concentration[box, bp0.sources]
                        if plan.update_gases
                        else None,
                        carry,
                    )
                    energy_box = transfer.check(
                        m_box,
                        g_box[bp0.sources],
                        None if b_heat is None else b_heat[box],
                    )
                if b_heat is not None and not math.isfinite(energy_box):
                    raise ValueError(
                        "native latent heat energy must remain finite"
                    )
                energies[box] = energy_box
                if plan.is_resolved and box_evap:
                    empty = np.all(m_box == 0.0, axis=1) & (p_box > 0.0)
                    if np.any(empty):
                        next_pop[box, empty] = 0.0
                        next_charge[box, empty] = 0.0
                        all_pos_by_box[box] = False
        else:
            for box in range(n_boxes):
                bp = plan.boxes[box]
                m_box = next_masses[box]
                g_box = next_gas[box]
                p_box = next_pop[box]
                weights = p_box / bp.volume if plan.is_resolved else bp.weights
                rates = evaluate_fast_box_rates(
                    plan,
                    box,
                    m_box,
                    p_box,
                    g_box,
                    mixed_precision=mixed,
                )
                try:
                    with np.errstate(over="raise", invalid="raise"):
                        proposals = rates * step
                except FloatingPointError as error:
                    raise ValueError(
                        "native condensation proposal must remain finite"
                    ) from error
                if not np.all(np.isfinite(proposals)):
                    raise ValueError(
                        "native condensation proposal must remain finite"
                    )
                energy_box = 0.0
                box_evap = False
                all_pos = all_pos_by_box[box]
                # Fast vectorized pure-growth update across all volatile lanes
                # (avoids per-lane copies & repeated dots for 4-16+ species).
                # As above, retry nonfinite reductions per lane.
                if (
                    all_pos
                    and bp.targets.size > 1
                    and proposals.size > 0
                    and float(np.min(proposals)) >= 0.0
                ):
                    with np.errstate(over="ignore", invalid="ignore"):
                        demands = weights @ proposals
                    gas_avail = g_box[bp.sources]
                    limit = gas_limit(gas_avail, residual, (box, bp.sources))
                    if np.all(np.isfinite(demands)) and np.all(
                        demands <= limit
                    ):
                        full_contiguous = bp.targets.size == m_box.shape[
                            1
                        ] and np.array_equal(
                            bp.targets, np.arange(m_box.shape[1])
                        )
                        old_sub = (
                            m_box if full_contiguous else m_box[:, bp.targets]
                        )
                        updated_sub = old_sub + proposals
                        with np.errstate(over="ignore", invalid="ignore"):
                            transferred = weights @ (updated_sub - old_sub)
                        if (
                            np.all(np.isfinite(updated_sub))
                            and np.all(np.isfinite(transferred))
                            and np.all(transferred <= limit)
                        ):
                            if bp.latent_heat is not None:
                                energy_box = float(
                                    np.dot(transferred, bp.latent_heat)
                                    * bp.volume
                                )
                                if not math.isfinite(energy_box):
                                    raise ValueError(
                                        "latent heat energy must be finite"
                                    )
                            if full_contiguous:
                                np.copyto(m_box, updated_sub)
                            else:
                                m_box[:, bp.targets] = updated_sub
                            if plan.update_gases:
                                g_box[bp.sources] = debit_gas(
                                    gas_avail,
                                    transferred,
                                    residual,
                                    (box, bp.sources),
                                )
                            energies[box] = energy_box
                            continue

                carry = None if carries is None else carries[box]
                underflow = not all_pos and (
                    bool(carry) or np.any((p_box > 0) & (weights == 0))
                )
                for lane in range(bp.targets.size):
                    s_idx = int(bp.sources[lane])
                    t_idx = int(bp.targets[lane])
                    old_col = m_box[:, t_idx]
                    new_col, transferred, lane_evap = _finalize_species_fast(
                        old_col,
                        weights,
                        proposals[:, lane],
                        gas_limit(float(g_box[s_idx]), residual, (box, s_idx)),
                        all_positive_weights=all_pos,
                    )
                    if lane_evap:
                        box_evap = True
                    if bp.latent_heat is not None and not underflow:
                        energy_box += (
                            transferred
                            * bp.volume
                            * float(bp.latent_heat[lane])
                        )
                    m_box[:, t_idx] = new_col
                    if plan.update_gases:
                        g_box[s_idx] = debit_gas(
                            float(g_box[s_idx]),
                            transferred,
                            residual,
                            (box, s_idx),
                        )
                if underflow:
                    transfer = UnderflowTransfer(
                        aerosol.particles,
                        box,
                        weights,
                        bp.targets,
                        aerosol.gas.concentration[box, bp.sources]
                        if plan.update_gases
                        else None,
                        carry,
                    )
                    energy_box = transfer.check(
                        m_box,
                        g_box[bp.sources],
                        bp.latent_heat,
                    )
                if bp.latent_heat is not None and not math.isfinite(energy_box):
                    raise ValueError(
                        "native latent heat energy must remain finite"
                    )
                energies[box] = energy_box
                if plan.is_resolved and box_evap:
                    empty = np.all(m_box == 0.0, axis=1) & (p_box > 0.0)
                    if np.any(empty):
                        next_pop[box, empty] = 0.0
                        next_charge[box, empty] = 0.0
                        all_pos_by_box[box] = False

        if not plan.is_resolved:
            validate_bin_mass(next_masses, next_pop)
        if aerosol.particles.distribution_type == "continuous_pdf":
            for box in range(n_boxes):
                move_empty_pdf_pivots(aerosol.particles, next_masses[box], box)

        # Atomic publication for this substep.
        np.copyto(aerosol.particles.masses, next_masses)
        if plan.update_gases:
            np.copyto(aerosol.gas.concentration, next_gas)
        if plan.is_resolved:
            np.copyto(aerosol.particles.population, next_pop)
            np.copyto(aerosol.particles.charge, next_charge)
        if plan.is_latent_strategy:
            process._record_latent_heat(energies.copy())
            process.condensation_strategy.last_latent_heat_energy = (
                float(energies[0]) if n_boxes == 1 else None
            )

    return aerosol


_RATE_BINDINGS = {
    name: globals()[name]
    for name in (
        "rate_mass_condensation_cpu",
        "execute_mass_condensation_cpu",
        "execute_staggered_box_cpu",
        "UnderflowTransfer",
        "move_empty_pdf_pivots",
        "_finalize_species_fast",
        "debit_gas",
        "gas_limit",
        "_independent_heat_rate",
        "evaluate_fast_box_rates",
        "_evaluate_batched_3d_rates",
        "_evaluate_box_rates_blocked",
        "_compute_frozen_transport_and_equilibrium",
        "_compute_activities",
        "_compute_surface_tension",
        "_vapor_path",
        "_batched_vapor_paths",
        "_mapped_partial_pressure",
        "_validate_ambient_pressures",
        "get_partial_pressure",
        "get_thermal_conductivity",
        "_native_gas_pressures",
        "_native_pure_pressures",
        "build_fast_cpu_plan",
    )
}
