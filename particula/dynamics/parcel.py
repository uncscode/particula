"""Closed, warm-cloud parcel with one soluble, size-resolved aerosol mode.

Mixing ratios use kg per kg dry air. Hydrostatic balance includes suspended
liquid loading. The dilute first law uses constant dry-air heat capacity and
latent heat, and neglects condensate volume, dry aerosol loading, sensible
heat of water, fallout and entrainment. Diffusion and thermal resistances act
in series with unit ventilation. Growth defaults to continuum transport.
Single-water CPU Radau can include interfacial resistances for vapor and
heat independently. See Rothenberg & Wang
(2016), doi:10.1175/JAS-D-15-0223.1, and Petters & Kreidenweis (2007),
doi:10.5194/acp-7-1961-2007. The concrete runner operates on parcel counts
and physical volume. Its binned number densities are counts divided by volume.
"""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from particula._citation_guard import seen_marks, unqualified
from particula.aerosol import Aerosol
from particula.dynamics import _parcel_citations as evidence
from particula.dynamics.multivapor_parcel import (
    MultiVaporParcelInitialState,
    MultiVaporParcelTrajectory,
    cpu_multivapor_reference,
)
from particula.flow.kinematic.parcel_wind import CirrusWave, TabulatedUpdraft
from particula.gas.environment_data import EnvironmentData
from particula.gas.gas_data import GasData
from particula.gas.properties.thermal_conductivity import (
    _unobserved_conductivity as get_thermal_conductivity,
)
from particula.particles.particle_data import ParticleData
from particula.util.constants import (
    GAS_CONSTANT,
    MOLECULAR_WEIGHT_AIR,
    STANDARD_GRAVITY,
)

RD = GAS_CONSTANT / MOLECULAR_WEIGHT_AIR  # J/(kg dry air K)
RV = GAS_CONSTANT / 0.01801528  # J/(kg water vapor K)
CP = 1005.0  # J/(kg dry air K)
LATENT = 2.5e6  # J/kg
RHO_W = 1000.0  # kg/m³
SIGMA = 0.072  # N/m
WATER_FACTOR = 4 * np.pi / 3 * RHO_W
_REFERENCE_RTOL = 2e-10
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ParcelInitialState:
    """Initial physical state before equilibration at subsaturated humidity.

    Attributes:
        dry_radius: Positive dry radius of each class (m).
        number: Nonnegative represented particle count per class in the parcel.
        kappa: Positive dimensionless hygroscopicity shared by the classes.
        pressure: Initial pressure (Pa).
        temperature: Initial temperature (K).
        vapor: Initial vapor mixing ratio (kg/kg dry air).
        dry_air_mass: Fixed dry air inventory (kg).
        height: Initial altitude (m).
    """

    dry_radius: FloatArray
    number: FloatArray
    kappa: float
    pressure: float
    temperature: float
    vapor: float
    dry_air_mass: float = 1.0
    height: float = 0.0


@dataclass(frozen=True)
class _ParcelAdaptiveControls:
    """Shared local error tolerance and adaptive trial limits."""

    rtol: float = 1e-5
    min_step: float = 1e-9
    max_trials: int = 100_000

    def __post_init__(self):
        """Reject invalid controller settings before device allocation."""
        if not np.isfinite(self.rtol) or not 0 < self.rtol < 1:
            raise ValueError("parcel rtol must be between zero and one")
        if not np.isfinite(self.min_step) or self.min_step <= 0:
            raise ValueError("parcel min_step must be positive and finite")
        if (
            isinstance(self.max_trials, (bool, np.bool_))
            or not isinstance(self.max_trials, (int, np.integer))
            or self.max_trials < 1
        ):
            raise ValueError("parcel max_trials must be a positive integer")


@dataclass(frozen=True)
class ParcelRK23(_ParcelAdaptiveControls):
    """Adaptive Warp controls for the embedded Bogacki–Shampine 3(2) pair.

    rtol controls pressure, each class's liquid volume, vapor and temperature.
    The relative scales include floors of 1e-8 in normalized pressure and
    liquid/dry class volume, and 1e-12 kg/kg dry air for vapor.
    min_step is the smallest permitted retry in seconds. max_trials bounds
    all evaluated trials, including unused speculative Warp trials. A linearized
    droplet relaxation limit also protects sensitivities near equilibrium.
    """


@dataclass(frozen=True)
class ParcelROS3(_ParcelAdaptiveControls):
    """Adaptive third-order Rosenbrock solver with a second-order estimator.

    Uses the coupled parcel Jacobian and explicit time derivative at each
    trial. rtol, min_step (s) and max_trials use the ParcelRK23 scales.
    """


@dataclass(frozen=True)
class ParcelStepStatistics:
    """Controller counts and smallest/largest accepted timestep (s).

    evaluated_trials includes speculative candidates discarded after the
    controller changes step size. rejected_steps counts controller rejections.
    """

    accepted_steps: int
    rejected_steps: int
    minimum_step: float
    maximum_step: float
    evaluated_trials: int


@dataclass(frozen=True)
class ParcelTrajectory:
    """Float64 samples, including the initial state, on the requested cadence.

    time (s), height (m), pressure (Pa), temperature (K), volume (m³),
    vapor and liquid (kg/kg dry air), and supersaturation (fraction above
    saturation) each have one entry per time. wet_radius (m) has axes time
    and class. updraft_gradient is the terminal liquid mixing ratio derivative
    per m/s at fixed elapsed time, or None when unrequested. statistics
    contains work counts and step extrema for adaptive Warp execution.
    """

    time: FloatArray
    height: FloatArray
    pressure: FloatArray
    temperature: FloatArray
    volume: FloatArray
    vapor: FloatArray
    liquid: FloatArray
    supersaturation: FloatArray
    wet_radius: FloatArray
    updraft_gradient: float | None
    initial: ParcelInitialState
    statistics: ParcelStepStatistics | None = None

    def aerosol_at(self, sample: int, *, dry_density: float) -> Aerosol:
        """Return an independent native one-box snapshot at a time index.

        The discrete particle lanes are dry material and water, respectively.
        Supply dry material density (kg/m³) to convert the fixed dry volumes
        to mass. Gas holds water vapor in kg/m³. The native box retains its
        physical parcel volume and bin counts.
        """
        if not np.isfinite(dry_density) or dry_density <= 0:
            raise ValueError("dry_density must be finite and positive")
        dry = self.initial.dry_radius
        wet = self.wet_radius[sample]
        volume = self.volume[sample]
        dry_mass = (4 * np.pi / 3 * dry_density) * dry**3
        water_mass = WATER_FACTOR * (wet - dry) * (wet**2 + wet * dry + dry**2)
        particles = ParticleData(
            masses=np.column_stack((dry_mass, water_mass))[None, :, :],
            population=self.initial.number[None, :].copy(),
            charge=np.zeros((1, len(dry))),
            density=np.array([dry_density, RHO_W]),
            volume=np.array([volume]),
            distribution_type="discrete",
        )
        gas = GasData(
            name=["water"],
            molar_mass=np.array([GAS_CONSTANT / RV]),
            concentration=np.array(
                [[self.vapor[sample] * self.initial.dry_air_mass / volume]]
            ),
            partitioning=np.array([True]),
        )
        environment = EnvironmentData(
            [self.temperature[sample]],
            [self.pressure[sample]],
            [[self.supersaturation[sample] + 1]],
        )
        return Aerosol(particles=particles, gas=gas, environment=environment)


def _saturation_pressure(temperature):
    """Liquid-water saturation pressure (Pa), constant-L Clausius-Clapeyron."""
    return 611.2 * np.exp(LATENT / RV * (1 / 273.15 - 1 / temperature))


def _equilibrium_factors(
    radius,
    dry_radius,
    temperature,
    kappa,
    *,
    water_r3: FloatArray | None = None,
):
    """Use carried liquid volume divided by 4π/3 (m³) when available."""
    water_volume = water_r3
    if water_volume is None:
        water_volume = (radius - dry_radius) * (
            radius**2 + radius * dry_radius + dry_radius**2
        )
    activity = water_volume / (water_volume + kappa * dry_radius**3)
    kelvin = np.exp(2 * SIGMA / (RV * RHO_W * temperature * radius))
    return activity, kelvin


def _equilibrium(radius, dry_radius, temperature, kappa, *, water_r3=None):
    """Evaluate the full κ-Köhler equilibrium saturation ratio."""
    activity, kelvin = _equilibrium_factors(
        radius, dry_radius, temperature, kappa, water_r3=water_r3
    )
    return activity * kelvin


def _initial_radii(initial, *, observe=False):
    dry = np.asarray(initial.dry_radius, dtype=np.float64)
    number = np.asarray(initial.number, dtype=np.float64)
    if dry.ndim != 1 or dry.shape != number.shape or not dry.size:
        raise ValueError(
            "dry_radius and number need matching nonempty 1-D classes"
        )
    if not np.isfinite(dry).all() or np.any(dry <= 0):
        raise ValueError("dry radii must be finite and positive")
    if not np.isfinite(number).all() or np.any(number < 0):
        raise ValueError("represented counts must be finite and nonnegative")
    for value in (
        initial.pressure,
        initial.temperature,
        initial.dry_air_mass,
        initial.kappa,
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(
                "require positive finite pressure, T, dry mass and kappa"
            )
    if (
        not np.isfinite(initial.height)
        or not np.isfinite(initial.vapor)
        or initial.vapor < 0
    ):
        raise ValueError("invalid initial height or vapor inventory")
    q = initial.vapor
    rh = (
        initial.pressure
        * q
        / (RD / RV + q)
        / _saturation_pressure(initial.temperature)
    )
    if not 0 <= rh < 1:
        raise ValueError("initial vapor must be subsaturated")
    if rh == 0:
        return dry.copy()
    # Omitting the Kelvin factor gives an upper bound on the equilibrium root.
    upper = np.cbrt(1 + initial.kappa * rh / (1 - rh))
    wet = np.array(
        [
            rd
            * brentq(
                lambda ratio, rd=rd: _equilibrium(
                    ratio * rd, rd, initial.temperature, initial.kappa
                )
                - rh,
                1.0,
                max(upper, 1 + np.finfo(float).eps),
                xtol=1e-14,
            )
            for rd in dry
        ]
    )
    if observe:
        _record_initial()
    return wet


@dataclass(frozen=True)
class _WaterGrowth:
    """Raw class rates (m²/s) and the factors used to compute them."""

    dr2: FloatArray
    equilibrium: FloatArray  # dimensionless saturation ratio per class
    diffusion: float | FloatArray  # m²/s
    resistance: float | FloatArray  # s/m²
    conductivity: float | FloatArray  # W/(m K)
    activity: FloatArray
    kelvin: FloatArray


def _water_transport(
    radius,
    temperature,
    pressure,
    saturation,
    mass_accommodation,
    thermal_accommodation,
):
    """Return vapor diffusivity, heat conductivity and resistance (s/m²)."""
    diffusion = 2.11e-5 * (temperature / 273.15) ** 1.94 * (101325 / pressure)
    conductivity = get_thermal_conductivity(temperature)
    if mass_accommodation is not None:
        length = diffusion * np.sqrt(2 * np.pi / (RV * temperature))
        diffusion = diffusion / (1 + length / (mass_accommodation * radius))
    if thermal_accommodation is not None:
        # Dilute air density, consistent with the dry-air heat capacity.
        density = pressure / (RD * temperature)
        length = (
            conductivity
            / (density * CP)
            * np.sqrt(2 * np.pi / (RD * temperature))
        )
        conductivity = conductivity / (
            1 + length / (thermal_accommodation * radius)
        )
    resistance = RHO_W * (
        RV * temperature / (diffusion * saturation)
        + LATENT
        / (conductivity * temperature)
        * (LATENT / (RV * temperature) - 1)
    )
    return diffusion, conductivity, resistance


def _water_growth(
    radius: FloatArray,
    dry: FloatArray,
    kappa: float,
    temperature: float | FloatArray,
    pressure: float | FloatArray,
    rh: float | FloatArray,
    saturation: float | FloatArray,
    *,
    water_r3: FloatArray | None = None,
    mass_accommodation: float | None = None,
    thermal_accommodation: float | None = None,
) -> _WaterGrowth:
    """Evaluate squared-radius growth before phase switching or scaling.

    Wet and dry radii (m) share a class axis and a dimensionless κ. Air
    temperature (K), pressure (Pa), relative humidity RH and saturation vapor
    pressure (Pa) may be scalar or aligned by class. Positive means growth.
    Optional per-class water_r3 (liquid volume divided by 4π/3, m³) preserves
    thin films when the wet radius rounds to the dry radius.
    """
    transport = (
        radius,
        temperature,
        pressure,
        saturation,
        mass_accommodation,
        thermal_accommodation,
    )
    if mass_accommodation is None and thermal_accommodation is None:
        diffusion, conductivity, resistance = _water_transport(*transport)
    else:
        # An infinite resistance would silently disable phase exchange.
        try:
            with np.errstate(over="raise", divide="raise"):
                diffusion, conductivity, resistance = _water_transport(
                    *transport
                )
        except FloatingPointError as error:
            raise ValueError(
                "accommodation gives unrepresentable transport resistance"
            ) from error
    activity, kelvin = _equilibrium_factors(
        radius, dry, temperature, kappa, water_r3=water_r3
    )
    equilibrium = activity * kelvin
    dr2 = 2 * (rh - equilibrium) / resistance
    return _WaterGrowth(
        dr2, equilibrium, diffusion, resistance, conductivity, activity, kelvin
    )


_GROWTH = _water_growth
_TRANSPORT = _water_transport
_CONDUCTIVITY = get_thermal_conductivity
_FACTORS = _equilibrium_factors
_EQUILIBRIUM = _equilibrium
_INITIAL = _initial_radii
_ROOT = brentq
_SATURATION = _saturation_pressure


def _record_initial():
    if (
        seen_marks() is not None
        and _saturation_pressure is _SATURATION
        and _initial_radii is _INITIAL
        and _equilibrium is _EQUILIBRIUM
        and _equilibrium_factors is _FACTORS
        and brentq is _ROOT
    ):
        evidence.record("parcel.equilibrium")


@evidence.accepted("solve_ivp", "_saturation_pressure")
def _cpu_reference(
    initial,
    wet,
    time,
    updraft,
    phase_exchange,
    *,
    heating_rate=0.0,
    rtol=_REFERENCE_RTOL,
    mass_accommodation=None,
    thermal_accommodation=None,
):
    """Integrate pressure, temperature, vapor and squared radii."""
    dry = np.asarray(initial.dry_radius)
    # Keep the same crossover between absolute and relative error per field.
    atol = np.r_[1e-7, 1e-10, 1e-15, np.full(wet.size, 1e-13)]
    atol *= rtol / _REFERENCE_RTOL
    weights = WATER_FACTOR * np.asarray(initial.number) / initial.dry_air_mass
    ql_initial = weights @ (wet**3 - dry**3)
    loading = 1 + initial.vapor + ql_initial
    wet_squared = wet**2

    @unqualified
    def tendency(now, state):
        pressure, temperature, qv = state[:3]
        # Normalize squared radii to their initial values for the stiff solver.
        radius = wet * np.sqrt(state[3:])
        if phase_exchange:
            saturation = _saturation_pressure(temperature)
            rh = pressure * qv / (RD / RV + qv) / saturation
            dr2 = _water_growth(
                radius,
                dry,
                initial.kappa,
                temperature,
                pressure,
                rh,
                saturation,
                mass_accommodation=mass_accommodation,
                thermal_accommodation=thermal_accommodation,
            ).dr2
        else:
            dr2 = np.zeros_like(radius)
        dliquid = weights @ (1.5 * radius * dr2)
        specific_volume = (RD + qv * RV) * temperature / pressure
        speed = updraft.velocity(now) if history else updraft
        dp = -loading * STANDARD_GRAVITY * speed / specific_volume
        dtemp = (specific_volume * dp + LATENT * dliquid + heat) / CP
        # Radau can retain earlier evaluations. Return fresh storage each time.
        return np.concatenate(([dp, dtemp, -dliquid], dr2 / wet_squared))

    y0 = np.r_[
        initial.pressure, initial.temperature, initial.vapor, np.ones_like(wet)
    ]
    history = isinstance(updraft, (TabulatedUpdraft, CirrusWave))
    ends = (
        np.r_[updraft.breakpoints(time[-1]), time[-1]] if history else time[-1:]
    )
    # Restart only at rate changes. A Radau step ending at a jump must
    # use the old rate through its final stage, even at the endpoint.
    heating_rate = np.broadcast_to(heating_rate, (len(time) - 1,))
    changes = time[1:-1][heating_rate[1:] != heating_rate[:-1]]
    ends = np.union1d(ends, changes)
    samples = np.empty((len(y0), len(time)))
    samples[:, 0] = y0
    start = 0.0
    first = 1
    for end in ends:
        heat = heating_rate[first - 1]
        stop = np.searchsorted(time, end, side="right")
        selected = slice(first, stop)
        # Always carry the solved state at the forcing knot to the next
        # segment, including knots between requested trajectory samples.
        evaluation = np.union1d(time[selected], [end])
        sol = solve_ivp(
            tendency,
            (start, end),
            y0,
            t_eval=evaluation,
            method="Radau",
            rtol=rtol,
            atol=atol,
        )
        if not sol.success:
            raise ValueError(f"parcel integration failed: {sol.message}")
        samples[:, selected] = sol.y[:, : stop - first]
        y0 = sol.y[:, -1]
        start = end
        first = stop
    p, temp, qv = samples[:3]
    radius = wet * np.sqrt(samples[3:].T)
    liquid = (radius**3 - dry**3) @ weights
    volume = initial.dry_air_mass * (RD + qv * RV) * temp / p
    supersaturation = p * qv / (RD / RV + qv) / _saturation_pressure(temp) - 1
    result = ParcelTrajectory(
        time,
        initial.height
        + (updraft.displacement(time) if history else updraft * time),
        p,
        temp,
        volume,
        qv,
        liquid,
        supersaturation,
        radius,
        None,
        initial,
    )
    evidence.water(
        phase_exchange,
        mass_accommodation,
        thermal_accommodation,
        native_growth=(
            _water_growth is _GROWTH
            and _water_transport is _TRANSPORT
            and get_thermal_conductivity is _CONDUCTIVITY
            and _equilibrium_factors is _FACTORS
        ),
    )
    return result


def _parcel_output_times(steps, timestep, updraft):
    """Validate common parcel forcing and construct the output time grid."""
    if (
        isinstance(steps, (bool, np.bool_))
        or not isinstance(steps, (int, np.integer))
        or steps < 1
    ):
        raise ValueError("steps must be a positive integer")
    if (
        not np.isfinite(timestep)
        or timestep <= 0
        or (
            not isinstance(updraft, (TabulatedUpdraft, CirrusWave))
            and not np.isfinite(updraft)
        )
    ):
        raise ValueError(
            "require a positive finite timestep and finite updraft"
        )
    return np.arange(steps + 1, dtype=np.float64) * timestep


def _run_multivapor(
    initial, time, updraft, device, adaptive, phase_exchange, gradient
):
    """Dispatch the explicit wet-state parcel after validating its controls."""
    if gradient:
        raise ValueError("multi-vapor parcel sensitivities are unsupported")
    if device == "cpu":
        if adaptive is not None:
            raise ValueError("multi-vapor CPU uses the SciPy Radau reference")
        return cpu_multivapor_reference(initial, time, updraft, phase_exchange)
    if device == "cuda" or device.startswith("cuda:"):
        if not isinstance(adaptive, (ParcelRK23, ParcelROS3)):
            raise ValueError(
                "multi-vapor CUDA requires ParcelRK23 or ParcelROS3"
            )
        from particula.execution.multivapor_parcel import (
            run_multivapor_cuda,
        )

        return run_multivapor_cuda(
            initial, time, updraft, phase_exchange, device, adaptive
        )
    raise ValueError("multi-vapor parcel requires CPU or an NVIDIA CUDA device")


def _check_history(updraft, stop, initial, adaptive, gradient):
    """Validate coverage and the available forward integrations."""
    if isinstance(updraft, (TabulatedUpdraft, CirrusWave)):
        updraft.displacement(stop)  # Validate coverage before allocation.
        if (
            isinstance(initial, MultiVaporParcelInitialState)
            or adaptive is not None
            or gradient
        ):
            raise ValueError(
                "wind histories require forward single-water integration"
            )


def _radau_rtol(initial, device, cpu_rtol):
    """Limit relaxation to the single-water reference before dispatch."""
    if cpu_rtol is None:
        return _REFERENCE_RTOL
    if device != "cpu" or not isinstance(initial, ParcelInitialState):
        raise ValueError("cpu_rtol requires a single-water CPU parcel")
    if not isinstance(cpu_rtol, (float, np.floating)) or not (
        _REFERENCE_RTOL <= float(cpu_rtol) <= 1e-7
    ):
        raise ValueError("cpu_rtol must be a scalar in [2e-10, 1e-7]")
    return float(cpu_rtol)


def _parcel_heating_rate(heating_rate, steps, initial, device):
    """Validate signed dry-air-specific power before dispatch."""
    rates = np.asarray(heating_rate)
    if rates.dtype.kind not in "iuf" or rates.shape not in ((), (steps,)):
        raise ValueError(
            "heating_rate needs a real scalar or one rate per step"
        )
    with np.errstate(over="ignore", under="ignore"):
        values = rates.astype(np.float64)
    if not np.isfinite(values).all() or np.any((rates != 0) & (values == 0)):
        raise ValueError("heating_rate must be finite and in float64 range")
    if np.any(rates) and (
        device != "cpu" or not isinstance(initial, ParcelInitialState)
    ):
        raise ValueError(
            "nonzero heating_rate requires a single-water CPU parcel"
        )
    return values


def _accommodation(value, name):
    """Require one dimensionless coefficient representable in float64."""
    if value is None:
        return None
    if (
        not np.isscalar(value)
        or np.asarray(value).dtype.kind not in "iuf"
        or not 0 < value <= 1
        or float(value) == 0
    ):
        raise ValueError(f"{name} must be a real scalar in (0, 1]")
    return float(value)


@evidence.accepted()
def run_parcel(
    initial: ParcelInitialState | MultiVaporParcelInitialState,
    *,
    updraft: float | TabulatedUpdraft | CirrusWave,
    timestep: float,
    steps: int,
    device: str = "cpu",
    gradient: bool = False,
    phase_exchange: bool = True,
    adaptive: ParcelRK23 | ParcelROS3 | None = None,
    cpu_rtol: float | None = None,
    heating_rate: float | FloatArray = 0.0,
    mass_accommodation: float | None = None,
    thermal_accommodation: float | None = None,
) -> ParcelTrajectory | MultiVaporParcelTrajectory:
    """Advance a parcel under prescribed vertical velocity and external heat.

    The default high-accuracy CPU Radau reference can take many internal
    steps on slow lifts with many particles per kilogram of dry air. For
    single-water parcels with a constant updraft, try device="warp:cpu",
    adaptive=ParcelROS3().
    Wind histories support CPU Radau and forward fixed-step Warp only.

    Single-water CPU Radau optionally uses the zero-jump-length corrections
    in the pyrcel model (Rothenberg & Wang, 2016, doi:10.1175/JAS-D-15-0223.1).
    See https://pyrcel.readthedocs.io/en/latest/user_guide/sci_descr/.
    For wet radius r (m), temperature T (K) and pressure p (Pa), replace
    vapor diffusivity D (m²/s) and air conductivity K (W/(m K)) by
    D / (1 + D sqrt(2π/(Rv T)) / (αm r)) and
    K / (1 + K sqrt(2π/(Rd T)) / (αt r ρ cp)), respectively.
    Use dilute air density ρ = p/(Rd T) (kg/m³), vapor and dry-air gas
    constants Rv and Rd, and dry-air heat capacity cp (all J/(kg K)).
    Each None keeps its bulk coefficient. A value of 1 still adds resistance.

    Args:
        initial: A subsaturated κ parcel or explicit multi-vapor wet classes.
            Multi-vapor input specifies each initial material and gas inventory.
        updraft: Constant vertical velocity (m/s, positive upward), or a
            time-dependent wind for the single-water-species parcel. Histories
            cover all output times and support CPU Radau and fixed-step Warp.
            Each forcing knot splits a step; reported times retain their
            requested spacing.
        timestep: Output spacing (s). Also the fixed Warp step by default.
        steps: Positive number of intervals.
        device: 'cpu' selects the independent SciPy Radau reference.
            'warp:cpu' or a CUDA device selects Warp execution.
        gradient: Use Warp reverse mode for terminal liquid versus updraft.
        phase_exchange: Enable signed condensation and latent feedback.
            A passive run retains the initial equilibrium water on each class.
        adaptive: Optional Warp RK23 or ROS3 controls. Internal steps end at
            the requested output times. The gradient follows the accepted
            discrete schedule.
        cpu_rtol: Relative local error tolerance for single-water CPU Radau,
            including wind histories. None retains 2e-10. The value after
            conversion to float64 must lie in [2e-10, 1e-7]. Component
            absolute tolerances scale in proportion to this value.
            Check the trajectory and water budget against the default.
        heating_rate: External power (W per kg dry air), positive for heating
            and negative for cooling. A finite scalar applies throughout.
            For a vector of shape (steps,), entry i applies from i * timestep
            to (i + 1) * timestep in elapsed seconds. Nonzero rates require
            single-water CPU Radau. External heat adds to pressure work and
            latent heating. Disabling phase exchange removes only the latent
            term. Use zero updraft for fixed pressure.
        mass_accommodation: Vapor sticking coefficient αm, dimensionless
            in (0, 1], or None for continuum vapor diffusion.
        thermal_accommodation: Heat exchange coefficient αt, dimensionless
            in (0, 1], or None for continuum heat conduction.

    Returns:
        State histories and the requested Warp derivative.

    Raises:
        ValueError: Invalid state, backend, integration interval or trajectory.
    """
    if (
        mass_accommodation is not None or thermal_accommodation is not None
    ) and (
        device != "cpu"
        or not isinstance(initial, ParcelInitialState)
        or adaptive is not None
        or gradient
    ):
        raise ValueError(
            "accommodation requires single-water CPU Radau "
            "without Warp, RK23, ROS3 or gradients"
        )
    mass_accommodation = _accommodation(
        mass_accommodation, "mass_accommodation"
    )
    thermal_accommodation = _accommodation(
        thermal_accommodation, "thermal_accommodation"
    )
    rtol = _radau_rtol(initial, device, cpu_rtol)
    time = _parcel_output_times(steps, timestep, updraft)
    _check_history(updraft, time[-1], initial, adaptive, gradient)
    rates = _parcel_heating_rate(heating_rate, steps, initial, device)
    if isinstance(initial, MultiVaporParcelInitialState):
        return _run_multivapor(
            initial, time, updraft, device, adaptive, phase_exchange, gradient
        )
    initial = replace(
        initial,
        dry_radius=np.array(initial.dry_radius, dtype=np.float64, copy=True),
        number=np.array(initial.number, dtype=np.float64, copy=True),
    )
    initial.dry_radius.setflags(write=False)
    initial.number.setflags(write=False)
    wet = _initial_radii(initial, observe=True)
    if adaptive is not None and not isinstance(
        adaptive, (ParcelRK23, ParcelROS3)
    ):
        raise TypeError("adaptive must be ParcelRK23, ParcelROS3 or None")
    if device == "cpu":
        if adaptive is not None:
            raise ValueError(
                f"{type(adaptive).__name__} requires a Warp device"
            )
        if gradient:
            raise ValueError("the gradient requires a Warp device")
        result = _cpu_reference(
            initial,
            wet,
            time,
            updraft,
            phase_exchange,
            heating_rate=rates,
            rtol=rtol,
            mass_accommodation=mass_accommodation,
            thermal_accommodation=thermal_accommodation,
        )
    elif device == "warp:cpu" or device == "cuda" or device.startswith("cuda:"):
        warp_device = "cpu" if device == "warp:cpu" else device
        if adaptive is None:
            from particula.gpu.kernels.parcel import (
                _NATIVE_FIXED,
                run_warp_parcel,
            )

            native = run_warp_parcel is _NATIVE_FIXED

            result = run_warp_parcel(
                initial,
                wet,
                time,
                updraft,
                warp_device,
                gradient,
                phase_exchange,
            )
        else:
            from particula.gpu.kernels.parcel_rk23 import (
                _NATIVE_ADAPTIVE,
                run_adaptive_parcel,
            )

            native = run_adaptive_parcel is _NATIVE_ADAPTIVE

            result = run_adaptive_parcel(
                initial,
                wet,
                time,
                updraft,
                warp_device,
                gradient,
                phase_exchange,
                adaptive,
            )
        evidence.water(phase_exchange, None, None, native_solver=native)
    else:
        raise ValueError(f"unsupported parcel device {device!r}")
    if (
        not all(
            np.isfinite(a).all()
            for a in (
                result.height,
                result.pressure,
                result.temperature,
                result.volume,
                result.vapor,
                result.liquid,
                result.supersaturation,
                result.wet_radius,
            )
        )
        or np.any(result.pressure <= 0)
        or np.any(result.temperature <= 0)
        or np.any(result.volume <= 0)
        or np.any(result.vapor < 0)
        or np.any(result.wet_radius < initial.dry_radius)
        or (gradient and not np.isfinite(result.updraft_gradient))
    ):
        raise ValueError(
            "invalid parcel trajectory; check regime and refine timestep"
        )
    return result
