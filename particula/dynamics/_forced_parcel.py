"""CPU input boundary for single-water parcel growth on carried particles.

Use the growth law in dynamics.parcel directly at a supplied atmospheric
state. These private rates describe an instant, before stepping, enforcing
donor limits or accepting transfers. They cannot be applied as an exchange.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from particula import _cpu_batch
from particula.aerosol import Aerosol
from particula.dynamics.parcel import (
    RHO_W,
    RV,
    WATER_FACTOR,
    FloatArray,
    _saturation_pressure,
    _water_growth,
    _WaterGrowth,
)
from particula.particles.slot_management import get_slot_diagnostics
from particula.util.constants import GAS_CONSTANT


@dataclass(frozen=True)
class _WaterParcel:
    """Bind the ordered native lanes and gas constants for a warm carrier.

    Particle materials have no names in ParticleData. The caller identifies
    the dry and liquid lanes, checked against their densities (kg/m³).
    The air model supplies dry and vapor gas constants in J/(kg K). Only
    the particle law uses the parcel module's own water vapor constant.
    """

    kappa: float
    dry_density: float
    dry_lane: int
    liquid_lane: int
    gas_names: tuple[str, ...]
    vapor_lane: int
    rd: float
    rv: float

    def __post_init__(self) -> None:
        """Validate process parameters independently of the borrowed state."""
        for name in ("kappa", "dry_density", "rd", "rv"):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (float, int, np.floating))
                or not math.isfinite(value)
                or float(value) <= 0
            ):
                raise ValueError("expected positive finite parcel parameters")
            # NumPy scalar arithmetic can otherwise lower array precision.
            object.__setattr__(self, name, float(value))
        for index in (self.dry_lane, self.liquid_lane, self.vapor_lane):
            if type(index) is not int:
                raise ValueError("expected integer lane indices")
        if {self.dry_lane, self.liquid_lane} != {0, 1}:
            raise ValueError("expected distinct dry and liquid lanes")
        if (
            not isinstance(self.gas_names, tuple)
            or not 0 <= self.vapor_lane < len(self.gas_names)
            or self.gas_names[self.vapor_lane] != "water"
        ):
            raise ValueError("expected a named water vapor lane")


@dataclass(frozen=True)
class _CellRates:
    """Occupied slots and their instantaneous growth at one air state.

    Radii are in m. Water rates are kg/s per particle. The liquid mixing
    ratio rate is kg/(kg dry s) for the whole cell, positive for uptake.
    Slot indices address the original box, including gaps from padding.
    """

    slots: NDArray[np.intp]
    dry_radius: FloatArray
    wet_radius: FloatArray
    growth: _WaterGrowth
    water_rate: FloatArray
    liquid_mixing_rate: float


def _check_binding(
    state: Aerosol, process: _WaterParcel, *, host: bool = False
) -> None:
    """Check mutable storage again before any class enters the rate law."""
    _cpu_batch.validate(state)
    _cpu_batch.require_no_gas_budget(state)
    particles, gas = state.particles, state.gas
    if any(np.ma.isMaskedArray(a) for a in _cpu_batch.arrays(state).values()):
        raise ValueError("masked native state is unsupported")
    if state.fields.specs:
        raise ValueError("parcel growth cannot advance extension fields")
    resolved = host and particles.distribution_type == "particle_resolved"
    if (
        (particles.distribution_type != "discrete" and not resolved)
        or not particles.n_particles
        or particles.n_species != 2
        or np.any(particles.charge != 0)
    ):
        if host:
            raise ValueError(
                "expected neutral discrete or particle_resolved "
                "two-material particles"
            )
        raise ValueError("expected neutral, discrete two-material particles")
    if resolved:
        get_slot_diagnostics(particles)
    if (
        particles.density[process.dry_lane] != process.dry_density
        or particles.density[process.liquid_lane] != RHO_W
    ):
        raise ValueError("particle densities disagree with material lanes")
    counts = particles.population
    if not host and np.any(counts != np.floor(counts)):
        raise ValueError("expected integer represented counts")
    if np.any(particles.masses[..., process.dry_lane][counts > 0] <= 0):
        raise ValueError("every occupied class needs a dry core")
    lane = process.vapor_lane
    if (
        tuple(gas.name) != process.gas_names
        or gas.partitioning.dtype != np.bool_
        or not gas.partitioning[lane]
        or gas.molar_mass[lane] != GAS_CONSTANT / RV
    ):
        raise ValueError("invalid water vapor binding")


def _check_air(
    state: Aerosol, process: _WaterParcel, dry_mass: FloatArray
) -> FloatArray:
    """Cross-check the carrier EOS and humidity against native gas density."""
    env, gas = state.environment, state.gas
    if np.ma.isMaskedArray(dry_mass):
        raise ValueError("masked dry air mass is unsupported")
    if (
        not isinstance(dry_mass, np.ndarray)
        or dry_mass.shape != state.particles.volume.shape
    ):
        raise ValueError("expected one dry air mass per box")
    for values in (
        dry_mass,
        env.temperature,
        env.pressure,
        env.saturation_ratio,
        gas.concentration,
        gas.molar_mass,
    ):
        if values.dtype != np.float64 or not np.isfinite(values).all():
            raise ValueError("expected finite float64 air data")
    if (
        np.any(dry_mass <= 0)
        or np.any(gas.concentration < 0)
        or np.any(gas.molar_mass <= 0)
    ):
        raise ValueError("invalid air inventory")
    temp = env.temperature
    if np.any((temp < 273.15) | (temp > 308.15)):
        raise ValueError("outside warm parcel temperature range")
    density = dry_mass / state.particles.volume
    vapor = gas.concentration[:, process.vapor_lane]
    partial = vapor * process.rv * temp
    pressure = density * process.rd * temp + partial
    humidity = partial / _saturation_pressure(temp)
    # A snapshot stores (RH - 1) + 1. Below RH = 0.5 the subtraction
    # loses up to half a spacing just below one. Drive growth with the
    # humidity from vapor density, never the rounded diagnostic.
    eps = np.finfo(np.float64).eps
    rtol = 16 * eps
    atol = np.where((humidity > 0) & (humidity < 0.5), eps / 4, 0.0)
    if (
        np.any(density <= 0)
        or not np.allclose(env.pressure, pressure, rtol=rtol, atol=0)
        or not np.allclose(
            env.saturation_ratio[:, process.vapor_lane],
            humidity,
            rtol=rtol,
            atol=atol,
        )
    ):
        raise ValueError(
            "air state disagrees with carrier pressure or humidity"
        )
    return humidity


@dataclass(frozen=True)
class _Carried:
    """Occupied slots, radii in m and liquid volume divided by 4π/3 in m³."""

    slots: NDArray[np.intp]
    dry: FloatArray
    wet: FloatArray
    water_r3: FloatArray


def _carried(state: Aerosol, process: _WaterParcel, box: int) -> _Carried:
    """Recover each class from the stored masses before evaluating any box."""
    particles = state.particles
    slots = np.flatnonzero(particles.population[box])
    core = particles.masses[box, slots, process.dry_lane]
    liquid = particles.masses[box, slots, process.liquid_lane]
    dry_r3 = core / (4 * np.pi / 3 * process.dry_density)
    water_r3 = liquid / WATER_FACTOR
    dry = np.cbrt(dry_r3)
    wet = np.cbrt(dry_r3 + water_r3)
    if (
        np.any(dry <= 0)
        or np.any(wet > 30e-6)
        or np.any((liquid > 0) & (water_r3 == 0))
    ):
        raise ValueError(
            "unsupported dry core or liquid volume "
            "(require resolved masses and wet radius <= 30 µm)"
        )
    return _Carried(slots, dry, wet, water_r3)


def _cell_rates(
    state: Aerosol,
    process: _WaterParcel,
    box: int,
    dry_mass: float,
    rh: float,
    carried: _Carried,
) -> _CellRates | None:
    """Evaluate only populated slots, without re-equilibrating the water."""
    if not carried.slots.size:
        return None
    env = state.environment
    counts = state.particles.population[box, carried.slots]
    temp = env.temperature[box]
    growth = _water_growth(
        carried.wet,
        carried.dry,
        process.kappa,
        temp,
        env.pressure[box],
        rh,
        _saturation_pressure(temp),
        water_r3=carried.water_r3,
    )
    water_rate = 2 * np.pi * RHO_W * carried.wet * growth.dr2
    mixing_rate = math.fsum(counts * water_rate) / dry_mass
    if (
        not np.isfinite(water_rate).all()
        or not math.isfinite(mixing_rate)
        or not 0 < growth.resistance < math.inf
        or not 0 < growth.diffusion < math.inf
    ):
        raise ValueError("invalid water growth rate or resistance")
    return _CellRates(
        carried.slots, carried.dry, carried.wet, growth, water_rate, mixing_rate
    )


def _initial_rates(
    state: Aerosol, *, process: _WaterParcel, dry_mass: FloatArray
) -> tuple[_CellRates | None, ...]:
    """Read native CPU boxes with physical volumes and dry air masses (kg).

    This test diagnostic probes the law independently of interval stepping.
    Validate the whole batch, then return one detached rate record per box
    in input order. Empty boxes return None and never enter the growth law.
    No state is advanced or written. The caller owns the air history.
    """
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            _check_binding(state, process)
            humidity = _check_air(state, process, dry_mass)
            carried = [
                _carried(state, process, i) for i in range(len(dry_mass))
            ]
            return tuple(
                _cell_rates(state, process, i, mass, humidity[i], carried[i])
                for i, mass in enumerate(dry_mass)
            )
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("parcel rate outside numerical range") from exc
