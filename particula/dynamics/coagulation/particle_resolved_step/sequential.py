"""Direct stochastic simulation of equal-count resolved collisions.

Gillespie (1977), doi:10.1021/j100540a008, direct method. Each unordered
pair has propensity K w/V per second. Rebuild every propensity after each
merge, including the new product. Gas properties stay fixed over the call.
"""

from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

from particula.dynamics.coagulation.coagulation_strategy import (
    _native_validation,
)
from particula.dynamics.coagulation.coagulation_strategy._native_step import (
    _validate_storage,
)
from particula.gas.properties.dynamic_viscosity import get_dynamic_viscosity
from particula.gas.properties.mean_free_path import get_molecule_mean_free_path
from particula.particles.particle_data import ParticleData
from particula.particles.properties.settling_velocity import (
    get_particle_settling_velocity,
)
from particula.particles.properties.slip_correction_module import (
    get_cunningham_slip_correction,
)


@dataclass(frozen=True)
class SequentialResolvedConfig:
    """Physical law and per-box work limits for a direct resolved step.

    Attributes:
        constant_kernel: Constant K (m³/s), or None for unit-efficiency
            differential settling (Seinfeld and Pandis 2016, Eq. 13A.4).
        temperature: Fixed air temperature (K) shared by all boxes.
        pressure: Fixed air pressure (Pa).
        max_slots: Capacity limit including inactive slots.
        max_events: Maximum accepted merges. A further event inside the
            interval rejects the entire call, without truncating the law.
    """

    constant_kernel: float | None = None
    temperature: float = 298.15
    pressure: float = 101325.0
    max_slots: int = 128
    max_events: int = 127


@dataclass
class ResolvedEvents:
    """Host event log. Only the first counts[b] entries per box are valid.

    Attributes:
        counts: Merges per box.
        times: Seconds from step start, indexed by box and event.
        pairs: Donor and survivor slot indices, indexed by box and event.
    """

    counts: NDArray[np.int32]
    times: NDArray[np.float64]
    pairs: NDArray[np.int32]


_DEFAULT_CONFIG = SequentialResolvedConfig()


def _prepare(shape, time_step, rng, config):
    """Stage a fixed draw schedule so a rejected call never spends RNG."""
    boxes, slots = shape
    if type(config) is not SequentialResolvedConfig:
        raise TypeError("expected SequentialResolvedConfig")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a NumPy Generator")
    for limit in (config.max_slots, config.max_events):
        if (
            isinstance(limit, bool)
            or not isinstance(limit, Integral)
            or limit < 1
        ):
            raise ValueError("work limits must be positive integers")
    if slots > config.max_slots:
        raise ValueError("resolved slot budget exceeded")
    _native_validation.positive_scalar(
        time_step, "time_step", zero_allowed=True
    )
    _native_validation.positive_scalar(config.temperature, "temperature")
    _native_validation.positive_scalar(config.pressure, "pressure")
    if config.constant_kernel is not None:
        _native_validation.positive_scalar(
            config.constant_kernel, "constant_kernel", zero_allowed=True
        )
    viscosity = float(get_dynamic_viscosity(config.temperature))
    path = float(
        get_molecule_mean_free_path(
            temperature=config.temperature,
            pressure=config.pressure,
            dynamic_viscosity=viscosity,
        )
    )
    _native_validation.positive_scalar(viscosity, "dynamic viscosity")
    _native_validation.positive_scalar(path, "mean free path")
    capacity = min(int(config.max_events), max(0, slots - 1))
    staged = deepcopy(rng)
    draws = (
        staged.random((boxes, capacity + 1, 2))
        if time_step and capacity
        else None
    )
    log = ResolvedEvents(
        np.zeros(boxes, np.int32),
        np.zeros((boxes, capacity)),
        np.zeros((boxes, capacity, 2), np.int32),
    )
    return viscosity, path, draws, staged, log


def _check(particles):
    """Check the raw representation and the physical quantities it implies."""
    particles.validate_representation()
    with np.errstate(all="raise"):
        mass = particles.total_mass
        volume = (particles.masses / particles.density).sum(axis=2)
        active = particles.population > 0
        if np.any(mass[active] <= 0) or np.any(volume[active] <= 0):
            raise ValueError(
                "active particles require positive mass and volume"
            )
        for counts in particles.population:
            live = counts[counts > 0]
            if live.size and np.any(live != live[0]):
                raise ValueError("expected equal positive active counts")
        if not np.isfinite(
            particles.population / particles.volume[:, None]
        ).all():
            raise ValueError("invalid slot density")


def _propensities(p, b, live, i, j, constant, viscosity, path):
    """Return live unordered pair rates (s⁻¹) for the current box state."""
    scale = p.population[b, live[0]] / p.volume[b]
    if constant is None:
        mass = p.masses[b, live]
        volume = (mass / p.density).sum(axis=1)
        radius = np.cbrt(3 * volume / (4 * np.pi))
        speed = get_particle_settling_velocity(
            radius,
            mass.sum(axis=1) / volume,
            get_cunningham_slip_correction(path / radius),
            viscosity,
        )
        if not np.all(np.isfinite(speed) & (speed > 0)):
            raise ValueError("invalid settling speed")
        rates = (
            np.pi
            * (radius[i] + radius[j]) ** 2
            * np.abs(speed[i] - speed[j])
            * scale
        )
        if np.any((rates == 0) & (speed[i] != speed[j])):
            raise ValueError("settling propensity underflow")
    else:
        rates = np.full(i.size, float(constant) * scale)
        if constant > 0 and rates[0] == 0:
            raise ValueError("constant propensity underflow")
    return rates


def _advance_box(p, b, dt, constant, viscosity, path, draws, log):
    """Sample the next event from a fresh upper triangle after every jump."""
    now = 0.0
    for event, (clock, choice) in enumerate(draws):
        live = np.flatnonzero(p.population[b])
        if live.size < 2 or now >= dt:
            break
        i, j = np.triu_indices(live.size, 1)
        rates = _propensities(p, b, live, i, j, constant, viscosity, path)
        cdf = np.cumsum(rates)
        total = cdf[-1]
        if not np.isfinite(total):
            raise ValueError("invalid resolved rate")
        if total == 0:
            break
        # An unrepresentably long wait lies outside every finite step.
        with np.errstate(over="ignore"):
            wait = -np.log(max(clock, np.finfo(float).tiny)) / total
        if wait > dt - now:
            break
        if now + wait <= now:
            raise ValueError("resolved clock cannot advance")
        if event == log.times.shape[1]:
            raise ValueError("resolved event budget exceeded")
        now += wait
        target = min(choice * total, np.nextafter(total, 0.0))
        k = np.searchsorted(cdf, target, side="right")
        survivor, donor = live[i[k]], live[j[k]]
        p.masses[b, survivor] += p.masses[b, donor]
        p.charge[b, survivor] += p.charge[b, donor]
        p.masses[b, donor] = 0
        p.charge[b, donor] = p.population[b, donor] = 0
        log.times[b, event] = now
        log.pairs[b, event] = donor, survivor
        log.counts[b] += 1


def sequential_resolved_step(
    particles: ParticleData,
    time_step: float,
    *,
    rng: np.random.Generator,
    config: SequentialResolvedConfig = _DEFAULT_CONFIG,
) -> ResolvedEvents:
    """Advance resolved particles in place, allowing products to compete again.

    Args:
        particles: Native resolved data with equal active counts per box.
            Include liquid water as a mass species.
        time_step: Nonnegative duration in seconds.
        rng: Caller-owned generator advanced on successful positive steps
            with capacity for at least two slots.
        config: Kernel, gas conditions and work limits.

    Returns:
        Chronological host event log per box.

    Raises:
        ValueError: Invalid state, controls or exhausted work budget.
        FloatingPointError: Unrepresentable arithmetic. Validation and
            simulation failures leave particles and RNG unchanged.
    """
    if (
        not isinstance(particles, ParticleData)
        or particles.distribution_type != "particle_resolved"
    ):
        raise ValueError("expected particle_resolved data")
    _check(particles)
    _validate_storage(particles, True)
    viscosity, path, draws, staged, log = _prepare(
        particles.population.shape, time_step, rng, config
    )
    if draws is None:
        return log
    proposal = particles.copy()
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for b, tape in enumerate(draws):
            _advance_box(
                proposal,
                b,
                float(time_step),
                config.constant_kernel,
                viscosity,
                path,
                tape,
                log,
            )
    _check(proposal)
    particles.masses[:] = proposal.masses
    particles.population[:] = proposal.population
    particles.charge[:] = proposal.charge
    rng.bit_generator.state = staged.bit_generator.state
    return log
