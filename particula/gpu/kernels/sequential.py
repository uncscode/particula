"""Synchronous direct stochastic simulation on Warp CPU or CUDA.

One thread owns a box through all its events. Only the fixed random tape
travels to the device and the event log and validation flags return.
"""

from typing import Any, no_type_check

import numpy as np
import warp as wp

from particula.dynamics.coagulation.particle_resolved_step.sequential import (
    _DEFAULT_CONFIG,
    ResolvedEvents,
    SequentialResolvedConfig,
    _prepare,
)
from particula.gpu.dynamics.coagulation_funcs import (
    sedimentation_sp2016_pair_rate_wp,
)
from particula.gpu.kernels import _coagulation_native
from particula.gpu.kernels.coagulation import _validate_device_arrays
from particula.gpu.population_metadata import (
    PARTICLE_RESOLVED,
    particle_distribution_code,
)
from particula.gpu.properties.particle_properties import (
    effective_density_wp,
    particle_radius_from_volume_wp,
    settling_velocity_stokes_from_transport_wp,
)


@no_type_check
@wp.kernel
def _sequential(  # noqa: C901
    masses: Any,
    population: Any,
    charge: Any,
    density: Any,
    volume: Any,
    dt: wp.float64,
    constant: wp.float64,
    viscosity: wp.float64,
    path: wp.float64,
    draws: Any,
    radius: Any,
    speed: Any,
    times: Any,
    pairs: Any,
    counts: Any,
):
    """Rebuild transport after each jump and scan the live triangle twice."""
    b = wp.tid()
    n = population.shape[1]
    zero = wp.float64(0.0)
    now = wp.float64(0.0)
    for event in range(draws.shape[1]):
        if now >= dt:
            return
        for i in range(n):
            if population[b, i] > zero and constant < zero:
                mass = wp.float64(0.0)
                material = wp.float64(0.0)
                for k in range(density.shape[0]):
                    mass += masses[b, i, k]
                    material += masses[b, i, k] / density[k]
                radius[b, i] = particle_radius_from_volume_wp(material)
                speed[b, i] = settling_velocity_stokes_from_transport_wp(
                    radius[b, i],
                    effective_density_wp(mass, material),
                    viscosity,
                    path,
                )
                if speed[b, i] <= zero:
                    counts[b] = -1
                    return
        # Use identical accumulation order for the sum and inverse CDF.
        target = wp.float64(0.0)
        survivor = int(-1)
        donor = int(-1)
        for scan in range(2):
            total = wp.float64(0.0)
            for i in range(n):
                if population[b, i] <= zero:
                    continue
                scale = population[b, i] / volume[b]
                for j in range(i + 1, n):
                    if population[b, j] <= zero:
                        continue
                    rate = constant
                    if constant < zero:
                        rate = sedimentation_sp2016_pair_rate_wp(
                            radius[b, i], radius[b, j], speed[b, i], speed[b, j]
                        )
                        if rate == zero and speed[b, i] != speed[b, j]:
                            counts[b] = -1
                            return
                    propensity = rate * scale
                    if rate > zero and propensity <= zero:
                        counts[b] = -1
                        return
                    total += propensity
                    if scan == 1 and propensity > zero:
                        # Last positive interval also covers rounded U*A == A.
                        survivor = i
                        donor = j
                        if total > target:
                            break
                if scan == 1 and total > target:
                    break
            if scan == 0:
                if not wp.isfinite(total):
                    counts[b] = -1
                    return
                if total == zero:
                    return
                clock = wp.max(
                    draws[b, event, 0], wp.float64(2.2250738585072014e-308)
                )
                wait = -wp.log(clock) / total
                if wait > dt - now:
                    return
                if now + wait <= now:
                    counts[b] = -1
                    return
                if event >= times.shape[1]:
                    counts[b] = -2
                    return
                now += wait
                target = draws[b, event, 1] * total
        for k in range(density.shape[0]):
            masses[b, survivor, k] += masses[b, donor, k]
            masses[b, donor, k] = zero
        charge[b, survivor] += charge[b, donor]
        charge[b, donor] = zero
        population[b, donor] = zero
        times[b, event] = now
        pairs[b, event, 0] = donor
        pairs[b, event, 1] = survivor
        counts[b] = event + 1


def sequential_resolved_step_gpu(
    particles: Any,
    time_step: float,
    *,
    rng: np.random.Generator,
    config: SequentialResolvedConfig = _DEFAULT_CONFIG,
) -> ResolvedEvents:
    """Advance equal-count resolved Warp particles in place synchronously.

    Args:
        particles: WarpParticleData on CPU or CUDA with water in masses.
        time_step: Nonnegative duration (s).
        rng: Caller-owned host generator for the fixed uniform draw tape.
        config: Kernel, air conditions and per-box work limits.

    Returns:
        Host event log in chronological order per box.

    Raises:
        ValueError: Invalid data, arithmetic or work limit. Validation and
            simulation failures precede publication of particle and RNG state.
    """
    if particle_distribution_code(particles) != PARTICLE_RESOLVED:
        raise ValueError("expected particle_resolved data")
    _coagulation_native.validate_schema(particles)
    device = particles.masses.device
    _validate_device_arrays(particles, device)
    _coagulation_native.validate_ownership(particles, None, None, None, ())
    _coagulation_native.validate_physics(particles, particles.volume)
    shape = particles.population.shape
    viscosity, path, draws, staged, log = _prepare(
        shape, time_step, rng, config
    )
    if draws is None:
        return log
    from particula.gpu.warp_types import WarpParticleData

    proposal = WarpParticleData()
    proposal.masses = wp.clone(particles.masses)
    proposal.population = wp.clone(particles.population)
    proposal.charge = wp.clone(particles.charge)
    proposal.volume = particles.volume
    proposal.density = particles.density
    counts = wp.zeros(shape[0], dtype=wp.int32, device=device)
    pairs = wp.zeros(log.pairs.shape, dtype=wp.int32, device=device)
    times = wp.zeros(log.times.shape, dtype=wp.float64, device=device)
    constant = config.constant_kernel
    wp.launch(
        _sequential,
        dim=shape[0],
        inputs=[
            proposal.masses,
            proposal.population,
            proposal.charge,
            proposal.density,
            proposal.volume,
            wp.float64(time_step),
            wp.float64(-1.0 if constant is None else constant),
            wp.float64(viscosity),
            wp.float64(path),
            wp.array(draws, dtype=wp.float64, device=device),
            wp.empty(shape, dtype=wp.float64, device=device),
            wp.empty(shape, dtype=wp.float64, device=device),
            times,
            pairs,
            counts,
        ],
        device=device,
    )
    log.counts[:] = counts.numpy()
    if np.any(log.counts == -2):
        raise ValueError("resolved event budget exceeded")
    if np.any(log.counts < 0):
        raise ValueError("invalid resolved rates or clock")
    _coagulation_native.validate_physics(proposal, particles.volume)
    log.times[:] = times.numpy()
    log.pairs[:] = pairs.numpy()
    wp.copy(particles.masses, proposal.masses)
    wp.copy(particles.population, proposal.population)
    wp.copy(particles.charge, proposal.charge)
    wp.synchronize_device(device)
    rng.bit_generator.state = staged.bit_generator.state
    return log
