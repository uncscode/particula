"""Staged native CPU coagulation using the existing rate/selector algorithms.

PMF/PDF concentrations are densities at unit volume. Resolved slots carry
equal positive counts during a merge; their common multiplicity scales the
selector's duration, leaving the physical volume and raw counts unchanged.
No caller array is written until the complete proposed state is validated.
RNG draws are not rolled back if selection or proposal validation fails.
"""

import logging
import math
from fractions import Fraction
from functools import partial
from numbers import Integral
from typing import Any

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import current_witness, density_uses
from particula.dynamics.coagulation._optimized_cpu import (
    DEFAULT_TILE_SIZE,
    build_optimized_charged_pair_evaluator,
    validate_algorithm_mode,
)
from particula.dynamics.coagulation.particle_resolved_step import (
    particle_resolved_method,
)
from particula.extension_fields import _merge_additive
from particula.particles._population import slot_density, write_binned_density
from particula.particles.particle_data import ParticleData

from ._native_validation import (
    _binned_masses,
    _sum_observer,
    _supports_algorithm_mode,
    _thermal_mechanisms,
    positive_scalar,
    validate_controls,
    validate_particle,
    validate_rate_kernel,
)


def validate_edges(edges: Any) -> NDArray[np.float64]:
    """Require real, positive, strictly increasing kernel radius edges."""
    values = np.asarray(edges)
    if (
        values.ndim != 1
        or values.size < 2
        or not np.issubdtype(values.dtype, np.number)
        or np.iscomplexobj(values)
        or not np.all(np.isfinite(values))
        or np.any(values <= 0)
        or np.any(np.diff(values) <= 0)
    ):
        raise ValueError("kernel radius edges must be positive and increasing")
    return np.asarray(values, dtype=np.float64)


def validate_bin_controls(
    edges: Any, total_bins: Any, bins_per_decade: Any
) -> None:
    """Validate mutable bin controls even on a zero-work step."""
    if edges is not None:
        validate_edges(edges)
    for value, name, minimum in (
        (total_bins, "total_bins", 2),
        (bins_per_decade, "bins_per_radius_decade", 1),
    ):
        if value is None and name == "total_bins":
            continue
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, Integral)
            or value < minimum
        ):
            raise ValueError(f"{name} must be an integer >= {minimum}")


def kernel_edges(
    particle: ParticleData,
    edges: Any,
    total_bins: Any,
    bins_per_decade: Any,
) -> NDArray[np.float64]:
    """Generate the existing logarithmic grid from active native slots."""
    validate_particle(particle, "particle_resolved")
    validate_bin_controls(edges, total_bins, bins_per_decade)
    if edges is not None:
        return validate_edges(edges).copy()
    radii = particle.radii[0][particle.population[0] > 0]
    if not radii.size:
        raise ValueError("kernel binning requires an active particle")
    lower, upper = float(np.min(radii)) * 0.5, float(np.max(radii)) * 2
    positive_scalar(lower, "minimum kernel radius")
    positive_scalar(upper, "maximum kernel radius")
    count = total_bins
    if count is None:
        count = max(
            2,
            int(np.ceil(bins_per_decade * (np.log10(upper) - np.log10(lower)))),
        )
    return np.logspace(np.log10(lower), np.log10(upper), int(count))


def binned_kernel_data(
    particle: ParticleData, edges: NDArray[np.float64]
) -> ParticleData:
    """Build temporary count-weighted material representatives, not new state.

    Counts and species inventories are preserved across occupied bins. Charge
    retains the existing median approximation for kernel evaluation only; this
    temporary charge is never used for the authoritative merge bookkeeping.
    """
    validate_particle(particle, "particle_resolved")
    edges = validate_edges(edges)
    active = particle.population[0] > 0
    radii = particle.radii[0][active]
    indices = np.digitize(radii, edges)
    if np.any(indices >= edges.size):
        raise ValueError("kernel radius edges must cover every active particle")
    weights = particle.population[0][active]
    mass = particle.masses[0][active]
    charge = particle.charge[0][active]
    groups = np.unique(indices)
    new_mass = np.zeros((1, groups.size, particle.n_species))
    new_count = np.zeros((1, groups.size))
    new_charge = np.zeros((1, groups.size))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for lane, group in enumerate(groups):
            selected = indices == group
            count = np.sum(weights[selected])
            new_count[0, lane] = count
            # Normalize weights first, avoiding overflow in count * mass.
            new_mass[0, lane] = np.sum(
                mass[selected] * (weights[selected] / count)[:, None], axis=0
            )
            # Preserve an exactly monodisperse material point. A rounded
            # average can otherwise move its radius outside a one-point grid.
            if np.all(mass[selected] == mass[selected][0]):
                new_mass[0, lane] = mass[selected][0]
            new_charge[0, lane] = np.median(charge[selected])
    result = ParticleData(
        masses=new_mass,
        population=new_count,
        charge=new_charge,
        density=particle.density.copy(),
        volume=particle.volume.copy(),
        distribution_type="particle_resolved",
    )
    validate_particle(result, "particle_resolved")
    return result


def _has_charged_kernel(strategy: Any) -> bool:
    """Include charged laws nested in a validated strategy combination."""
    from .charged_coagulation_strategy import ChargedCoagulationStrategy

    return isinstance(strategy, ChargedCoagulationStrategy) or any(
        _has_charged_kernel(child)
        for child in getattr(strategy, "strategies", ())
    )


def _cover_active_radii(
    radii: NDArray[np.float64],
    kernel: NDArray[np.float64],
    active_radii: NDArray[np.float64],
    edges: NDArray[np.float64],
    charge: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Hold rates to the active extrema at gaps and charge boundaries."""
    # A bin mean can exclude the very particles used to schedule trials.
    # Treat empty bins as gaps so separated modes (e.g. ions and oppositely
    # charged aerosol) do not interpolate each other's rates at their ends.
    occupied, membership = np.unique(
        np.digitize(active_radii, edges), return_inverse=True
    )
    breaks = np.diff(occupied) > 1
    if charge is not None:
        # Even adjacent bins can separate attraction from repulsion.
        breaks |= np.diff(np.sign(charge)) != 0
    gaps = np.flatnonzero(breaks)
    first = np.r_[0, gaps + 1]
    last = np.r_[gaps, radii.size - 1]
    lower = np.full_like(radii, np.inf)
    upper = np.full_like(radii, -np.inf)
    np.minimum.at(lower, membership, active_radii)
    np.maximum.at(upper, membership, active_radii)
    # A mean mass can round to a radius on the next bin's edge. Keep its
    # lookup node inside its own bin before adding the adjacent endpoint.
    radii = np.clip(radii, lower, upper)
    first = first[lower[first] < radii[first]]
    last = last[upper[last] > radii[last]]
    if not first.size and not last.size:
        return radii, kernel
    grid = np.concatenate((radii, lower[first], upper[last]))
    order = np.argsort(grid)
    source = np.concatenate((np.arange(radii.size), first, last))[order]
    return grid[order], kernel[np.ix_(source, source)]


def _validate_storage(particle: ParticleData, resolved: bool) -> None:
    """Reject unwritable or overlapping destinations before draws."""
    fields = [
        particle.masses,
        particle.population,
        particle.charge,
        particle.density,
        particle.volume,
    ]
    if particle.radius_grid is not None:
        fields.append(particle.radius_grid)
    for index in [0, 1, 2] if resolved else [1]:
        destination = fields[index]
        if not destination.flags.writeable:
            raise ValueError("native coagulation destinations must be writable")
        if any(
            np.shares_memory(destination, field)
            for other, field in enumerate(fields)
            if other != index
        ):
            raise ValueError("native coagulation fields must not alias writers")


def _call_strategy_kernel(
    strategy: Any,
    particle: ParticleData,
    temperature: float,
    pressure: float,
    *,
    algorithm_mode: str = "optimized",
    **options: Any,
) -> Any:
    """Call ``strategy.kernel``, forwarding ``algorithm_mode`` if supported."""
    supports_mode = _supports_algorithm_mode(strategy)
    kernel = strategy.kernel
    observer = _sum_observer.get()
    if observer is not None:
        observer.check_kernel(strategy, kernel)
    if supports_mode:
        result = kernel(
            particle=particle,
            temperature=temperature,
            pressure=pressure,
            algorithm_mode=algorithm_mode,
            **options,
        )
    else:
        result = kernel(
            particle=particle,
            temperature=temperature,
            pressure=pressure,
            **options,
        )
    witness = current_witness()
    if witness is not None:
        witness.selected_kernel(strategy, kernel, result)
    return result


def net_rate_native(
    strategy: Any,
    particle: ParticleData,
    temperature: float,
    pressure: float,
    *,
    algorithm_mode: str = "optimized",
) -> Any:
    """Evaluate net coagulation rate (gain - loss) for ``algorithm_mode``."""
    from .coagulation_strategy_abc import CoagulationStrategyABC

    mode = validate_algorithm_mode(algorithm_mode)
    validate_particle(particle, strategy.distribution_type)
    call_kernel = _call_strategy_kernel
    kernel = call_kernel(
        strategy,
        particle,
        temperature,
        pressure,
        algorithm_mode=mode,
    )
    kernel_arr = np.atleast_1d(kernel)
    if (
        "loss_rate" not in vars(strategy)
        and type(strategy).loss_rate is CoagulationStrategyABC.loss_rate
    ):
        loss_method = strategy.loss_rate
        loss_rate = loss_method(
            particle=particle, kernel=kernel_arr, algorithm_mode=mode
        )
    else:
        loss_method = strategy.loss_rate
        loss_rate = loss_method(particle=particle, kernel=kernel_arr)
    gain_method = strategy.gain_rate
    gain_rate = gain_method(particle=particle, kernel=kernel_arr)
    net = gain_rate - loss_rate
    observer = _sum_observer.get()
    if observer is not None and call_kernel is _NATIVE_CALL_KERNEL:
        observer.consume(
            strategy,
            kernel_arr,
            loss_method,
            loss_rate,
            gain_method,
            gain_rate,
            net,
        )
    witness = current_witness()
    if witness is not None and call_kernel is _NATIVE_CALL_KERNEL:
        witness.net(
            strategy,
            kernel_arr,
            loss_method,
            loss_rate,
            gain_method,
            gain_rate,
            net,
        )
    return net


def _direct_kernel(
    strategy: Any,
    particle: ParticleData,
    temp: float,
    press: float,
    *,
    algorithm_mode: str = "optimized",
) -> Any:
    """Retain the existing charged-model direct callback and fallback policy."""
    if not strategy.use_direct_kernel:
        return None
    from .charged_coagulation_strategy import _direct_charged_model
    from .coagulation_strategy_abc import _build_direct_kernel_index_func

    model = _direct_charged_model(
        type(getattr(strategy, "kernel_strategy", None))
    )
    if model is None:
        logging.getLogger("particula").warning(
            "Direct kernel disabled for unsupported kernel strategy."
        )
        return None
    radii = particle.radii[0]
    masses = particle.total_mass[0]
    charges = particle.charge[0]
    model_id, builder = model
    reference_builder = (
        partial(builder, algorithm_mode="reference")
        if model_id is not None
        else builder
    )
    pairwise = _build_direct_kernel_index_func(
        radii,
        masses,
        charges,
        reference_builder,
        temp,
        press,
    )
    if model_id is None:
        return pairwise

    def reference_func(first, second):
        # Built-in system kernels evaluate a whole tile in one call. Limit
        # the matrix size even when the sampled pairs span many tiles.
        first, second = np.broadcast_arrays(
            np.atleast_1d(first), np.atleast_1d(second)
        )
        indices, inverse = np.unique(
            np.stack((first, second)), return_inverse=True
        )
        if indices.size > 2 * DEFAULT_TILE_SIZE:
            return pairwise(first, second)
        rates = reference_builder(
            radii[indices], masses[indices], charges[indices], temp, press
        )
        rows, cols = inverse.reshape(2, -1)
        return rates[rows, cols].reshape(first.shape)

    if algorithm_mode == "optimized":
        fast_func = build_optimized_charged_pair_evaluator(
            model_id,
            radii,
            masses,
            charges,
            temp,
            press,
            reference_func,
        )
        if fast_func is not None:
            return fast_func
    return reference_func


def _merge(
    particle: ParticleData,
    active: NDArray[np.int64],
    pairs: Any,
    extension_fields=None,
) -> None:
    """Validate selector output, stage the merge, then publish in place."""
    pairs = np.asarray(pairs)
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 2
        or not np.issubdtype(pairs.dtype, np.integer)
        or np.any(pairs < 0)
        or np.any(pairs >= active.size)
    ):
        raise ValueError("coagulation selector must return valid integer pairs")
    # A self pair is a no-op, including the root left by chain resolution.
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    if not pairs.size:
        return
    donor, recipient = active[pairs[:, 0]], active[pairs[:, 1]]
    if (
        np.unique(donor).size != donor.size
        or np.intersect1d(donor, recipient).size
    ):
        raise ValueError(
            "coagulation selector must return resolved merge pairs"
        )
    masses, counts, charge = (
        particle.masses.copy(),
        particle.population.copy(),
        particle.charge.copy(),
    )
    with np.errstate(over="ignore", invalid="ignore"):
        np.add.at(masses[0], recipient, masses[0, donor].copy())
    _merge_additive(charge[0], donor, recipient)
    masses[0, donor] = 0
    counts[0, donor] = 0
    candidate = ParticleData(
        masses=masses,
        population=counts,
        charge=charge,
        density=particle.density,
        volume=particle.volume,
        distribution_type="particle_resolved",
    )
    validate_particle(candidate, "particle_resolved")
    if extension_fields is not None:
        extension_fields.merge_particles(donor, recipient)
    np.copyto(particle.masses, masses)
    np.copyto(particle.population, counts)
    np.copyto(particle.charge, charge)


_ORIG_PR_STEP = particle_resolved_method.get_particle_resolved_coagulation_step


def _density_step(
    strategy: Any,
    particle: ParticleData,
    temperature: float,
    pressure: float,
    time_step: float,
    *,
    algorithm_mode: str = "optimized",
) -> ParticleData:
    """Stage the existing number update, retaining fixed masses and charge.

    Size-dependent composition can produce persistent per-species inventory
    defects. This accepted PMF/PDF limitation is documented separately from
    the resolved merge's species/charge conservation contract.
    """
    from .coagulation_strategy_abc import CoagulationStrategyABC

    native_dispatch = (
        "net_rate" not in vars(strategy)
        and type(strategy).net_rate is CoagulationStrategyABC.net_rate
    )
    staged = density_uses.get()
    # A wrapper can restore the module alias and overwrite the native
    # array in place. Retain the callable selected for this write.
    if native_dispatch:
        evaluate = net_rate_native
    if staged is not None and native_dispatch:
        from particula.execution._cpu_citations import observe_density_rate

        value, uses = observe_density_rate(
            evaluate,
            strategy,
            particle,
            temperature,
            pressure,
            algorithm_mode=algorithm_mode,
        )
        rate = np.asarray(value)
    elif native_dispatch:
        rate = np.asarray(
            evaluate(
                strategy,
                particle,
                temperature,
                pressure,
                algorithm_mode=algorithm_mode,
            )
        )
    else:
        rate = np.asarray(strategy.net_rate(particle, temperature, pressure))
    if (
        rate.shape != (particle.n_particles,)
        or not np.issubdtype(rate.dtype, np.number)
        or np.iscomplexobj(rate)
        or not np.all(np.isfinite(rate))
    ):
        raise ValueError("native coagulation rate must have finite slot shape")
    if time_step == 0:
        return particle
    with np.errstate(over="ignore", invalid="ignore"):
        updated = slot_density(particle) + rate[None, :] * time_step
    if not np.all(np.isfinite(updated)) or np.any(updated < 0):
        raise ValueError("coagulation step requires a smaller finite time_step")
    write_binned_density(particle, updated)
    if staged is not None and native_dispatch and uses:
        density_uses.set(staged | uses)
    observer = _sum_observer.get()
    if observer is not None:
        observer.updated(rate, native_dispatch and evaluate is _NATIVE_NET_RATE)
    return particle


def _binned_time_volume(
    time_step: float, weight: float, volume: float, scaled_time: float
) -> tuple[float | Fraction, float]:
    """Preserve the exact ratio of weighted seconds to m³ for scheduling."""
    if not particle_resolved_method._valid_binned_control(time_step):
        raise ValueError("time_step outside float64 range")
    if weight == 1:
        return scaled_time, volume

    # Even a normal product can round across an integer trial boundary.
    # Retain both factors' bits until the budget has taken its ceiling.
    product = Fraction(float(time_step)) * Fraction(weight)
    if scaled_time >= np.finfo(float).tiny:
        return product, volume

    # Float64 acceptance needs at most the leading 53 bits. Bring the
    # lowest of those up to 2**-1074 (a 1075-bit denominator), without
    # spending volume headroom on bits that would round away anyway.
    extra_bits = max(0, product.numerator.bit_length() - 53)
    shift = max(0, product.denominator.bit_length() - 1075 - extra_bits)
    try:
        return product * (1 << shift), math.ldexp(volume, shift)
    except OverflowError as exc:
        raise ValueError("weighted time_step outside float64 range") from exc


def step_native(  # noqa: C901
    strategy: Any,
    particle: ParticleData,
    temperature: float,
    pressure: float,
    time_step: float,
    *,
    extension_fields=None,
    algorithm_mode: str = "optimized",
) -> ParticleData:
    """Apply an admitted native step without changing process/RNG ownership."""
    mode = validate_algorithm_mode(algorithm_mode)
    if extension_fields is not None:
        extension_fields.require_additive()
    kind = strategy.distribution_type
    validate_particle(particle, kind)
    positive_scalar(temperature, "temperature")
    positive_scalar(pressure, "pressure")
    positive_scalar(time_step, "time_step", zero_allowed=True)
    validate_controls(strategy, kind)
    resolved = kind == "particle_resolved"
    _validate_storage(particle, resolved)
    if not resolved:
        return _density_step(
            strategy,
            particle,
            temperature,
            pressure,
            time_step,
            algorithm_mode=mode,
        )
    validate_bin_controls(
        strategy.particle_resolved_radius,
        strategy.particle_resolved_bins_number,
        strategy.particle_resolved_bins_per_decade,
    )
    if not isinstance(strategy.use_direct_kernel, (bool, np.bool_)):
        raise ValueError("use_direct_kernel must be Boolean")
    if not isinstance(strategy.random_generator, np.random.Generator):
        raise ValueError("random_generator must be a NumPy Generator")
    active = np.flatnonzero(particle.population[0] > 0)
    weights = particle.population[0, active]
    if weights.size and np.any(weights != weights[0]):
        raise ValueError(
            "resolved coagulation requires equal positive active weights"
        )
    if active.size < 2:
        return particle
    scaled_time = float(time_step) * float(weights[0])
    positive_scalar(scaled_time, "weighted time_step", zero_allowed=True)
    material = ParticleData(
        masses=particle.masses[:, active].copy(),
        population=particle.population[:, active].copy(),
        charge=particle.charge[:, active].copy(),
        density=particle.density.copy(),
        volume=particle.volume.copy(),
        distribution_type="particle_resolved",
    )
    edges = kernel_edges(
        material,
        strategy.particle_resolved_radius,
        strategy.particle_resolved_bins_number,
        strategy.particle_resolved_bins_per_decade,
    )
    step_fn = particle_resolved_method.get_particle_resolved_coagulation_step
    mode_kwargs: dict[str, Any] = (
        {"algorithm_mode": mode}
        if step_fn is _ORIG_PR_STEP or mode != "optimized"
        else {}
    )
    mechanisms = set(_thermal_mechanisms(strategy))
    if mechanisms.intersection({"van_der_waals", "aggregate"}):
        # One volume radius can hide different charges or aggregate masses.
        # Bound each bin pair and sample with the actual slot-pair rates.
        if np.any(material.radii[0] >= edges[-1]):
            raise ValueError(
                "kernel radius edges must cover every active particle"
            )
        actual = _call_strategy_kernel(
            strategy,
            material,
            temperature,
            pressure,
            algorithm_mode=mode,
            **(
                {"exclude_self_pairs": True}
                if "van_der_waals" in mechanisms
                else {}
            ),
        )
        if "aggregate" in mechanisms:
            actual = validate_rate_kernel(material, actual).copy()
            np.fill_diagonal(actual, 0)
        if time_step == 0:
            return particle
        pairs = step_fn(
            particle_radius=material.radii[0],
            kernel=actual,
            kernel_radius=edges,
            volume=float(particle.volume[0]),
            time_step=scaled_time,
            random_generator=strategy.random_generator,
            exact_pair_rates=actual,
            **mode_kwargs,
        )
        _merge(particle, active, pairs, extension_fields)
        return particle
    binned = binned_kernel_data(material, edges)
    direct = _direct_kernel(
        strategy, material, temperature, pressure, algorithm_mode=mode
    )
    token = _binned_masses.set(binned.masses if direct is None else None)
    try:
        kernel = validate_rate_kernel(
            binned,
            _call_strategy_kernel(
                strategy,
                binned,
                temperature,
                pressure,
                algorithm_mode=mode,
            ),
        )
    finally:
        _binned_masses.reset(token)
    radii = binned.radii[0]
    active_radii = material.radii[0]
    if direct is None:
        # Rows are already in occupied-bin order. Rounded means can tie
        # or reverse, so sorting them would detach rates from their bins.
        radii, kernel = _cover_active_radii(
            radii,
            kernel,
            active_radii,
            edges,
            binned.charge[0] if _has_charged_kernel(strategy) else None,
        )
    elif np.any(np.diff(radii) <= 0):
        # Direct rates use slot indices. If rounded means tie or reverse,
        # preserve the original groups for the per-bin trial limits. The
        # sampler includes the right edge, so use each bin's maximum radius.
        _, membership = np.unique(
            np.digitize(active_radii, edges), return_inverse=True
        )
        radii = np.full(radii.size + 1, active_radii.min() / 2)
        np.maximum.at(radii[1:], membership, active_radii)
    if np.any(np.diff(radii) <= 0):
        raise ValueError("binned kernel radii must be strictly increasing")
    if time_step == 0:
        return particle
    selector_time: float | Fraction = scaled_time
    selector_volume = float(particle.volume[0])
    if direct is None:
        selector_time, selector_volume = _binned_time_volume(
            time_step, float(weights[0]), selector_volume, scaled_time
        )
    pairs = step_fn(
        particle_radius=active_radii,
        kernel=kernel,
        kernel_radius=radii,
        volume=selector_volume,
        time_step=selector_time,
        random_generator=strategy.random_generator,
        kernel_index_func=direct,
        **mode_kwargs,
    )
    _merge(particle, active, pairs, extension_fields)
    return particle


_NATIVE_CALL_KERNEL = _call_strategy_kernel
_NATIVE_NET_RATE = net_rate_native
