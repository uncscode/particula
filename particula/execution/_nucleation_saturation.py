"""Resolve saturation ownership for native nucleation cycles."""

from collections.abc import Sequence
from copy import copy

import numpy as np

from particula.aerosol_validation import validate_aerosol_structure
from particula.dynamics.condensation.condensation_strategies import (
    _native_gas_pressures,
)
from particula.dynamics.particle_process import MassCondensation, Nucleation
from particula.particles.statistical_particle_data import (
    StatisticalParticleData,
)


def _gated_source(process):
    """Return whether this leaf reads precursor saturation."""
    return (
        isinstance(process, Nucleation)
        and process.source_config.strategy.validity_domain.saturation
        is not None
    )


def nucleation_provider(processes, *, prepared=False):
    """Bind one full-gas vapor law to the precursor lanes read in this cycle."""
    sources = [p for p in processes if _gated_source(p)]
    if not sources:
        return None
    providers = [
        p.condensation_strategy
        for p in processes
        if isinstance(p, MassCondensation)
    ]
    prescribed = {p.prescribed_saturation for p in sources}
    if True in prescribed:
        if len(prescribed) > 1 or (prepared and providers):
            raise ValueError("cannot combine prescribed and derived saturation")
        return None
    if len(providers) != 1 or providers[0].vapor_pressure_strategy is None:
        raise ValueError(
            "gated nucleation requires one thermodynamic refresh provider "
            "(MassCondensation) or explicit prescribed_saturation=True"
        )
    provider = providers[0]
    lanes = sorted({p.source_config.precursor_index for p in sources})

    return provider, lanes


def _precursor_pressures(vapor, gas, box, temperature, lanes):
    """Give pressure callbacks detached inputs for just the current box."""
    row = copy(gas)
    if isinstance(vapor, Sequence):
        if len(vapor) != gas.n_species:
            raise ValueError(
                "vapor pressure strategies must follow full gas order"
            )
        # Independent laws can have different temperature domains. Delay
        # each one until its own source or the cycle boundary.
        row.name = [gas.name[i] for i in lanes]
        row.molar_mass = gas.molar_mass[lanes]
        row.partitioning = gas.partitioning[lanes]
        row.concentration = gas.concentration[box : box + 1, lanes]
        return _native_gas_pressures(
            [vapor[i] for i in lanes], row, temperature
        )
    # A single vector law expects full gas order. Give each invocation fresh
    # arrays so even an in-place edit cannot affect the next box or caller.
    row.concentration = gas.concentration[box : box + 1].copy()
    row.molar_mass = gas.molar_mass.copy()
    pure, partial = _native_gas_pressures(vapor, row, temperature)
    return pure[lanes], partial[lanes]


def _saturation_update(state, binding, process):
    """Validate original storage and compute all boxes before writing."""
    provider, lanes = binding
    if process is not None:
        lanes = [process.source_config.precursor_index]
    target = state.environment.saturation_ratio
    if isinstance(state.particles, StatisticalParticleData):
        from particula.dynamics.condensation.statistical_condensation import (
            _validate_statistical_writer,
        )

        validate_aerosol_structure(
            state.particles, state.gas, state.environment
        )
        _validate_statistical_writer(state, "environment.saturation_ratio")
    else:
        from particula._cpu_batch import validate

        validate(state, ("environment.saturation_ratio",))
    if target.dtype != np.float64:
        raise ValueError("saturation_ratio must use float64 storage")
    gas = state.gas
    if (
        provider.species_map is None
        or provider.species_map.gas_names != tuple(gas.name)
        or lanes[-1] >= gas.n_species
    ):
        raise ValueError("saturation provider must follow full gas order")
    ratios = np.empty((gas.n_boxes, len(lanes)))
    for box, temperature in enumerate(state.environment.temperature):
        pure, partial = _precursor_pressures(
            provider.vapor_pressure_strategy,
            gas,
            box,
            float(temperature),
            lanes,
        )
        if np.any(pure <= 0):
            raise ValueError("gated precursor needs positive vapor pressure")
        with np.errstate(over="ignore"):
            ratios[box] = partial / pure
    if not np.all(np.isfinite(ratios)) or np.any(ratios < 0):
        raise ValueError("invalid derived precursor saturation")
    return target, lanes, ratios


def refresh_saturation(state, binding, process=None):
    """Update a detached candidate or publish a completed cycle's ratios."""
    if binding is not None and (process is None or _gated_source(process)):
        target, lanes, ratios = _saturation_update(state, binding, process)
        target[:, lanes] = ratios


def execute_sequence_leaf(state, binding, process, interval, **options):
    """Include the in-place refresh in a plain sequence's source transaction."""
    if binding is None or not _gated_source(process):
        return process.execute(state, interval, sub_steps=1, **options)
    if not interval:
        # Resolved sources already stop after checking their configuration.
        # Statistical sources normally read the rate even for a zero step.
        if isinstance(state.particles, StatisticalParticleData):
            from particula.dynamics.nucleation.statistical_source import (
                execute_statistical_nucleation,
            )

            return execute_statistical_nucleation(
                process,
                state,
                interval,
                1,
                options.get("context"),
                options.get("time", 0.0),
                defer_saturation=True,
            )
        return process.execute(state, interval, sub_steps=1, **options)
    target, lanes, ratios = _saturation_update(state, binding, process)
    previous = target[:, lanes]  # Advanced indexing copies only gated columns.
    target[:, lanes] = ratios
    try:
        return process.execute(state, interval, sub_steps=1, **options)
    except BaseException:
        target[:, lanes] = previous
        raise
