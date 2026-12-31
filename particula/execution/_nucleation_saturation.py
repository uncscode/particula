"""Resolve saturation ownership for native nucleation cycles."""

from copy import copy

import numpy as np

from particula.dynamics.condensation.condensation_strategies import (
    _native_gas_pressures,
)
from particula.dynamics.particle_process import MassCondensation, Nucleation
from particula.particles.statistical_particle_data import (
    StatisticalParticleData,
)


def nucleation_provider(processes, *, prepared=False):
    """Bind one full-gas vapor law to the precursor lanes read in this cycle."""
    sources = [
        p
        for p in processes
        if isinstance(p, Nucleation)
        and p.source_config.strategy.validity_domain.saturation is not None
    ]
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


def refresh_saturation(state, binding, process=None):
    """Refresh immediately before a source and at the cycle boundary."""
    if binding is None or (
        process is not None and not isinstance(process, Nucleation)
    ):
        return
    provider, lanes = binding
    if isinstance(state.particles, StatisticalParticleData):
        from particula.dynamics.condensation.statistical_condensation import (
            _validate_statistical_writer,
        )

        _validate_statistical_writer(state, "environment.saturation_ratio")
    else:
        from particula._cpu_batch import validate

        validate(state, ("environment.saturation_ratio",))
    gas = copy(state.gas)
    if (
        provider.species_map is None
        or provider.species_map.gas_names != tuple(gas.name)
        or lanes[-1] >= gas.n_species
    ):
        raise ValueError("saturation provider must follow full gas order")
    ratios = np.empty((gas.n_boxes, len(lanes)))
    for box, temperature in enumerate(state.environment.temperature):
        gas.concentration = state.gas.concentration[box : box + 1]
        pure, partial = _native_gas_pressures(
            provider.vapor_pressure_strategy, gas, float(temperature)
        )
        if np.any(pure[lanes] <= 0):
            raise ValueError("gated precursor needs positive vapor pressure")
        ratios[box] = partial[lanes] / pure[lanes]
    if not np.all(np.isfinite(ratios)) or np.any(ratios < 0):
        raise ValueError("invalid derived precursor saturation")
    state.environment.saturation_ratio[:, lanes] = ratios
