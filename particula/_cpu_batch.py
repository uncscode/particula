"""Private CPU batch staging shared by native runnable implementations."""

from copy import copy
from numbers import Integral, Real

import numpy as np

from particula._array_validation import validate_writable_arrays
from particula.aerosol import Aerosol
from particula.aerosol_validation import validate_aerosol_structure
from particula.gas import GasData
from particula.particles import ParticleData


def duration(time_step, sub_steps):
    """Validate scalar controls before allocating or evaluating state."""
    if (
        isinstance(sub_steps, (bool, np.bool_))
        or not isinstance(sub_steps, Integral)
        or sub_steps <= 0
    ):
        raise ValueError("sub_steps must be a positive integer")
    if np.ma.is_masked(time_step):
        raise ValueError("time_step cannot be masked")
    value = np.asarray(time_step)
    if value.ndim != 0:
        raise ValueError("time_step must be a finite nonnegative scalar")
    if isinstance(time_step, (bool, np.bool_)) or value.dtype.kind == "b":
        raise TypeError("time_step must be numeric, not boolean")
    if value.dtype.kind == "m" or (
        not isinstance(time_step, Real) and value.dtype.kind not in "iuf"
    ):
        raise TypeError("time_step must be numeric and real")
    if not np.isfinite(value) or value < 0:
        raise ValueError("time_step must be finite and nonnegative")
    result = float(time_step) / int(sub_steps)
    if not np.isfinite(result) or (value > 0 and result == 0):
        raise ValueError("time_step outside numeric range")
    return result


def require_no_gas_budget(aerosol, *, prepared=False):
    """Exclude schedulers that cannot advance a registered chemistry clock."""
    if (
        isinstance(aerosol, Aerosol)
        and "gas_chemistry.time" in aerosol.fields.specs
    ):
        if prepared:
            raise NotImplementedError("gas budgets require native CPU execute")
        raise ValueError(
            "registered gas budget requires its GasChemistry owner"
        )


def arrays(aerosol):
    """List stored numeric arrays in a stable ownership order."""
    p, g, e = aerosol.particles, aerosol.gas, aerosol.environment
    result = {
        "particles.masses": p.masses,
        "particles.population": p.population,
        "particles.charge": p.charge,
        "particles.volume": p.volume,
        "particles.density": p.density,
        "gas.concentration": g.concentration,
        "gas.molar_mass": g.molar_mass,
        "gas.partitioning": g.partitioning,
        "environment.temperature": e.temperature,
        "environment.pressure": e.pressure,
        "environment.saturation_ratio": e.saturation_ratio,
    }
    if p.radius_grid is not None:
        result["particles.radius_grid"] = p.radius_grid
    result.update(aerosol.fields.items())
    result.update(aerosol.fields.transaction_arrays())
    return result


def validate(aerosol, writers=()):
    """Validate CPU batch storage before staging a process update.

    Args:
        aerosol: Native CPU aerosol whose owned arrays may receive updates.
        writers: Names of destination arrays that must be writable and
            independent.

    Raises:
        TypeError: The aggregate is not a native Aerosol.
        ValueError: A population, environment, extension layout or write target
            is invalid.
        NotImplementedError: Statistical storage has no CPU batch dynamics
            implementation.
    """
    if not isinstance(aerosol, Aerosol):
        raise TypeError("CPU runnables require a native Aerosol")
    from particula.particles.statistical_particle_data import (
        _reject_statistical_dynamics,
    )

    _reject_statistical_dynamics(aerosol.particles, "CPU dynamics")
    validate_aerosol_structure(
        aerosol.particles, aerosol.gas, aerosol.environment
    )
    aerosol.particles.validate_representation()
    aerosol.environment.__post_init__()
    from particula.extension_fields import field_dimensions

    aerosol.fields.validate_layout(
        field_dimensions(aerosol.particles, aerosol.gas),
        aerosol.particles.distribution_type,
        aerosol.particles.population > 0,
    )
    validate_writable_arrays(arrays(aerosol), writers)


def detached(aerosol):
    """Stage independent containers preserving population metadata."""
    return Aerosol(
        particles=aerosol.particles.copy(),
        gas=aerosol.gas.copy(),
        environment=aerosol.environment.copy(),
        fields=aerosol.fields.copy(),
    )


def box_view(aerosol, box):
    """Expose one staged box through existing native container types."""
    p, g, e = aerosol.particles, aerosol.gas, aerosol.environment
    row = slice(box, box + 1)
    # EnvironmentData's public constructor deliberately copies. A private
    # carrier must instead write through to this detached candidate only.
    environment = copy(e)
    environment.temperature = e.temperature[row]
    environment.pressure = e.pressure[row]
    environment.saturation_ratio = e.saturation_ratio[row]
    return Aerosol(
        particles=ParticleData(
            masses=p.masses[row],
            population=p.population[row],
            charge=p.charge[row],
            density=p.density,
            volume=p.volume[row],
            distribution_type=p.distribution_type,
            radius_grid=p.radius_grid,
        ),
        gas=GasData(
            name=g.name,
            molar_mass=g.molar_mass,
            concentration=g.concentration[row],
            partitioning=g.partitioning,
        ),
        environment=environment,
        fields=aerosol.fields.box_view(box),
    )


def publish(aerosol, candidate, writers):
    """Publish selected fields by identity with rollback on write failure."""
    original, staged = arrays(aerosol), arrays(candidate)
    snapshots = {name: original[name].copy() for name in writers}
    written = []
    try:
        for name in writers:
            written.append(name)
            np.copyto(original[name], staged[name])
    except Exception:
        for name in reversed(written):
            original[name][...] = snapshots[name]
        raise
