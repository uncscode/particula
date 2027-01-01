"""Private CPU batch staging shared by native runnable implementations."""

from collections.abc import Collection
from copy import copy
from numbers import Integral, Real
from typing import Any

import numpy as np

from particula._array_validation import validate_writable_arrays
from particula.aerosol import Aerosol
from particula.aerosol_validation import validate_aerosol_structure
from particula.gas import GasData
from particula.particles import ParticleData
from particula.particles.bulk_particle_data import BulkLayout, BulkParticleData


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
    bulk = isinstance(p, BulkParticleData)
    if bulk:
        result = {
            "particles.volume": p.volume,
            "particles.dry_air_mass": p.dry_air_mass,
        }
        for (field, category), values in p.values.items():
            result[f"particles.values.{field}.{category}"] = values
    else:
        result = {
            "particles.masses": p.masses,
            "particles.population": p.population,
            "particles.charge": p.charge,
            "particles.volume": p.volume,
            "particles.density": p.density,
        }
    result.update(
        {
            "gas.concentration": g.concentration,
            "gas.molar_mass": g.molar_mass,
            "gas.partitioning": g.partitioning,
            "environment.temperature": e.temperature,
            "environment.pressure": e.pressure,
            "environment.saturation_ratio": e.saturation_ratio,
        }
    )
    if not bulk and p.radius_grid is not None:
        result["particles.radius_grid"] = p.radius_grid
    result.update(aerosol.fields.items())
    result.update(aerosol.fields.transaction_arrays())
    return result


def require_layout(aerosol, bulk_layout=None):
    """Keep bulk storage opt-in, including for consumers of validate()."""
    particles = getattr(aerosol, "particles", None)
    if isinstance(particles, BulkParticleData):
        if type(bulk_layout) is not BulkLayout:
            raise NotImplementedError(
                "this operation does not accept bulk_moment"
            )
        if particles.layout != bulk_layout:
            raise ValueError("incompatible bulk layout")
    elif bulk_layout is not None:
        raise ValueError("bulk process requires bulk_moment storage")


def _validate_bulk(aerosol, fields, writers):
    """Check ordered gas lanes and writable targets before copying a batch."""
    if tuple(aerosol.gas.name) != aerosol._bulk_gas_names:
        raise ValueError("bulk gas order changed since binding")
    if len(set(writers)) != len(writers):
        raise ValueError("duplicate bulk writer")
    for name in writers:
        if name not in fields or name in ("gas.molar_mass", "gas.partitioning"):
            raise ValueError(f"unsupported bulk writer {name}")
    for name, value in fields.items():
        if name.startswith(("gas.", "environment.")):
            dtype = np.bool_ if name == "gas.partitioning" else np.float64
            if type(value) is not np.ndarray or value.dtype != dtype:
                raise ValueError(f"{name} requires {np.dtype(dtype)} storage")
    gas = aerosol.gas
    if (
        not np.all(np.isfinite(gas.molar_mass))
        or np.any(gas.molar_mass <= 0)
        or not np.all(np.isfinite(gas.concentration))
        or np.any(gas.concentration < 0)
    ):
        raise ValueError("invalid bulk gas state")


def validate(
    aerosol: Aerosol[Any],
    writers: Collection[str] = (),
    *,
    bulk_layout: BulkLayout | None = None,
) -> None:
    """Validate CPU batch storage before staging a process update.

    Args:
        aerosol: Native CPU aerosol whose owned arrays may receive updates.
        writers: Names of destination arrays that must be writable and
            independent.
        bulk_layout: Exact layout accepted by a direct bulk process. Other
            callers remain restricted to ordinary particle arrays.

    Raises:
        TypeError: The aggregate is not a native Aerosol.
        ValueError: A population, environment, extension layout or write target
            is invalid.
        NotImplementedError: The batch driver lacks a compatible adapter.
    """
    if not isinstance(aerosol, Aerosol):
        raise TypeError("CPU runnables require a native Aerosol")
    from particula.particles.statistical_particle_data import (
        _reject_statistical_dynamics,
    )

    require_layout(aerosol, bulk_layout)
    _reject_statistical_dynamics(aerosol.particles, "CPU dynamics")
    validate_aerosol_structure(
        aerosol.particles, aerosol.gas, aerosol.environment
    )
    aerosol.particles.validate_representation()
    aerosol.environment.__post_init__()
    from particula.extension_fields import field_dimensions

    fields = arrays(aerosol)
    bulk = isinstance(aerosol.particles, BulkParticleData)
    if bulk:
        _validate_bulk(aerosol, fields, writers)
    aerosol.fields.validate_layout(
        field_dimensions(aerosol.particles, aerosol.gas),
        aerosol.particles.distribution_type,
        None if bulk else aerosol.particles.population > 0,
    )
    validate_writable_arrays(fields, writers)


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
    if isinstance(p, BulkParticleData):
        particles = p._box_view(row)
    else:
        particles = ParticleData(
            masses=p.masses[row],
            population=p.population[row],
            charge=p.charge[row],
            density=p.density,
            volume=p.volume[row],
            distribution_type=p.distribution_type,
            radius_grid=p.radius_grid,
        )
    return Aerosol(
        particles=particles,
        gas=GasData(
            name=g.name,
            molar_mass=g.molar_mass,
            concentration=g.concentration[row],
            partitioning=g.partitioning,
        ),
        environment=environment,
        fields=aerosol.fields.box_view(box),
    )


def _bulk_storage(state):
    """List containers and arrays that must stay bound to the same storage."""
    return (
        state.particles,
        state.gas,
        state.environment,
        state.fields,
        *arrays(state).values(),
    )


def bulk_bindings(state):
    """Retain storage identities and the ordered gas schema before a hook."""
    if not isinstance(state.particles, BulkParticleData):
        return None
    # Concentrations write through a row slice, but a hook can replace the
    # view's name list without changing the parent gas container.
    gas = state.gas
    return (
        _bulk_storage(state),
        tuple(gas.name),
        gas.molar_mass.copy(),
        gas.partitioning.copy(),
    )


def check_bulk_bindings(state, retained):
    """Reject disconnected writes and changes in the meaning of a gas lane."""
    if retained is None:
        return
    if not isinstance(state.particles, BulkParticleData):
        raise ValueError("bulk hook replaced storage")
    storage, names, molar_mass, partitioning = retained
    current = _bulk_storage(state)
    if len(current) != len(storage) or any(
        old is not new for old, new in zip(storage, current, strict=True)
    ):
        raise ValueError("bulk hook replaced storage")
    gas = state.gas
    if not isinstance(gas.name, list) or tuple(gas.name) != names:
        raise ValueError("bulk hook changed gas order")
    for old, new in (
        (molar_mass, gas.molar_mass),
        (partitioning, gas.partitioning),
    ):
        if old.dtype != new.dtype or not np.array_equal(old, new):
            raise ValueError("bulk hook changed gas metadata")


def _check_bulk_publication(aerosol, candidate, writers, original, staged):
    """Validate the entire result and exclude undeclared partial updates."""
    layout = aerosol.particles.layout
    validate(aerosol, writers, bulk_layout=layout)
    validate(candidate, writers, bulk_layout=layout)
    if (
        aerosol.gas.name != candidate.gas.name
        or aerosol.fields.specs != candidate.fields.specs
        or original.keys() != staged.keys()
    ):
        raise ValueError("bulk publication changed the batch schema")
    for name, value in staged.items():
        if (
            value.shape != original[name].shape
            or value.dtype != original[name].dtype
        ):
            raise ValueError(f"bulk publication changed {name} storage")
        if name not in writers and not np.array_equal(value, original[name]):
            raise ValueError(f"undeclared change to {name}")


def publish(aerosol, candidate, writers):
    """Publish selected fields by identity with rollback on write failure."""
    original, staged = arrays(aerosol), arrays(candidate)
    if isinstance(aerosol.particles, BulkParticleData):
        _check_bulk_publication(aerosol, candidate, writers, original, staged)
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
