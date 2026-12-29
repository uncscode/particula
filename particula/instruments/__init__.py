"""Read and interpret instrument measurements."""

from importlib import import_module
from typing import TYPE_CHECKING

from particula.instruments.arm_aerosol_catalog import (
    ARM_AEROSOL_INSTRUMENTS,
    ArmAerosolInstrument,
)
from particula.instruments.arm_met import (
    arm_environment_from_fields,
    read_arm_environment,
)
from particula.instruments.frozen_wells import (
    ImmersionActivity,
    infer_immersion_activity,
)

if TYPE_CHECKING:
    from particula.instruments.arm_aerosol import read_arm_aerosol
    from particula.instruments.atom_amp import read_atom_amp
    from particula.instruments.earthdata_flight import read_earthdata_flight
    from particula.instruments.instrument import Instrument
    from particula.instruments.mobility_sizer import (
        MobilitySizer,
        read_mobility_sizer,
    )
    from particula.instruments.particle_counter import (
        ParticleCounter,
        read_particle_counter,
    )

# These profiled readers use the optional data extra. ARM MET uses only
# base dependencies, including when accessed through the compatibility API.
_PROFILED_READERS = {
    "read_arm_aerosol": "arm_aerosol",
    "read_atom_amp": "atom_amp",
    "read_earthdata_flight": "earthdata_flight",
    "Instrument": "instrument",
    "MobilitySizer": "mobility_sizer",
    "ParticleCounter": "particle_counter",
    "read_mobility_sizer": "mobility_sizer",
    "read_particle_counter": "particle_counter",
}


def __getattr__(name: str):
    """Import an instrument reader on first access and cache the export."""
    if name not in _PROFILED_READERS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f"{__name__}.{_PROFILED_READERS[name]}")
    value = getattr(module, name)
    globals()[name] = value
    return value


__all__ = [
    "ARM_AEROSOL_INSTRUMENTS",
    "ArmAerosolInstrument",
    "read_arm_aerosol",
    "read_atom_amp",
    "read_earthdata_flight",
    "ImmersionActivity",
    "infer_immersion_activity",
    "Instrument",
    "MobilitySizer",
    "ParticleCounter",
    "arm_environment_from_fields",
    "read_arm_environment",
    "read_mobility_sizer",
    "read_particle_counter",
]
