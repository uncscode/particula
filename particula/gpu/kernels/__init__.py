"""Expose supported public GPU direct-kernel entry points lazily.

Import direct low-level step functions from this package:

    from particula.gpu.kernels import (
        coagulation_step_gpu,
        activate_slots_gpu,
        condensation_step_gpu,
        dilution_step_gpu,
        nucleation_step_gpu,
        resampling_step_gpu,
        wall_loss_step_gpu,
    )

Lower-level helper kernels and concrete planning records, including
``ResamplingBuffers``, remain importable only from their concrete modules.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "adaptive_coagulation_step_gpu",
    "coagulation_step_gpu",
    "sequential_resolved_step_gpu",
    "activate_slots_gpu",
    "condensation_step_gpu",
    "dilution_step_gpu",
    "nucleation_step_gpu",
    "resampling_step_gpu",
    "super_droplet_step_gpu",
    "wall_loss_step_gpu",
]

_SYMBOL_TO_MODULE = {
    "adaptive_coagulation_step_gpu": "particula.gpu.kernels.coagulation",
    "coagulation_step_gpu": "particula.gpu.kernels.coagulation",
    "sequential_resolved_step_gpu": "particula.gpu.kernels.sequential",
    "activate_slots_gpu": "particula.gpu.kernels.slot_management",
    "condensation_step_gpu": "particula.gpu.kernels.condensation",
    "dilution_step_gpu": "particula.gpu.kernels.dilution",
    "nucleation_step_gpu": "particula.gpu.kernels.nucleation",
    "resampling_step_gpu": "particula.gpu.kernels.exhaustion",
    "super_droplet_step_gpu": "particula.gpu.kernels.super_droplet",
    "wall_loss_step_gpu": "particula.gpu.kernels.wall_loss",
}


def __getattr__(name: str) -> Any:
    """Lazily resolve a supported public direct-kernel entry point.

    Args:
        name: Name of the direct GPU kernel entry point to import.

    Returns:
        The resolved callable entry point.

    Raises:
        AttributeError: If ``name`` is not a supported public entry point.
    """
    module_name = _SYMBOL_TO_MODULE.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module = import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value
