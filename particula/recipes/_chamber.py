"""Ordered discrete CPU chamber steps and their per-air-volume budgets."""

import numpy as np

from particula._json import _integer, _keys
from particula.dynamics import WallLoss, WallLossFactory
from particula.dynamics.wall_loss.wall_loss_factories import SPHERICAL_V1
from particula.execution.analysis_io import _WALL_OBSERVABLES
from particula.execution.recording import Recorder
from particula.recipes.registry import BROWNIAN_V1


def bind_chamber(processes):
    """Check process order and bind wall setters without building a strategy."""
    if (
        not isinstance(processes, list)
        or len(processes) != 2
        or not all(isinstance(item, dict) for item in processes)
        or processes[0].get("operation") != BROWNIAN_V1.operation
        or processes[1].get("operation") != SPHERICAL_V1.operation
    ):
        raise ValueError(
            "processes must be coagulation.brownian then wall_loss.spherical"
        )
    wall = processes[1]
    _keys(
        wall,
        "processes[1]",
        ("operation", "version", "parameters"),
        ("sub_steps",),
    )
    if wall["version"] != SPHERICAL_V1.version:
        raise ValueError("unsupported processes[1].version")
    wall["sub_steps"] = _integer(
        wall.get("sub_steps", 1), "processes[1].sub_steps", 1
    )
    wall["parameters"] = SPHERICAL_V1.bind(
        wall["parameters"], path="processes[1].parameters"
    )


def include_budget(fields):
    """Record both airborne totals and diagnostics at every observation."""
    for name in ("number_density", "particle_mass_density", *_WALL_OBSERVABLES):
        if name not in fields:
            fields.append(name)


def build_wall(process):
    """Construct the factory-bound native runnable only after admission."""
    strategy = WallLossFactory().get_strategy(
        SPHERICAL_V1.builder_key, process["parameters"]
    )
    return WallLoss(strategy)


class ChamberRecorder(Recorder):
    """Accumulate only wall losses between complete outer observations."""

    def __init__(self, fields, *, max_records, max_bytes):
        # One box and material. Reserve three float64 values per row,
        # including the residual derived when the arrays are assembled.
        native = [name for name in fields if name not in _WALL_OBSERVABLES]
        super().__init__(
            native,
            max_records=max_records,
            max_bytes=max_bytes - 8 * len(_WALL_OBSERVABLES) * max_records,
        )
        self.number = 0.0
        self.mass = 0.0
        self.deposits: list[tuple[float, float]] = []

    def accumulate(self, particles, before):
        """Measure removed counts per bin at fixed particle mass and volume."""
        removed = before[0] - particles.population[0]
        self.number += removed.sum() / particles.volume[0]
        self.mass += (
            removed * particles.masses[0, :, 0]
        ).sum() / particles.volume[0]

    def record(self, time, state):
        """Retain cumulative losses only alongside accepted native rows."""
        previous = self.last_time
        super().record(time, state)
        if previous != self.last_time:
            self.deposits.append((self.number, self.mass))

    @property
    def metadata(self):
        """Extend the detached native metadata with the wall budget axes."""
        metadata = super().metadata
        if metadata is not None:
            for name, (unit, axes) in _WALL_OBSERVABLES.items():
                metadata["observables"][name] = {
                    "unit": unit,
                    "axes": ["time", *axes],
                }
        return metadata

    def arrays(self):
        """Return the budget and signed mass discrepancy at recorded times."""
        result = super().arrays()
        number, mass = np.array(self.deposits).T
        airborne = result["particle_mass_density"]
        result["deposited_number_density"] = number[:, None]
        result["deposited_mass_density"] = mass[:, None, None]
        result["mass_closure_residual"] = (
            airborne + mass[:, None, None] - airborne[0]
        )
        return result
