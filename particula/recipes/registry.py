"""Closed registry for offline simulation discovery and factory dispatch."""

import json
from copy import deepcopy
from importlib.resources import files

from particula.dynamics import Coagulation, CoagulationFactory
from particula.execution.recording import OBSERVABLES
from particula.recipes.aerosol import _AXES, _UNITS

# Only reviewed factory names are executable. No recipe supplies a class.
_FACTORIES = {("coagulation.brownian", "1"): (CoagulationFactory, "brownian")}
_FIELDS = (
    "number_density",
    "particle_mass_density",
    "volume",
    "particle_population",
    "particle_masses",
)


def simulation_schema() -> dict:
    """Return a fresh copy of the installed simulation v1 JSON Schema.

    The schema describes JSON structure. Use resolve_simulation to
    check the input binding, physical state and numerical limits as well.
    """
    resource = files("particula.recipes").joinpath("simulation-v1.schema.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def operation_catalog(execution_mode: str = "cpu_native") -> list[dict]:
    """Describe installed operations for a particular execution mode.

    Args:
        execution_mode: Only native NumPy CPU execution is available in v1.

    Returns:
        Detached JSON records with operation, version, input and observable
        axes and units, and parameter schemas. Unsupported modes return [].
    """
    if execution_mode != "cpu_native":
        return []
    properties = simulation_schema()["properties"]
    return [
        {
            "operation": operation,
            "version": version,
            "execution_mode": execution_mode,
            "distribution_type": "discrete",
            "initial_state": {
                "role": "aerosol",
                "schema_version": "1",
                "units": dict(_UNITS),
                "axes": deepcopy(_AXES),
                "box": 1,
                "material": 1,
                "slot": [4, 1024],
                "gas": [1, 128],
            },
            "process": properties["processes"]["items"],
            "integration": properties["integration"],
            "observations": properties["observations"],
            "fields": {
                name: {
                    "unit": OBSERVABLES[name][1],
                    "axes": ["time", *OBSERVABLES[name][2]],
                }
                for name in _FIELDS
            },
        }
        for operation, version in _FACTORIES
    ]


def _build_process(process: dict) -> Coagulation:
    factory, name = _FACTORIES[process["operation"], process["version"]]
    strategy = factory().get_strategy(name, process["parameters"])
    return Coagulation(
        coagulation_strategy=strategy, algorithm_mode=process["algorithm_mode"]
    )
