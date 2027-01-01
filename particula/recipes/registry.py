"""Closed registry for offline simulation discovery and factory dispatch."""

import json
from copy import deepcopy
from importlib.resources import files

from particula.dynamics import Coagulation, CoagulationFactory
from particula.dynamics.coagulation.coagulation_factories import BROWNIAN_V1
from particula.execution.recording import OBSERVABLES
from particula.recipes._condensation import build_condensation
from particula.recipes.aerosol import _AXES, _UNITS

# Only reviewed factory names are executable. No recipe supplies a class.
BROWNIAN = BROWNIAN_V1.operation
ISOTHERMAL = "condensation.isothermal"


def _brownian(process, state):
    strategy = CoagulationFactory().get_strategy(
        BROWNIAN_V1.builder_key, process["parameters"]
    )
    return Coagulation(
        coagulation_strategy=strategy, algorithm_mode=process["algorithm_mode"]
    )


_FACTORIES = {
    (BROWNIAN, BROWNIAN_V1.version): _brownian,
    (ISOTHERMAL, "1"): build_condensation,
}
_FIELDS = (
    "number_density",
    "particle_mass_density",
    "volume",
    "particle_population",
    "particle_masses",
)


def _schema(name):
    resource = files("particula.recipes").joinpath(f"{name}-v1.schema.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def simulation_schema(operation: str | None = None) -> dict:
    """Return a detached v1 schema for all simulations or one operation ID.

    Use resolve_simulation for input binding and numerical limits. A target
    restricted to one operation can request only that operation's schema.
    Unknown identifiers raise ValueError.
    """
    if operation is None:
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "oneOf": [simulation_schema(name) for name, _ in _FACTORIES],
        }
    if (operation, "1") not in _FACTORIES:
        raise ValueError("unsupported simulation operation")
    schema = _schema("simulation")
    if operation == ISOTHERMAL:
        properties = schema["properties"]
        properties["processes"]["items"] = _schema("isothermal")
        fields = properties["observations"]["properties"]["fields"]
        fields["items"]["enum"].append("gas_concentration")
    return schema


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

    catalog = []
    for operation, version in _FACTORIES:
        properties = simulation_schema(operation)["properties"]
        fields = properties["observations"]["properties"]["fields"]["items"][
            "enum"
        ]
        catalog.append(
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
                    for name in fields
                },
            }
        )
    return catalog


def _build_process(process, state):
    return _FACTORIES[process["operation"], process["version"]](process, state)
