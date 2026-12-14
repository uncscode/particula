"""Expand explicit parameter rows without stepping or scheduling physics."""

import hashlib
import json
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from particula.execution.archive import _json_bytes
from particula.recipes._validation import _document, _integer, _keys, _number
from particula.recipes.aerosol import _read_input
from particula.recipes.registry import ISOTHERMAL, simulation_schema
from particula.recipes.simulation import _resolve_bound, _validate

_MAX_CASES = 256
_MAX_OUTPUT = 256 * 1024**2
_MAX_SEED = 2**32 - 1


@dataclass(frozen=True)
class SweepCase:
    """One replayable v1 simulation and its separate sweep assignment.

    Attributes:
        case_id: SHA-256 of the version, matrix seed and simulation digest.
        seed: First 64 bits of the case ID as an unsigned integer. Reserved
            for stream assignment. Deterministic simulations consume no RNG.
        recipe_json: Standalone input to run_simulation.
        simulation_sha256: Expected scientific identity including aerosol.
        output_bytes: Estimated numeric history size in bytes.
    """

    case_id: str
    seed: int
    recipe_json: str
    simulation_sha256: str
    output_bytes: int


@dataclass(frozen=True)
class ResolvedSweep:
    """Ordered immutable cases and their total numeric output in bytes."""

    cases: tuple[SweepCase, ...]
    output_bytes: int


def _row_schema(operation):
    properties = {
        "time_step": {"type": "number", "exclusiveMinimum": 0},
        "time_step_units": {"const": "s"},
        "steps": {"type": "integer", "minimum": 1, "maximum": 1000000},
    }
    row = {
        "type": "object",
        "additionalProperties": False,
        "required": list(properties),
        "properties": properties,
    }
    if operation == ISOTHERMAL:
        process = simulation_schema(operation)["properties"]["processes"][
            "items"
        ]
        params = process["properties"]["parameters"]["properties"]
        names = ["diffusion_coefficient", "diffusion_coefficient_units"]
        properties.update({name: params[name] for name in names})
        row["dependentRequired"] = {names[0]: [names[1]], names[1]: [names[0]]}
    return row


def sweep_schema() -> dict:
    """Return the installed v1 matrix schema with operation-specific rows.

    Use expand_sweep for scientific validity, distinct cases and output limits.
    """
    branches = []
    for base in simulation_schema()["oneOf"]:
        process = base["properties"]["processes"]["items"]
        operation = process["properties"]["operation"]["const"]
        branches.append(
            {
                "properties": {
                    "base": base,
                    "rows": {"items": _row_schema(operation)},
                }
            }
        )
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Particula sweep v1",
        "type": "object",
        "additionalProperties": False,
        "required": ["kind", "schema_version", "base", "root_seed", "rows"],
        "properties": {
            "schema_version": {"const": "1"},
            "kind": {"const": "sweep"},
            "base": {"type": "object"},
            "root_seed": {
                "type": "integer",
                "minimum": 0,
                "maximum": _MAX_SEED,
            },
            "rows": {
                "type": "array",
                "minItems": 1,
                "maxItems": _MAX_CASES,
                "uniqueItems": True,
            },
        },
        "oneOf": branches,
    }


def _apply_row(base, row, index):
    path = f"rows[{index}]"
    config = deepcopy(base)
    process = config["processes"][0]
    diffusion = ("diffusion_coefficient", "diffusion_coefficient_units")
    optional = diffusion if process["operation"] == ISOTHERMAL else ()
    _keys(row, path, ("time_step", "time_step_units", "steps"), optional)
    if row["time_step_units"] != "s":
        raise ValueError(f"{path}.time_step_units must be s")
    config["integration"].update(
        time_step_s=_number(row["time_step"], f"{path}.time_step"),
        steps=row["steps"],
    )
    if any(key in row for key in diffusion):
        if not all(key in row for key in diffusion):
            raise ValueError(f"{path} requires diffusion_coefficient and units")
        process["parameters"].update({key: row[key] for key in diffusion})
    config, indices = _validate(config)
    # Preserve ordinary Unicode. Escape isolated UTF-16 surrogates so even
    # names supplied as JSON escapes survive a UTF-8 file round trip.
    source = (
        json.dumps(
            config,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        .encode("utf-8", errors="backslashreplace")
        .decode("utf-8")
    )
    if len(source) > 65536:
        raise ValueError(f"rows[{index}] exceeds simulation text limit")
    return config, indices, source


def expand_sweep(
    recipe: str | bytes,
    *,
    aerosol: str | Path,
    max_cases: int = _MAX_CASES,
    max_output_bytes: int = _MAX_OUTPUT,
) -> ResolvedSweep:
    """Validate the entire matrix and return standalone cases without running.

    Args:
        recipe: Sweep v1 JSON, at most 65,536 characters or bytes. Each
            row sets step count and duration in seconds. Water rows may
            also specify diffusivity in m²/s.
        aerosol: Shared aerosol v1 path, read once for all cases.
        max_cases: Positive admission limit up to 256 cases.
        max_output_bytes: Positive aggregate numeric history limit up to
            256 MiB, excluding solver workspace, metadata and copies.

    Raises:
        ValueError: On unsupported inputs, duplicate scientific cases,
            seed collisions or estimates outside the requested limits.
        OSError: If the aerosol cannot be read.
    """
    matrix = _document(recipe, "sweep")
    _keys(
        matrix, "sweep", ("kind", "schema_version", "base", "root_seed", "rows")
    )
    if matrix["kind"] != "sweep" or matrix["schema_version"] != "1":
        raise ValueError("expected sweep schema_version 1")
    limit = _integer(max_cases, "max_cases", _MAX_CASES)
    budget = _integer(max_output_bytes, "max_output_bytes", _MAX_OUTPUT)
    seed = _integer(matrix["root_seed"], "root_seed", _MAX_SEED, minimum=0)
    rows = matrix["rows"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= limit:
        raise ValueError(f"rows requires 1 to {limit} cases")
    base = matrix["base"]
    # Validate even the settings that rows replace. Keep raw Decimal tokens
    # for exact integer checks on each independently expanded document.
    _validate(deepcopy(base))
    # Validate every row before reading the shared archive. Keep schedules
    # as ranges until the bound case passes its numeric history limit.
    prepared = deque(_apply_row(base, row, i) for i, row in enumerate(rows))
    if len({source for _, _, source in prepared}) != len(rows):
        raise ValueError("duplicate sweep case")
    binding = _read_input(aerosol)
    cases = []
    seeds: set[int] = set()
    total = 0
    for index in range(len(rows)):
        # Release each expanded schedule before resolving the next case.
        config, indices, source = prepared.popleft()
        plan = _resolve_bound(config, indices, binding)
        total += plan.output_bytes
        if total > budget:
            raise ValueError("sweep exceeds max_output_bytes")
        case_id = hashlib.sha256(
            _json_bytes(["sweep-v1", seed, plan.sha256])
        ).hexdigest()
        assignment = int(case_id[:16], 16)
        if assignment in seeds:
            raise ValueError(f"rows[{index}] duplicate case or seed collision")
        seeds.add(assignment)
        cases.append(
            SweepCase(
                case_id, assignment, source, plan.sha256, plan.output_bytes
            )
        )
    return ResolvedSweep(tuple(cases), total)
