"""Resolve deterministic CPU recipes and record native runs."""

import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from uuid import uuid4

import numpy as np

from particula import Aerosol
from particula._json import _document, _integer, _keys
from particula.citations import _collection
from particula.dynamics.coagulation.brownian_kernel import (
    _get_brownian_transport,
)
from particula.execution.analysis_io import (
    AnalysisResult,
    load_analysis,
    save_analysis,
)
from particula.execution.archive import _json_bytes
from particula.execution.recording import Recorder
from particula.recipes import _citations
from particula.recipes._chamber import (
    ChamberRecorder,
    bind_chamber,
    build_wall,
    chamber_source,
    check_wall,
    include_budget,
)
from particula.recipes._condensation import (
    advance_water,
    check_water,
    inventory,
    validate_parameters,
)
from particula.recipes.aerosol import _UNITS, _metadata, _read_input
from particula.recipes.registry import (
    _FACTORIES,
    _FIELDS,
    BROWNIAN_V1,
    ISOTHERMAL,
    _build_process,
    _schema,
)

_MAX_HISTORY_BYTES = 64 * 1024**2


@dataclass(frozen=True)
class ResolvedSimulation:
    """Describe a validated run without constructing a process.

    Attributes:
        canonical_json: Sorted compact JSON with defaults, SI units,
            input identities and the physical observation schedule.
        sha256: Hex digest of the canonical UTF-8 bytes.
        state_bytes: Native initial-state array bytes.
        output_bytes: Retained numeric history bytes including times and
            volume. Neither estimate includes solver workspace or copies.
        total_substeps: Steps times the sum of the process substep counts.
        slot_pair_steps: Zero for condensation. For Brownian coagulation,
            the squared bin count times the total number of Brownian
            substeps across all steps. This measures dense pair scaling,
            independent of observation frequency. Actual arithmetic depends
            on the algorithm and state.
        wall_slot_steps: Bin count times wall updates, zero for v1.
    """

    canonical_json: str
    sha256: str
    state_bytes: int
    output_bytes: int
    total_substeps: int
    slot_pair_steps: int
    wall_slot_steps: int = 0


def _bind_first(process):
    _keys(
        process,
        "processes[0]",
        ("operation", "version", "parameters"),
        ("algorithm_mode", "sub_steps"),
    )
    operation, version = process["operation"], process["version"]
    if (
        not isinstance(operation, str)
        or not isinstance(version, str)
        or (operation, version) not in _FACTORIES
    ):
        raise ValueError("unsupported processes[0].operation or version")
    parameters = process["parameters"]
    if operation == ISOTHERMAL:
        validate_parameters(
            parameters, _schema("isothermal")["properties"]["parameters"]
        )
        if process.setdefault("algorithm_mode", "reference") != "reference":
            raise ValueError("unsupported processes[0].algorithm_mode")
    else:
        process["parameters"] = BROWNIAN_V1.bind(
            parameters, path="processes[0].parameters"
        )
        if process.setdefault("algorithm_mode", "optimized") not in (
            "optimized",
            "reference",
        ):
            raise ValueError("unsupported processes[0].algorithm_mode")
    process["sub_steps"] = _integer(
        process.get("sub_steps", 1), "processes[0].sub_steps", 10_000
    )


def _integration(settings, sub_steps):
    _keys(settings, "integration", ("time_step_s", "steps"), ("root_seed",))
    if settings.setdefault("root_seed", None) is not None:
        raise ValueError("integration.root_seed must be null")
    steps = _integer(settings["steps"], "integration.steps")
    dt = settings["time_step_s"]
    if isinstance(dt, Decimal):
        dt = float(dt)
    if (
        type(dt) not in (int, float)
        or not 0 < dt <= sys.float_info.max
        or not math.isfinite(float(dt) * steps)
        or dt / sub_steps == 0
    ):
        raise ValueError(
            "integration.time_step_s requires finite positive duration"
        )
    settings.update(time_step_s=float(dt), steps=steps)


def _observations(obs, steps, operation):
    allowed = _FIELDS + (
        ("gas_concentration",) if operation == ISOTHERMAL else ()
    )
    _keys(obs, "observations", ("every_steps", "fields"))
    fields = obs["fields"]
    if (
        not isinstance(fields, list)
        or not fields
        or any(name not in allowed for name in fields)
        or len(set(fields)) != len(fields)
    ):
        raise ValueError("observations.fields requires unique supported names")
    if "volume" not in fields:
        fields.append("volume")
    stride = _integer(obs["every_steps"], "observations.every_steps")
    obs["every_steps"] = stride
    indices = range(0, steps, stride)
    if len(indices) + 1 > 100_000:
        raise ValueError("observations.every_steps exceeds 100000 record limit")
    return indices


def _validate(config, *, allow_ordered=False):
    header = {
        "schema_version": "1",
        "kind": "simulation",
        "initial_state": "aerosol",
        "execution_mode": "cpu_native",
    }
    _keys(
        config,
        "simulation",
        (*header, "processes", "integration", "observations"),
    )
    ordered = allow_ordered and config["schema_version"] == "2"
    if ordered:
        header["schema_version"] = "2"
    elif allow_ordered and config["schema_version"] != "1":
        raise ValueError("schema_version must be 1 or 2")
    for key, expected in header.items():
        if config[key] != expected:
            raise ValueError(f"{key} must be {expected}")
    processes = config["processes"]
    if ordered:
        bind_chamber(processes)
    elif not isinstance(processes, list) or len(processes) != 1:
        raise ValueError("processes must contain exactly one operation")
    _bind_first(processes[0])
    settings = config["integration"]
    _integration(settings, config["processes"][0]["sub_steps"])
    indices = _observations(
        config["observations"],
        settings["steps"],
        config["processes"][0]["operation"],
    )
    if ordered:
        include_budget(config["observations"]["fields"])
    return config, indices


def _check_transport(state: Aerosol) -> None:
    """Check the common per-bin Brownian inputs without a pair matrix."""
    particles = state.particles
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            diffusion, length, speed = _get_brownian_transport(
                particles.radii[0],
                particles.total_mass[0],
                state.environment.temperature[0],
                state.environment.pressure[0],
            )
    except (ArithmeticError, ValueError) as error:
        raise ValueError(
            "Brownian transport out of range for aerosol.temperature, "
            "pressure or particle grid"
        ) from error
    if (
        not np.isfinite((diffusion, length, speed)).all()
        or np.any(diffusion <= 0)
        or np.any(speed <= 0)
    ):
        raise ValueError(
            "invalid Brownian transport for aerosol.temperature, "
            "pressure or particle grid"
        )


def _resolve(
    recipe: str | bytes,
    aerosol: str | Path,
    required_operation: str | None = None,
    allow_ordered: bool = True,
) -> tuple[ResolvedSimulation, Aerosol]:
    config, indices = _validate(
        _document(recipe, "simulation"), allow_ordered=allow_ordered
    )
    if required_operation is not None:
        if len(config["processes"]) != 1:
            raise ValueError("required_operation excludes ordered recipes")
        if config["processes"][0]["operation"] != required_operation:
            raise ValueError("unsupported processes[0].operation or version")
    binding = _read_input(aerosol)
    return _resolve_bound(config, indices, binding), binding[0]


def _history_bytes(state: Aerosol, obs: dict, indices: range) -> int:
    """Bound numeric storage for the scheduled observations plus final time."""
    slots = state.particles.n_particles
    widths = {
        "particle_population": slots,
        "particle_masses": slots,
        "gas_concentration": len(state.gas.name),
    }
    width = 1 + sum(widths.get(name, 1) for name in obs["fields"])
    return _bounded_history_bytes(8 * width * (len(indices) + 1))


def _bounded_history_bytes(output_bytes: int) -> int:
    """Apply the same limit to planned and recorded numeric payloads."""
    if output_bytes > _MAX_HISTORY_BYTES:
        raise ValueError("observations exceed 64 MiB numeric history limit")
    return output_bytes


def _complete_config(config, indices, digest):
    """Bind the input and derive the schedule, including the final step."""
    settings = config["integration"]
    config["observations"]["times_s"] = [
        i * settings["time_step_s"] for i in (*indices, settings["steps"])
    ]
    config["inputs"] = {
        "aerosol": {"schema_version": "1", "sha256": digest, "units": _UNITS}
    }
    config["forcing"] = None


def _check_chamber_provenance(metadata, arrays):
    """Rebind archived v2 controls without loading state or building solvers."""
    _bounded_history_bytes(sum(array.nbytes for array in arrays.values()))
    science = metadata["science"]
    _metadata(science["gas_names"], science["dimensions"]["slot"])
    canonical = _json_bytes(metadata["configuration"])
    source = metadata["source_identity"]
    digest = source["aerosol_sha256"]
    if (
        "source_analysis_version" in metadata
        or set(source) != {"aerosol_sha256", "simulation_sha256"}
        or not re.fullmatch("[0-9a-f]{64}", digest)
        or source["simulation_sha256"] != hashlib.sha256(canonical).hexdigest()
    ):
        raise ValueError("invalid chamber identity")
    raw = chamber_source(json.loads(canonical))
    config, indices = _validate(raw, allow_ordered=True)
    _complete_config(config, indices, digest)
    obs = config["observations"]
    if (
        _json_bytes(config) != canonical
        or _json_bytes(metadata["numerical_settings"])
        != _json_bytes(_solver_settings(config))
        or set(arrays) != {"time", *obs["fields"]}
        or not np.array_equal(arrays["time"], obs["times_s"])
    ):
        raise ValueError("inconsistent chamber provenance")


def _check_state(config, state):
    """Check transport and step constraints before staging or execution."""
    process = config["processes"][0]
    water = process["operation"] == ISOTHERMAL
    ordered = config["schema_version"] == "2"
    if ordered and np.any(state.particles.charge != 0):
        raise ValueError("aerosol.charge must be zero for neutral wall loss")
    with _collection.suppress():
        if water:
            check_water(state, process["parameters"])
        else:
            _check_transport(state)
            if ordered:
                check_wall(
                    state,
                    config["processes"][1]["parameters"],
                    config["integration"]["time_step_s"],
                )


def _resolve_bound(config, indices, binding) -> ResolvedSimulation:
    """Resolve a validated document against one immutable input snapshot."""
    state, digest, state_bytes = binding
    process = config["processes"][0]
    water = process["operation"] == ISOTHERMAL
    ordered = config["schema_version"] == "2"
    _check_state(config, state)
    obs = config["observations"]
    slots = state.particles.n_particles
    output_bytes = _history_bytes(state, obs, indices)
    settings = config["integration"]
    _complete_config(config, indices, digest)
    first_substeps = settings["steps"] * process["sub_steps"]
    wall_steps = settings["steps"] if ordered else 0
    canonical = _json_bytes(config)
    return ResolvedSimulation(
        canonical.decode(),
        hashlib.sha256(canonical).hexdigest(),
        state_bytes,
        output_bytes,
        first_substeps + wall_steps,
        0 if water else slots**2 * first_substeps,
        slots * wall_steps,
    )


def resolve_simulation(
    recipe: str | bytes,
    *,
    aerosol: str | Path,
    required_operation: str | None = None,
    allow_ordered: bool = True,
) -> ResolvedSimulation:
    """Validate a simulation and its single named input offline.

    Args:
        recipe: Original v1 or ordered v2 JSON text or bytes. Duplicate
            keys are rejected.
        aerosol: Path bound to the initial state, outside the recipe.
        required_operation: Restrict a target to a single registered operation
            ID after structural validation and before opening the aerosol.
        allow_ordered: Set False for consumers restricted to v1 recipes.

    Returns:
        Scientific identity, schedule, numeric storage and work estimates.

    Raises:
        ValueError: For invalid JSON, unsupported settings or invalid state.
        OSError: If the input file cannot be read.
    """
    return _resolve(recipe, aerosol, required_operation, allow_ordered)[0]


def run_simulation(
    recipe: str | bytes,
    *,
    aerosol: str | Path,
    output: str | Path,
    expected_sha256: str | None = None,
    citations_path: str | Path | None = None,
) -> AnalysisResult:
    """Execute a fixed-step native CPU simulation and reopen its analysis.

    Args:
        recipe: Original v1 or ordered v2 JSON text or bytes with step
            duration in seconds.
        aerosol: Version 1 input path. A detached state is advanced.
        output: Separate analysis path, atomically replaced after recording.
        expected_sha256: Optional resolved simulation digest. Supply the
            planned digest to reject changed inputs before execution.
        citations_path: Optional local destination for observed citations.
            Supply a separate path for each concurrently running case.
            Ordered recipes reject this option and enclosing collections.

    Returns:
        Reopened observations and provenance. Each array starts with time
        and box axes, except the one-dimensional time coordinate in seconds.

    Raises:
        ValueError: On validation failure, aliasing input or output paths,
            or a populated water bin depleted before the final substep.
        OSError: If an input or output file cannot be accessed.
    """
    # Only the recipe's accepted advancement may contribute to an enclosing
    # collection. Setup, validation, observations and I/O are outside it.
    observe = citations_path is not None or _collection._current() is not None
    with _collection.suppress():
        resolved, state = _resolve(recipe, aerosol)
        if expected_sha256 is not None and expected_sha256 != resolved.sha256:
            raise ValueError(
                "resolved simulation does not match expected_sha256"
            )
        _check_output_paths(aerosol, output, citations_path)
        config = json.loads(resolved.canonical_json)
        process = config["processes"][0]
        if observe and config["schema_version"] == "2":
            raise ValueError("ordered recipes do not support citation capture")
        evidence = (
            _citations.RecipeEvidence(process["operation"]) if observe else None
        )
        recorder = _run_steps(config, resolved.output_bytes, state, evidence)
        source = {
            "simulation_sha256": resolved.sha256,
            "aerosol_sha256": config["inputs"]["aerosol"]["sha256"],
        }
        if citations_path is not None:
            source["execution_id"] = str(uuid4())
        with _citations.reserve_outputs(output, citations_path):
            save_analysis(
                recorder,
                output,
                configuration=config,
                numerical_settings=_solver_settings(config),
                source_identity=source,
            )
            if citations_path is None:
                result = load_analysis(output)
            else:
                result, report = _citations.publish(
                    evidence, Path(citations_path), Path(output), source
                )

    if citations_path is not None:
        _collection.inherit(report)
    elif evidence is not None:
        with _collection.attempt() as accept:
            for use in evidence.uses:
                _collection.mark(use)
            accept()
    return result


def _solver_settings(config):
    settings = {
        **config["integration"],
        "backend": "cpu_native",
        "device": "cpu",
    }
    if config["schema_version"] == "2":
        return {
            **settings,
            "processes": config["processes"],
            "wall_integration": "forward_euler",
        }
    process = config["processes"][0]
    return {
        **settings,
        "algorithm_mode": process["algorithm_mode"],
        "sub_steps": process["sub_steps"],
    }


def _check_output_paths(aerosol, output, citations_path):
    """Reject shared names, links and resolved paths before either write."""
    destinations = [Path(aerosol), Path(output)]
    if citations_path is not None:
        destinations.append(Path(citations_path))
    for left, right in combinations(destinations, 2):
        if left.resolve() == right.resolve() or (
            left.exists() and right.exists() and left.samefile(right)
        ):
            raise ValueError(
                "aerosol, analysis output and citation companion must differ"
            )


def _run_steps(config, output_bytes, state, evidence):
    """Advance the detached state and retain evidence only for this recipe."""
    obs = config["observations"]
    settings = config["integration"]
    process = config["processes"][0]
    runnable = _build_process(process, state)
    water_index = process["parameters"].get("water_gas_index")
    if water_index is not None:
        initial = inventory(state, water_index)
        # This private reference run records a terminal dry observation.
        # advance_water rejects any further substep before another rate.
        runnable.condensation_strategy._allow_terminal_depletion = True
    limits = {"max_records": len(obs["times_s"]), "max_bytes": output_bytes}
    wall = None
    if config["schema_version"] == "2":
        wall = build_wall(config["processes"][1])
        recorder = ChamberRecorder(obs["fields"], **limits)
    else:
        recorder = Recorder(obs["fields"], **limits)
    recorder.record(0.0, state)
    execute = runnable.execute if evidence is None else evidence.wrap(runnable)
    for step in range(1, settings["steps"] + 1):
        if water_index is None:
            execute(
                state,
                time_step=settings["time_step_s"],
                sub_steps=process["sub_steps"],
            )
        else:
            advance_water(
                execute, state, settings["time_step_s"], process["sub_steps"]
            )
            if not math.isclose(
                inventory(state, water_index),
                initial,
                rel_tol=1e-12,
                abs_tol=0.0,
            ):
                raise ValueError("closed water inventory changed")
        if wall is not None:
            before = state.particles.population.copy()
            wall.execute(state, time_step=settings["time_step_s"], sub_steps=1)
            recorder.accumulate(state.particles, before)
        if step % obs["every_steps"] == 0 or step == settings["steps"]:
            recorder.record(step * settings["time_step_s"], state)
    return recorder
