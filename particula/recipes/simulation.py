"""Resolve deterministic discrete Brownian recipes and record native runs."""

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np

from particula import Aerosol
from particula.dynamics.coagulation.brownian_kernel import (
    _get_brownian_transport,
)
from particula.execution.analysis_io import (
    AnalysisResult,
    load_analysis,
    save_analysis,
)
from particula.execution.archive import _json_bytes, _json_load
from particula.execution.recording import Recorder
from particula.recipes.aerosol import _UNITS, _read_input
from particula.recipes.registry import _FACTORIES, _FIELDS, _build_process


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
        total_substeps: Steps times equal substeps per execution call.
        slot_pair_steps: Squared bin count times total substeps. This measures
            dense pair scaling, independent of observation frequency. Actual
            arithmetic depends on the algorithm and state.
    """

    canonical_json: str
    sha256: str
    state_bytes: int
    output_bytes: int
    total_substeps: int
    slot_pair_steps: int


def _keys(value, path, required, optional=()):
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be an object")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(
            f"{path}: missing {sorted(missing)}, unknown {sorted(unknown)}"
        )


def _integer(value, path, maximum=1_000_000):
    # JSON Schema treats 1 and 1.0 as the same integer, but excludes true.
    if (
        type(value) not in (Decimal, int)
        or not 1 <= value <= maximum
        or int(value) != value
    ):
        raise ValueError(f"{path} must be an integer in [1, {maximum}]")
    return int(value)


def _process(processes):
    if not isinstance(processes, list) or len(processes) != 1:
        raise ValueError("processes must contain exactly one operation")
    process = processes[0]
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
    _keys(parameters, "processes[0].parameters", ("distribution_type",))
    if parameters["distribution_type"] != "discrete":
        raise ValueError("parameters.distribution_type must be discrete")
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


def _observations(obs, steps):
    _keys(obs, "observations", ("every_steps", "fields"))
    fields = obs["fields"]
    if (
        not isinstance(fields, list)
        or not fields
        or any(name not in _FIELDS for name in fields)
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


def _parse(recipe):
    if not isinstance(recipe, (str, bytes)) or len(recipe) > 65536:
        raise ValueError(
            "simulation must be JSON text of at most 65536 characters"
        )
    try:
        # Preserve fractional digits until integer controls have been
        # validated. Only the physical timestep uses binary64 rounding.
        config = _json_load(recipe, parse_float=Decimal)
    except InvalidOperation as error:
        raise ValueError("simulation JSON number out of range") from error
    except RecursionError as error:
        raise ValueError("simulation JSON nested too deeply") from error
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
    for key, expected in header.items():
        if config[key] != expected:
            raise ValueError(f"{key} must be {expected}")
    _process(config["processes"])
    settings = config["integration"]
    _integration(settings, config["processes"][0]["sub_steps"])
    indices = _observations(config["observations"], settings["steps"])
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
    recipe: str | bytes, aerosol: str | Path
) -> tuple[ResolvedSimulation, Aerosol]:
    config, indices = _parse(recipe)
    state, digest, state_bytes = _read_input(aerosol)
    _check_transport(state)
    obs = config["observations"]
    slots = state.particles.n_particles
    width = 1 + sum(
        slots if name in ("particle_population", "particle_masses") else 1
        for name in obs["fields"]
    )
    output_bytes = 8 * width * (len(indices) + 1)
    if output_bytes > 64 * 1024 * 1024:
        raise ValueError("observations exceed 64 MiB numeric history limit")
    settings = config["integration"]
    obs["times_s"] = [
        i * settings["time_step_s"] for i in (*indices, settings["steps"])
    ]
    config["inputs"] = {
        "aerosol": {"schema_version": "1", "sha256": digest, "units": _UNITS}
    }
    config["forcing"] = None
    total_substeps = settings["steps"] * config["processes"][0]["sub_steps"]
    canonical = _json_bytes(config)
    return ResolvedSimulation(
        canonical.decode(),
        hashlib.sha256(canonical).hexdigest(),
        state_bytes,
        output_bytes,
        total_substeps,
        slots**2 * total_substeps,
    ), state


def resolve_simulation(
    recipe: str | bytes, *, aerosol: str | Path
) -> ResolvedSimulation:
    """Validate a simulation and its single named input offline.

    Args:
        recipe: Original v1 JSON text or bytes. Duplicate keys are rejected.
        aerosol: Path bound to the initial state, outside the recipe.

    Returns:
        Scientific identity, schedule, numeric storage and work estimates.

    Raises:
        ValueError: For invalid JSON, unsupported settings or invalid state.
        OSError: If the input file cannot be read.
    """
    return _resolve(recipe, aerosol)[0]


def run_simulation(
    recipe: str | bytes, *, aerosol: str | Path, output: str | Path
) -> AnalysisResult:
    """Execute a fixed-step native CPU simulation and reopen its analysis.

    Args:
        recipe: Original v1 JSON text or bytes with step duration in seconds.
        aerosol: Version 1 input path. A detached state is advanced.
        output: Separate analysis path, atomically replaced after recording.

    Returns:
        Reopened observations and provenance. Each array starts with time
        and box axes, except the one-dimensional time coordinate in seconds.

    Raises:
        ValueError: On validation failure or identical input and output paths.
        OSError: If an input or output file cannot be accessed.
    """
    resolved, state = _resolve(recipe, aerosol)
    if Path(output).resolve() == Path(aerosol).resolve():
        raise ValueError("output must differ from aerosol input")
    config = json.loads(resolved.canonical_json)
    obs = config["observations"]
    settings = config["integration"]
    process = config["processes"][0]
    runnable = _build_process(process)
    recorder = Recorder(
        obs["fields"],
        max_records=len(obs["times_s"]),
        max_bytes=resolved.output_bytes,
    )
    recorder.record(0.0, state)
    for step in range(1, settings["steps"] + 1):
        runnable.execute(
            state,
            time_step=settings["time_step_s"],
            sub_steps=process["sub_steps"],
        )
        if step % obs["every_steps"] == 0 or step == settings["steps"]:
            recorder.record(step * settings["time_step_s"], state)
    save_analysis(
        recorder,
        output,
        configuration=config,
        numerical_settings={
            **settings,
            "algorithm_mode": process["algorithm_mode"],
            "sub_steps": process["sub_steps"],
            "backend": "cpu_native",
            "device": "cpu",
        },
        source_identity={
            "simulation_sha256": resolved.sha256,
            "aerosol_sha256": config["inputs"]["aerosol"]["sha256"],
        },
    )
    return load_analysis(output)
