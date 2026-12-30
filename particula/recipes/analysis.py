"""Registered number histograms from immutable discrete simulation archives."""

import hashlib
import io
import re
import zlib
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from particula.citations._collection import successful
from particula.execution.analysis_io import AnalysisResult, load_analysis
from particula.execution.archive import _json_bytes
from particula.execution.recording import OBSERVABLES
from particula.recipes._validation import (
    _decode_json,
    _document,
    _integer,
    _keys,
    _number,
)
from particula.recipes.aerosol import _UNITS, _metadata
from particula.recipes.registry import ISOTHERMAL, _schema
from particula.recipes.simulation import _validate

_REQUIRED = ("particle_population", "particle_masses", "volume")
_MAX_BYTES = 128 * 1024**2


@dataclass(frozen=True)
class SizeHistogram:
    """Integrated number density per radius interval for one box and time.

    Attributes:
        sha256: Digest of the normalized analysis request, including parent.
        parent_sha256: Digest of the exact source archive bytes.
        time_row: Zero-based index into the parent time axis.
        time_s: Recorded physical time in seconds.
        radius_edges_m: Increasing edges in metres, length N + 1.
        number_density_m3: N bin totals in m⁻³ of air. Intervals include
            their left edge. Only the last includes its right edge.
    """

    sha256: str
    parent_sha256: str
    time_row: int
    time_s: float
    radius_edges_m: tuple[float, ...]
    number_density_m3: tuple[float, ...]


def analysis_schema() -> dict:
    """Return a detached JSON Schema for registered v1 analysis requests."""
    return _schema("analysis")


def analysis_catalog() -> list[dict]:
    """Describe offline analysis operations and required parent measurements."""
    return [
        {
            "operation": "size.histogram",
            "version": "1",
            "schema": analysis_schema(),
            "parent": "particula-analysis/v2",
            "distribution_type": "discrete",
            "fields": {
                key: {
                    "unit": OBSERVABLES[key][1],
                    "axes": ["time", *OBSERVABLES[key][2]],
                }
                for key in _REQUIRED
            },
            "material_density_kg_m3": {"unit": "kg m^-3", "axes": ["material"]},
            "number_density_m3": {"unit": "m^-3", "axes": ["radius_bin"]},
        }
    ]


def _request(recipe):
    config = _document(recipe, "analysis")
    schema = analysis_schema()
    _keys(config, "analysis", schema["required"])
    for key, spec in schema["properties"].items():
        if "const" in spec and config[key] != spec["const"]:
            raise ValueError(f"unsupported analysis.{key}")
    digest = config["parent_sha256"]
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid parent_sha256")
    config["time_row"] = _integer(
        config["time_row"], "time_row", 99999, minimum=0
    )
    edges = config["radius_edges"]
    if not isinstance(edges, list) or not 2 <= len(edges) <= 4097:
        raise ValueError("radius_edges requires 2 to 4097 edges")
    radii = [_number(value, "radius_edges") or 0.0 for value in edges]
    if radii[0] < 0 or any(a >= b for a, b in pairwise(radii)):
        raise ValueError("radius_edges must be nonnegative and increasing")
    config["radius_edges"] = radii
    return config


def _parent(path, digest):
    # Hash and decode one bounded snapshot, even if the path is replaced.
    with Path(path).open("rb") as stream:
        data = stream.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("parent exceeds 128 MiB or differs from parent_sha256")
    try:
        result = load_analysis(io.BytesIO(data), max_bytes=_MAX_BYTES)
        _check_parent(result)
    except (
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        ArithmeticError,
        RuntimeError,
        zlib.error,
    ) as error:
        raise ValueError("malformed simulation archive") from error
    return result


def _positive_radii(masses, density):
    """Require representable single-material radii using ParticleData order."""
    with np.errstate(
        over="ignore", under="ignore", invalid="ignore", divide="ignore"
    ):
        volumes = masses / density
        radii = np.cbrt(3.0 * volumes / (4.0 * np.pi))
    if not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError("invalid particle radius from mass and density")
    return radii


def _check_parent(result: AnalysisResult):
    metadata, arrays = result.metadata, result.arrays
    science = metadata["science"]
    dims = science["dimensions"]
    if (
        "source_analysis_version" in metadata
        or science["distribution_type"] != "discrete"
        or dims != _metadata(science["gas_names"], dims["slot"])["dimensions"]
        or not set(_REQUIRED).issubset(arrays)
        or any(a.dtype != np.float64 for a in arrays.values())
        or type(science["material_density_kg_m3"][0]) not in (float, int)
        or any(
            type(value) not in (float, int)
            for value in science["gas_molar_mass_kg_mol"]
        )
    ):
        raise ValueError("requires discrete analysis v2 slot histories")
    _check_provenance(metadata, arrays)
    water = metadata["configuration"]["processes"][0]["operation"] == ISOTHERMAL
    masses = arrays["particle_masses"][..., 0]
    # Only the closed water process can exhaust a bin's initial mass.
    _positive_radii(
        masses[0] if water else masses, science["material_density_kg_m3"][0]
    )
    if (
        np.any(masses < 0)
        or np.any(arrays["volume"] != arrays["volume"][0])
        or (
            "gas_concentration" in arrays
            and np.any(arrays["gas_concentration"] < 0)
        )
    ):
        raise ValueError("invalid mass, volume or gas history")
    if water:
        # Closed condensation changes per-particle mass at fixed bin counts.
        population = arrays["particle_population"]
        if np.any(population[1:] != population[0]):
            raise ValueError("closed water population changed within a bin")
        # A later observation proves the run advanced after depletion,
        # even if the next recorded mass is also zero.
        if np.any((population[0] > 0) & (masses[:-1] == 0)):
            raise ValueError(
                "populated water bin depleted before the final row"
            )


def _check_provenance(metadata, arrays):
    """Reconcile the resolved simulation, its schedule and solver metadata."""
    resolved = metadata["configuration"]
    source = metadata["source_identity"]
    digest = source["aerosol_sha256"]
    if (
        not re.fullmatch("[0-9a-f]{64}", digest)
        or source["simulation_sha256"]
        != hashlib.sha256(_json_bytes(resolved)).hexdigest()
        or resolved["inputs"]
        != {
            "aerosol": {
                "schema_version": "1",
                "sha256": digest,
                "units": _UNITS,
            }
        }
        or resolved["forcing"] is not None
    ):
        raise ValueError("invalid simulation identity")
    # Revalidate the original settings with the same closed operation set.
    raw = {
        key: value
        for key, value in resolved.items()
        if key not in ("inputs", "forcing")
    }
    obs = raw["observations"].copy()
    times = obs.pop("times_s")
    raw["observations"] = obs
    # The archive manifest is already bounded. Escaping Unicode for
    # canonical JSON can exceed the size of the original input document.
    config, indices = _validate(_decode_json(_json_bytes(raw), "simulation"))
    process = config["processes"][0]
    settings = config["integration"]
    expected = {
        **settings,
        "algorithm_mode": process["algorithm_mode"],
        "sub_steps": process["sub_steps"],
        "backend": "cpu_native",
        "device": "cpu",
    }
    if (
        _json_bytes(config) != _json_bytes(raw)
        or _json_bytes(metadata["numerical_settings"]) != _json_bytes(expected)
        or set(arrays) != {"time", *obs["fields"]}
        or _json_bytes(times)
        != _json_bytes(
            [i * settings["time_step_s"] for i in (*indices, settings["steps"])]
        )
        or not np.array_equal(arrays["time"], times)
    ):
        raise ValueError("inconsistent simulation settings or observations")
    science = metadata["science"]
    if process["operation"] == ISOTHERMAL:
        params = process["parameters"]
        index = params["water_gas_index"]
        if (
            science["gas_names"] != params["gas_names"]
            or science["material_density_kg_m3"] != [1000.0]
            or science["gas_molar_mass_kg_mol"][index] != 0.01801528
            or not science["gas_partitioning"][index]
            or sum(science["gas_partitioning"]) != 1
        ):
            raise ValueError("inconsistent water mapping")


def _check_totals(arrays, row, weights):
    """Reject conflicting totals when the selected row also records them."""
    with np.errstate(over="ignore", invalid="ignore"):
        number = weights.sum()
        mass = (weights * arrays["particle_masses"][row, 0, :, 0]).sum()
    if not np.isfinite([number, mass]).all():
        raise ValueError("nonfinite population totals")
    # Allow for different summation order and placement of volume division.
    for name, total in (
        ("number_density", number),
        ("particle_mass_density", mass),
    ):
        if name in arrays and not np.allclose(
            arrays[name][row], total, rtol=1e-12, atol=0
        ):
            raise ValueError(f"slot data disagree with {name}")


def _histogram_inputs(request, parent):
    """Validate the pinned archive and selected row before binning."""
    digest = request["parent_sha256"]
    result = _parent(parent, digest)
    arrays = result.arrays
    row = request["time_row"]
    if row >= len(arrays["time"]):
        raise ValueError("time_row outside parent history")
    density = result.metadata["science"]["material_density_kg_m3"][0]
    radii = _positive_radii(arrays["particle_masses"][row, 0, :, 0], density)
    with np.errstate(over="ignore", invalid="ignore"):
        weights = (
            arrays["particle_population"][row, 0] / arrays["volume"][row, 0]
        )
    if not np.isfinite(weights).all():
        raise ValueError("invalid number density")
    _check_totals(arrays, row, weights)
    return float(arrays["time"][row]), radii, weights


@successful("analysis.size_histogram")
def run_analysis(recipe: str | bytes, *, parent: str | Path) -> SizeHistogram:
    """Bin raw counts divided by air volume without running a simulation.

    Args:
        recipe: Analysis v1 JSON text or bytes up to 65,536 characters or
            bytes. Pin the complete archive SHA-256 and a zero-based row.
        parent: Single-material simulation archive, at most 128 MiB on disk
            and expanded. Only native v2 extensive discrete histories qualify.
            The selected row requires positive masses and radii in all bins.
            The initial grid and all Brownian grids require representable
            positive radii. Closed water histories require fixed counts per
            bin. A populated bin may reach zero mass only in the final
            recorded row, which still permits analysis of earlier wet rows.
            Depletion between observations can go undetected.

    Returns:
        Per-bin number density for spherical radii in the covered range.

    Raises:
        ValueError: For invalid requests, stale or incompatible parents,
            missing histories or nonrepresentable radii or densities.
        OSError: If the parent cannot be read.
    """
    request = _request(recipe)
    time_s, radii, weights = _histogram_inputs(request, parent)
    edges = request["radius_edges"]
    # Accumulate directly per interval to avoid cancellation between
    # cumulative sums when an abundant mode precedes a sparse tail.
    bins = np.searchsorted(edges, radii, side="right") - 1
    bins[radii == edges[-1]] = len(edges) - 2
    covered = (bins >= 0) & (bins < len(edges) - 1)
    totals = np.bincount(
        bins[covered], weights=weights[covered], minlength=len(edges) - 1
    )
    if not np.isfinite(totals).all():
        raise ValueError("number density overflow")
    return SizeHistogram(
        hashlib.sha256(_json_bytes(request)).hexdigest(),
        request["parent_sha256"],
        request["time_row"],
        time_s,
        tuple(edges),
        tuple(map(float, totals)),
    )
