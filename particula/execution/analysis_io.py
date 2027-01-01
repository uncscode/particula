"""Portable analysis results with explicit scientific and numerical provenance.

ZIP/NPY with a JSON manifest retains exact numeric dtypes and arbitrary named
axes without a new runtime dependency. HDF5/Zarr offer partial/chunked access
but require additional libraries and more complex atomic multi-object writes.
This bounded single-file format suits selected histories; it is not a streaming
store for unlimited particle snapshots, nor an exact-restart format.
"""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from particula import __version__
from particula.execution.archive import _json_bytes, read_archive, write_archive
from particula.execution.recording import OBSERVABLES, Recorder

# Process diagnostics cannot be sampled from an arbitrary Aerosol.
_WALL_OBSERVABLES = {
    "deposited_number_density": ("m^-3", ("box",)),
    "deposited_mass_density": ("kg m^-3", ("box", "material")),
    "mass_closure_residual": ("kg m^-3", ("box", "material")),
}


@dataclass(frozen=True)
class AnalysisResult:
    """Own loaded numeric observations and JSON scientific provenance."""

    metadata: dict
    arrays: dict[str, np.ndarray]


class AnalysisWriter:
    """Compose accepted recording with atomic replacement of an analysis file.

    Each new output saves the bounded history so far. A write failure leaves
    accepted physics and the new in-memory row intact; the prior file remains
    usable. flush() retries that row without advancing physics or duplicating
    history. File writing is a host observation action, outside CUDA capture.
    """

    def __init__(
        self,
        recorder,
        path,
        *,
        configuration,
        numerical_settings,
        source_identity,
        compressed=True,
    ):
        """Detach and validate provenance without creating an output file."""
        if not isinstance(recorder, Recorder):
            raise TypeError("AnalysisWriter requires a Recorder")
        self.recorder = recorder
        self.path = Path(path)
        self._options = deepcopy(
            dict(
                configuration=configuration,
                numerical_settings=numerical_settings,
                source_identity=source_identity,
                compressed=compressed,
            )
        )
        for value in (configuration, numerical_settings, source_identity):
            if not isinstance(value, dict):
                raise TypeError("provenance inputs must be JSON objects")
            _json_bytes(value)
        self._saved_time = None

    @property
    def last_time(self):
        """Return the last recorded time, including an unsaved row."""
        return self.recorder.last_time

    def record(self, time, state):
        """Record a complete accepted state and save its accumulated history."""
        self.recorder.record(time, state)
        self.flush()

    def flush(self):
        """Save an unsaved row; successful repeats do not replace the file."""
        if self.last_time is not None and self.last_time != self._saved_time:
            save_analysis(self.recorder, self.path, **self._options)
            self._saved_time = self.last_time


def save_analysis(
    recorder,
    path,
    *,
    configuration,
    numerical_settings,
    source_identity,
    compressed=True,
):
    """Save observations atomically with reproducibility inputs.

    configuration, numerical_settings and source_identity are JSON objects, not
    executable process instances. The caller supplies physical assumptions,
    parameters, process order, tolerances, source revision and input identities.
    Time is seconds; the scientific metadata carries all other units and axes.
    """
    if not isinstance(recorder, Recorder):
        raise TypeError("save_analysis requires a Recorder")
    for value in (configuration, numerical_settings, source_identity):
        if not isinstance(value, dict):
            raise TypeError("provenance inputs must be JSON objects")
    metadata = {
        "schema": "particula-analysis",
        "version": 2,
        "package_version": __version__,
        "time_unit": "s",
        "science": recorder.metadata,
        "configuration": configuration,
        "numerical_settings": numerical_settings,
        "source_identity": source_identity,
    }
    arrays = recorder.arrays()
    _validate(metadata, arrays)
    write_archive(
        path,
        kind="analysis",
        metadata=metadata,
        arrays=arrays,
        compressed=compressed,
    )


def _validate_header(metadata):
    if (
        metadata["schema"] != "particula-analysis"
        or type(metadata["version"]) is not int
        or metadata["version"] not in (1, 2)
    ):
        raise ValueError("unsupported analysis schema")
    if metadata["time_unit"] != "s" or not isinstance(
        metadata["package_version"], str
    ):
        raise ValueError("missing analysis time/package identity")
    for name in ("configuration", "numerical_settings", "source_identity"):
        if not isinstance(metadata[name], dict):
            raise ValueError("analysis provenance must contain JSON objects")
    return metadata["science"]


def _validate_statistical_metadata(science, dimensions):
    """Require ordered material and physical box IDs on bulk-only records."""
    species = science.get("dry_species")
    if (
        not isinstance(species, list)
        or not species
        or len(species) != dimensions["material"]
        or any(
            not isinstance(name, str) or not name.strip() for name in species
        )
        or len(set(species)) != len(species)
        or any(
            "slot" in OBSERVABLES[name][2]
            for name in science.get("observables", {})
            if name in OBSERVABLES
        )
    ):
        raise ValueError("invalid statistical population metadata")
    for name, axis in (("material_registry", "material"), ("box_ids", "box")):
        values = science.get(name)
        if (
            not isinstance(values, list)
            or len(values) != dimensions[axis]
            or any(type(value) is not int or value < 0 for value in values)
            or len(set(values)) != len(values)
        ):
            raise ValueError("invalid statistical identity metadata")


def _validate_science(science):
    """Validate analysis axes and species order and return measure units."""
    dimensions = science["dimensions"]
    if (
        set(dimensions) != {"box", "slot", "material", "gas"}
        or any(
            type(value) is not int or value < 0 for value in dimensions.values()
        )
        or dimensions["box"] < 1
    ):
        raise ValueError("invalid analysis dimensions")
    names = science["gas_names"]
    if (
        len(names) != dimensions["gas"]
        or any(not isinstance(name, str) or not name for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("invalid ordered gas names")
    density = np.asarray(science["material_density_kg_m3"], dtype=float)
    if (
        density.shape != (dimensions["material"],)
        or np.any(density <= 0)
        or not np.all(np.isfinite(density))
    ):
        raise ValueError("invalid material density provenance")
    measure_units = {
        "particle_resolved": "count",
        "discrete": "m^-3",
        "continuous_pdf": "m^-4",
    }
    if science["distribution_type"] == "statistical_particle":
        _validate_statistical_metadata(science, dimensions)
        measure_units["statistical_particle"] = "count"
    if science["distribution_type"] not in measure_units:
        raise ValueError("invalid population measure")
    _validate_species(science, dimensions)
    return dimensions, measure_units


def _validate(metadata, arrays):
    science = _validate_header(metadata)
    if (
        metadata["version"] == 2
        and science.get("population_storage") != "extensive"
    ):
        raise ValueError("invalid analysis population storage")
    dimensions, measure_units = _validate_science(science)
    time = arrays["time"]
    if (
        time.ndim != 1
        or not time.size
        or np.any(time < 0)
        or np.any(np.diff(time) <= 0)
    ):
        raise ValueError(
            "analysis times must be nonnegative and strictly increasing"
        )
    _validate_observables(
        metadata["version"], arrays, science, dimensions, measure_units
    )
    _validate_population_observations(metadata["version"], science, arrays)
    if any(
        not np.all(np.isfinite(array)) for array in arrays.values()
    ) or np.any(arrays["volume"] <= 0):
        raise ValueError("analysis values must be finite with positive volume")
    config = metadata["configuration"]
    if _WALL_OBSERVABLES.keys() & arrays.keys() or (
        config.get("kind") == "simulation"
        and config.get("schema_version") == "2"
    ):
        _validate_wall_history(metadata, arrays)


def _validate_wall_history(metadata, arrays):
    """Require a complete cumulative budget from a discrete chamber run."""
    science = metadata["science"]
    config = metadata["configuration"]
    if (
        metadata["version"] != 2
        or science["distribution_type"] != "discrete"
        or science["dimensions"]["box"] != 1
        or science["dimensions"]["material"] != 1
        or config.get("schema_version") != "2"
        or config.get("kind") != "simulation"
        or not {*_WALL_OBSERVABLES, "particle_mass_density", "number_density"}
        <= arrays.keys()
        or any(a.dtype != np.float64 for a in arrays.values())
        or arrays["time"][0] != 0
        or np.any(arrays["volume"] != arrays["volume"][0])
    ):
        raise ValueError("invalid chamber history")
    # Keep generic analysis I/O independent of recipe initialization.
    from particula.recipes.simulation import _check_chamber_provenance

    try:
        _check_chamber_provenance(metadata, arrays)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("malformed chamber provenance") from error
    _validate_wall_airborne(arrays)
    for name in ("deposited_number_density", "deposited_mass_density"):
        data = arrays[name]
        if np.any(data[0] != 0) or np.any(data[1:] < data[:-1]):
            raise ValueError("invalid cumulative wall deposition")
    mass = arrays["particle_mass_density"]
    with np.errstate(over="ignore"):
        residual = mass + arrays["deposited_mass_density"] - mass[0]
    if not np.array_equal(residual, arrays["mass_closure_residual"]):
        raise ValueError("inconsistent mass closure residual")


def _check_airborne_bounds(number, mass, masses, counts):
    """Require physical densities and check sparse totals against the grid."""
    if np.any(number < 0) or np.any(mass < 0):
        raise ValueError("airborne densities must be nonnegative")
    if np.any((number == 0) & (mass > 0)):
        raise ValueError("positive airborne mass at zero number density")
    if masses is None:
        return
    grid = masses[0, 0, :, 0]
    if np.any(grid <= 0) or np.any(grid[1:] <= grid[:-1]):
        raise ValueError("chamber mass grid must be positive and increasing")
    if counts is not None:
        return
    # Allow float64 reduction error and one subnormal unit per product.
    # The individual products can underflow before the native sum.
    with np.errstate(over="ignore", under="ignore"):
        tolerance = (
            1e-12 * mass + len(grid) * np.finfo(np.float64).smallest_subnormal
        )
        if np.any(mass + tolerance < number * grid[0]) or np.any(
            mass - tolerance > number * grid[-1]
        ):
            raise ValueError("airborne mass outside the recorded bin bounds")


def _validate_wall_airborne(arrays):
    """Check bulk densities against each available discrete observation."""
    number = arrays["number_density"][:, 0]
    mass = arrays["particle_mass_density"][:, 0, 0]
    masses = arrays.get("particle_masses")
    counts = arrays.get("particle_population")
    _check_airborne_bounds(number, mass, masses, counts)
    # Bound slot-density scratch to 256 rows of at most 1024 bins.
    for start in range(0, len(number), 256):
        rows = slice(start, start + 256)
        if masses is not None and np.any(masses[rows] != masses[0]):
            raise ValueError("chamber mass grid must remain fixed")
        if counts is None:
            continue
        # Follow ParticleData's volume division before summation. Allow
        # float64 reduction differences without an absolute floor in SI.
        with np.errstate(over="ignore", invalid="ignore"):
            slots = counts[rows, 0] / arrays["volume"][rows]
            if not np.allclose(
                number[rows], slots.sum(axis=1), rtol=1e-12, atol=0
            ):
                raise ValueError("slot data disagree with number_density")
            if masses is not None:
                total = np.einsum("tn,tn->t", slots, masses[rows, 0, :, 0])
                if not np.allclose(mass[rows], total, rtol=1e-12, atol=0):
                    raise ValueError(
                        "slot data disagree with particle_mass_density"
                    )


def _validate_population_observations(version, science, arrays):
    legacy = version == 1 or "particle_concentration" in arrays
    if legacy and science["distribution_type"] != "particle_resolved":
        if np.any(arrays["volume"] != 1):
            raise ValueError("legacy binned analysis requires unit volume")
    for name in ("particle_population", "particle_concentration"):
        if name in arrays and np.any(arrays[name] < 0):
            raise ValueError("analysis particle population must be nonnegative")


def _validate_observables(version, arrays, science, dimensions, measure_units):
    observables = science["observables"]
    if set(arrays) != {"time", *observables} or "volume" not in observables:
        raise ValueError(
            "analysis array set does not match selected observables"
        )
    for name, specification in observables.items():
        if name in OBSERVABLES:
            _, unit, axes = OBSERVABLES[name]
        elif name in _WALL_OBSERVABLES:
            unit, axes = _WALL_OBSERVABLES[name]
        else:
            raise ValueError("unknown analysis observable")
        if name == "particle_population":
            if version == 1:
                raise ValueError("unknown legacy analysis observable")
            unit = (
                "m^-1"
                if science["distribution_type"] == "continuous_pdf"
                else "count"
            )
        if name == "particle_concentration":
            unit = measure_units[science["distribution_type"]]
        if specification != {"unit": unit, "axes": ["time", *axes]}:
            raise ValueError("analysis observable units/axes mismatch")
        if arrays[name].shape != (
            len(arrays["time"]),
            *(dimensions[axis] for axis in axes),
        ):
            raise ValueError("analysis observable dimensions mismatch")


def load_analysis(path, *, max_bytes=128 * 1024 * 1024):
    """Load and validate analysis data without executable deserialization."""
    metadata, arrays, blobs = read_archive(
        path, kind="analysis", max_bytes=max_bytes
    )
    if blobs:
        raise ValueError(
            "analysis archives cannot contain restart byte payloads"
        )
    try:
        _validate(metadata, arrays)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("malformed analysis metadata") from error
    if metadata["version"] == 1:
        science = metadata["science"]
        kind = science["distribution_type"]
        metadata["source_observables"] = deepcopy(science["observables"])
        if "particle_concentration" in arrays:
            raw = arrays.pop("particle_concentration")
            arrays["particle_population"] = raw
            spec = science["observables"].pop("particle_concentration")
            spec["unit"] = "m^-1" if kind == "continuous_pdf" else "count"
            science["observables"]["particle_population"] = spec
        metadata["source_analysis_version"] = 1
        metadata["version"] = 2
        science["population_storage"] = "extensive"
        _validate(metadata, arrays)
    return AnalysisResult(metadata, arrays)


def _validate_species(science, dimensions):
    molar_mass = np.asarray(science["gas_molar_mass_kg_mol"], dtype=float)
    partitioning = science["gas_partitioning"]
    if (
        molar_mass.shape != (dimensions["gas"],)
        or not np.all(np.isfinite(molar_mass))
        or np.any(molar_mass <= 0)
        or len(partitioning) != dimensions["gas"]
        or any(type(value) is not bool for value in partitioning)
    ):
        raise ValueError("invalid gas species metadata")
    grid = science["radius_grid_m"]
    if science["distribution_type"] == "continuous_pdf":
        radius = np.asarray(grid, dtype=float)
        if (
            radius.shape != (dimensions["slot"],)
            or radius.size < 2
            or not np.all(np.isfinite(radius))
            or np.any(radius <= 0)
            or np.any(np.diff(radius) <= 0)
        ):
            raise ValueError("invalid PDF quadrature grid")
    elif grid is not None:
        raise ValueError("radius grid requires a PDF population")
