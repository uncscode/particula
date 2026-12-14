"""Single-box aerosol inputs for discrete, single-material simulations."""

import hashlib
import io
import zlib
from pathlib import Path

import numpy as np

from particula import Aerosol
from particula.execution.archive import _json_bytes, read_archive, write_archive
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData

_MAX_BYTES = 1024 * 1024
# Field names follow the three native containers. No unit conversion or
# broadcasting occurs at this boundary.
_FIELDS = {
    "masses": ("particles", "kg", ["box", "slot", "material"]),
    "population": ("particles", "count", ["box", "slot"]),
    "charge": ("particles", "elementary_charge", ["box", "slot"]),
    "density": ("particles", "kg m^-3", ["material"]),
    "volume": ("particles", "m^3", ["box"]),
    "molar_mass": ("gas", "kg mol^-1", ["gas"]),
    "partitioning": ("gas", None, ["gas"]),
    "concentration": ("gas", "kg m^-3", ["box", "gas"]),
    "temperature": ("environment", "K", ["box"]),
    "pressure": ("environment", "Pa", ["box"]),
    "saturation_ratio": ("environment", None, ["box", "gas"]),
}
_UNITS = {k: unit for k, (_, unit, _) in _FIELDS.items() if unit}
_AXES = {k: axes for k, (_, _, axes) in _FIELDS.items()}


def _check_names(names):
    if (
        not isinstance(names, list)
        or not 1 <= len(names) <= 128
        or any(
            not isinstance(n, str) or not n.strip() or len(n) > 128
            for n in names
        )
        or len(set(names)) != len(names)
    ):
        raise ValueError("aerosol.gas_names requires unique ordered names")


def _metadata(names, slots):
    if type(slots) is not int or not 4 <= slots <= 1024:
        raise ValueError("aerosol.slot requires 4 to 1024 bins")
    _check_names(names)
    return {
        "schema_version": "1",
        "distribution_type": "discrete",
        "dimensions": {
            "box": 1,
            "material": 1,
            "slot": slots,
            "gas": len(names),
        },
        "gas_names": names,
        "units": _UNITS,
        "axes": _AXES,
    }


def _check_layout(metadata, descriptors):
    expected = _metadata(metadata["gas_names"], metadata["dimensions"]["slot"])
    # JSON comparison distinguishes integer dimensions from booleans.
    for key, value in expected.items():
        if _json_bytes(metadata.get(key)) != _json_bytes(value):
            raise ValueError(f"invalid aerosol.{key}")
    if set(metadata) != set(expected) or set(descriptors) != set(_FIELDS):
        raise ValueError("unexpected aerosol metadata or array names")
    for key, axes in _AXES.items():
        desc = descriptors[key]
        shape = [expected["dimensions"][axis] for axis in axes]
        if _json_bytes(desc["shape"]) != _json_bytes(shape):
            raise ValueError(f"aerosol.{key} requires axes {axes}")
        dtype = "|b1" if key == "partitioning" else "<f8"
        if desc["dtype"] != dtype:
            raise ValueError(f"aerosol.{key} requires dtype {dtype}")


def _preflight(manifest, count):
    if (
        count != len(_FIELDS) + 1
        or manifest["blobs"] != {}
        or set(manifest)
        != {"format", "version", "kind", "metadata", "arrays", "blobs"}
    ):
        raise ValueError("unexpected aerosol archive members")
    arrays = manifest["arrays"]
    for key, desc in arrays.items():
        if set(desc) != {"shape", "dtype", "member", "sha256"}:
            raise ValueError(f"invalid aerosol.{key} descriptor")
    _check_layout(manifest["metadata"], arrays)


def _check_values(arrays):
    positive = {
        "masses",
        "density",
        "volume",
        "temperature",
        "pressure",
        "molar_mass",
    }
    for name, values in arrays.items():
        if not np.all(np.isfinite(values)):
            raise ValueError(f"aerosol.{name} must be finite")
        if name in positive and np.any(values <= 0):
            raise ValueError(f"aerosol.{name} must be positive")
        if name != "charge" and np.any(values < 0):
            raise ValueError(f"aerosol.{name} cannot be negative")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            particles = ParticleData(
                **_group(arrays, "particles"), distribution_type="discrete"
            )
            if np.any(particles.radii <= 0) or np.any(
                np.diff(particles.radii) <= 0
            ):
                raise ValueError(
                    "aerosol.masses must give increasing positive radii"
                )
            if (
                not np.isfinite(particles.number_density).all()
                or not np.isfinite(particles.species_mass_density).all()
            ):
                raise ValueError("nonfinite aerosol densities")
        except FloatingPointError as error:
            raise ValueError(
                "aerosol radii or densities out of range"
            ) from error
    return particles


def _group(arrays, owner):
    return {
        k: arrays[k] for k, (group, _, _) in _FIELDS.items() if group == owner
    }


def save_aerosol(state: Aerosol, path: str | Path) -> None:
    """Save a version 1 initial state without advancing or mutating it.

    Args:
        state: One discrete box, one material, 4–1024 increasing radii.
            Supply finite float64 SI arrays and a boolean gas mask.
            Counts, gas concentrations and saturation ratios are nonnegative.
            Charge may have either sign. Other numeric inputs are positive.
        path: Destination for the bounded numeric archive. Replaced atomically.

    Raises:
        ValueError: For unsupported layouts, extensions or invalid values.
    """
    particles = state.particles
    if (
        not isinstance(particles, ParticleData)
        or particles.distribution_type != "discrete"
        or particles.radius_grid is not None
        or state.fields.specs
    ):
        raise ValueError(
            "discrete aerosol required without extensions or radius_grid"
        )
    if (
        not isinstance(particles.masses, np.ndarray)
        or particles.masses.ndim != 3
    ):
        raise ValueError("aerosol.masses requires box, slot and material axes")
    metadata = _metadata(state.gas.name, particles.n_particles)
    arrays = {
        k: getattr(getattr(state, group), k)
        for k, (group, _, _) in _FIELDS.items()
    }
    descriptors = {}
    for name, array in arrays.items():
        if not isinstance(array, np.ndarray):
            raise ValueError(f"aerosol.{name} requires an array")
        descriptors[name] = {"shape": array.shape, "dtype": array.dtype.str}
    _check_layout(metadata, descriptors)
    _check_values(arrays)
    write_archive(path, kind="aerosol", metadata=metadata, arrays=arrays)


def _read_input(path):
    # Also bound the physical file before ZipFile reads its central directory.
    with Path(path).open("rb") as stream:
        data = stream.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError("aerosol archive exceeds byte limit")
    try:
        metadata, arrays, _ = read_archive(
            io.BytesIO(data),
            kind="aerosol",
            max_bytes=_MAX_BYTES,
            preflight=_preflight,
        )
    except NotImplementedError as error:
        # ZipFile can reject the required extraction version on open.
        raise ValueError("unsupported aerosol ZIP encoding") from error
    except zlib.error as error:
        raise ValueError("corrupt compressed aerosol archive") from error
    except (AttributeError, RecursionError) as error:
        raise ValueError("invalid aerosol manifest") from error
    particles = _check_values(arrays)
    state = Aerosol(
        particles=particles,
        gas=GasData(name=metadata["gas_names"], **_group(arrays, "gas")),
        environment=EnvironmentData(**_group(arrays, "environment")),
    )
    # Hash scientific content, independent of ZIP timestamps and compression.
    hashes = {
        k: hashlib.sha256(a.tobytes()).hexdigest() for k, a in arrays.items()
    }
    digest = hashlib.sha256(
        _json_bytes({"metadata": metadata, "arrays": hashes})
    ).hexdigest()
    return state, digest, sum(a.nbytes for a in arrays.values())


def load_aerosol(path: str | Path) -> Aerosol:
    """Read a detached, validated version 1 initial state.

    Args:
        path: Aerosol archive of at most 1 MiB on disk and expanded.
            Members must be unencrypted and stored or DEFLATE-compressed.

    Returns:
        A native aerosol with ordered gas species and raw bin counts.

    Raises:
        ValueError: For corrupt archives or unsupported scientific inputs.
        OSError: If the input file cannot be read.
    """
    return _read_input(path)[0]
